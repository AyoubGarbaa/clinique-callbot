"""WP3 — Branche « information générale » : RAG simple sur la FAQ (sans LLM).

RAG = Retrieval-Augmented Generation : on RETROUVE d'abord le bon passage dans
une base de connaissances, puis on produit la réponse à partir de ce passage.

Ici :
    R (retrieval)  : TF-IDF + similarité cosinus entre la question du patient
                     et chaque fiche de la FAQ (data/faq/faq.csv) ;
    G (generation) : on lit la réponse rédigée et validée de la fiche trouvée.
                     Pas de LLM à cette étape : la réponse ne peut pas inventer
                     un tarif ou un horaire (pas d'« hallucination »).
    Garde-fou      : si la meilleure similarité est sous un seuil, on ne
                     répond pas au hasard → transfert à l'accueil.

Pourquoi TF-IDF ?
- TF (term frequency) : un mot fréquent dans une fiche la caractérise ;
- IDF (inverse document frequency) : un mot présent dans TOUTES les fiches
  (« clinique », « est-ce ») ne distingue rien, son poids baisse.
- Rapide (< 1 ms), explicable, sans entraînement ni GPU ; suffisant pour
  ~30 fiches. Un modèle d'embeddings (étape 6) pourra être comparé plus tard.

Deux représentations sont comparées dans scripts/eval_qualification.py :
- « mots »      : TF-IDF sur les mots (et paires de mots) ;
- « caracteres » : TF-IDF sur des morceaux de 3 à 5 lettres : tolère les fautes
                  et les variantes (« écho » / « échographie », « rembourse » /
                  « remboursement »), utile car le texte vient du STT.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from clinibot.texte import normaliser

ROOT = Path(__file__).resolve().parents[2]
FAQ_CSV = ROOT / "data" / "faq" / "faq.csv"

# Seuil réglé sur la partie « dev » de data/faq/faq_test.csv (eval_qualification.py)
SEUIL = 0.45
MESSAGE_INCONNU = ("Je n'ai pas cette information. Je vous mets en relation avec l'accueil, "
                   "merci de patienter.")

# Mots-outils retirés : ils sont partout et ne disent rien du sujet.
MOTS_VIDES = set("""
a ai as au aux avec avez avoir c ca ce ces cet cette chez combien comment d dans de des
dois doit du elle elles en est est-ce et etes etre faut il ils j je l la le les leur lui m
ma me mes moi mon n ne nous on ou par pas peut peux pour pouvez qu que quel quelle quels
quelles qui s sa se ses si son sont suis sur t ta te tes toi ton tu un une vos votre vous y
bonjour svp merci est-ce oui non bien
""".split())


# TYPE de question (texte normalisé) → sujet des fiches. « prix prise de sang » mélangeait le TYPE
# (un prix) et l'OBJET (une prise de sang) : la fiche « horaires du laboratoire » ressemblait plus que
# « tarif d'un bilan sanguin ». Quand UN seul type est reconnu, on ne cherche que parmi ses fiches.
TYPES_QUESTION = {
    "tarifs": r"\b(?:prix|tarifs?|c est combien|combien$|combien (?:ca |ça )?(?:coute|coutent|ca fait|faut il payer|je paie|je paye)|cout\w*|payer|cher)\b",
    "horaires": r"\b(?:horaires?|a quelle heure|ouvert\w*|ferme\w*|ouvre\w*)\b",
    "delais_resultats": r"\b(?:resultats?)\b",
    "cnam": r"\b(?:cnam|rembours\w*|conventionn\w*|prise en charge)\b",
}
_TYPES = {k: re.compile(v) for k, v in TYPES_QUESTION.items()}
# Mots qui ne disent que le TYPE (« c'est combien ? ») : sans autre mot, la question n'a pas d'objet.
_MOTS_DE_TYPE = re.compile(r"\b(?:prix|tarifs?|combien|coute\w*|cout\w*|payer|paie|paye|cher|horaires?|heure|"
                           r"ouvert\w*|ferme\w*|ouvre\w*|resultats?|cnam|rembours\w*|fait|faut)\b")


# Tarif d'une CONSULTATION selon sa spécialité (code du catalogue) → fiche de la FAQ ; toute autre
# spécialité → la fiche « consultation chez un spécialiste ». La recherche TF-IDF seule ne connaît pas
# les spécialités : « prix d'une consultation chez un genycoloque » (faute de frappe) ramenait le tarif
# du généraliste, car seul « consultation » ressemblait à une fiche.
FICHE_TARIF_CONSULTATION = {"MG": "F10", "DEN": "F33"}
FICHE_TARIF_SPECIALISTE = "F11"


def type_question(texte: str) -> str | None:
    """Le sujet de fiche visé (« tarifs », « horaires »…) si UN seul type est reconnu, sinon None."""
    t = normaliser(texte)
    types = [k for k, rx in _TYPES.items() if rx.search(t)]
    return types[0] if len(types) == 1 else None


def objet_question(texte: str) -> str:
    """Ce dont parle la question, sans ses mots de type (« prix examen sang » → « examen sang »)."""
    return " ".join(_MOTS_DE_TYPE.sub(" ", _nettoyer(texte)).split())


def _nettoyer(texte: str) -> str:
    """Texte normalisé, privé de ses mots-outils (« est-ce que vous acceptez la CNAM » → « acceptez cnam »)."""
    return " ".join(m for m in normaliser(texte).split() if m not in MOTS_VIDES)


@dataclass
class FicheFAQ:
    """Une fiche de la FAQ (une ligne de data/faq/faq.csv)."""
    id: str
    sujet: str
    question: str
    reponse: str
    mots_cles: str


@dataclass
class ReponseFAQ:
    """Résultat d'une recherche dans la FAQ."""
    fiche: FicheFAQ | None       # None si aucune fiche assez proche
    score: float                 # similarité cosinus de la meilleure fiche (0 à 1)
    candidats: list[tuple[str, float]]  # top-3 (id, score), pour le journal / l'analyse
    message: str                 # texte à lire au patient
    transfert: bool              # True → passer la main à l'accueil


def charger_faq(chemin: Path = FAQ_CSV) -> list[FicheFAQ]:
    """Lit le CSV de la FAQ et renvoie la liste des fiches."""
    with open(chemin, encoding="utf-8") as f:
        # FicheFAQ(**r) : le dict {colonne: valeur} est « déballé » en arguments nommés.
        return [FicheFAQ(**r) for r in csv.DictReader(f)]


class FAQ:
    """Moteur de recherche TF-IDF sur les fiches de la FAQ."""

    def __init__(self, fiches: list[FicheFAQ] | None = None, mode: str = "caracteres",
                 seuil: float = SEUIL):
        """Construit l'index TF-IDF (mode « caracteres » ou « mots »)."""
        self.fiches = fiches or charger_faq()
        self.seuil = seuil
        if mode == "caracteres":
            # char_wb : n-grammes de caractères pris À L'INTÉRIEUR des mots (bordés d'espaces).
            # sublinear_tf : on utilise 1 + log(tf) au lieu de tf (un mot répété 10 fois ne pèse pas 10×).
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        elif mode == "mots":
            # Mots seuls (1-grammes) et paires de mots consécutifs (2-grammes).
            self.vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
        else:
            raise ValueError(mode)
        # Chaque fiche est indexée en PLUSIEURS entrées : sa question, chacun de ses
        # mots-clés (formulations attendues, dialecte, arabe) et sa réponse.
        # Score d'une fiche = score de sa meilleure entrée. Ainsi une question
        # courte (« Vous acceptez la CNAM ? ») n'est pas « diluée » dans une longue fiche.
        docs, fiche_de = [], []
        for k, f in enumerate(self.fiches):
            # [*liste] : « étale » les mots-clés au milieu de la liste.
            for morceau in [f.question, *f.mots_cles.split(";"), f.reponse]:
                if _nettoyer(morceau):
                    docs.append(_nettoyer(morceau))
                    fiche_de.append(k)          # fiche_de[i] = numéro de la fiche du document i
        self._fiche_de = np.array(fiche_de)
        # fit_transform apprend le vocabulaire + les IDF, puis renvoie la matrice (documents × n-grammes).
        self.matrice = self.vec.fit_transform(docs)

    def _tarif_consultation(self, code: str, specialite: str) -> ReponseFAQ | None:
        """Fiche de tarif d'une consultation de cette spécialité ; pour un spécialiste, la réponse nomme
        la spécialité (« En gynécologie-obstétrique, une consultation de spécialiste coûte… »)."""
        fid = FICHE_TARIF_CONSULTATION.get(code, FICHE_TARIF_SPECIALISTE)
        fiche = next((f for f in self.fiches if f.id == fid), None)
        if fiche is None:
            return None
        message = fiche.reponse
        if fid == FICHE_TARIF_SPECIALISTE:
            # « ORL » reste en majuscules ; sinon minuscule initiale (« gynécologie-obstétrique »).
            nom = specialite if specialite.isupper() else specialite[:1].lower() + specialite[1:]
            message = f"En {nom}, {message[:1].lower()}{message[1:]}"
        return ReponseFAQ(fiche, 1.0, [(fid, 1.0)], message, False)

    def scores(self, question: str) -> np.ndarray:
        """Similarité cosinus (0 à 1) entre la question et chaque fiche."""
        q = self.vec.transform([_nettoyer(question)])     # même vocabulaire que l'index
        s = cosine_similarity(q, self.matrice)[0]          # un score par DOCUMENT (entrée)
        out = np.zeros(len(self.fiches))
        # np.maximum.at : pour chaque document i, out[fiche_de[i]] = max(out[fiche_de[i]], s[i]).
        # Ramène les scores par document à un score par FICHE (le maximum de ses entrées).
        np.maximum.at(out, self._fiche_de, s)
        return out

    def repondre(self, question: str, contexte: str | None = None,
                 consultation: tuple[str, str] | None = None) -> ReponseFAQ:
        """Réponse de la meilleure fiche, ou message « je n'ai pas cette information » + transfert.

        contexte : l'objet de la conversation (« examen sang », nom de la prestation). Il complète une
        question SANS objet (« prix », « c'est combien ? ») : « prix » seul donnait le tarif d'une
        consultation de médecine générale, alors que le patient parlait d'une prise de sang."""
        if consultation and type_question(question) == "tarifs":
            # consultation = (code, nom de la spécialité), trouvés par la recherche de prestation
            # (floue, tolère les fautes) : la fiche de tarif est choisie par la spécialité.
            r = self._tarif_consultation(*consultation)
            if r is not None:
                return r
        seule = question                          # la question telle que dite, sans le contexte
        if contexte and not objet_question(question):
            question = f"{question} {contexte}"
        s = self.scores(question)
        sujet = type_question(question)
        if sujet is not None:
            masque = np.array([f.sujet == sujet for f in self.fiches])
            # Le contexte aide à choisir PARMI les fiches du type demandé, jamais à changer de type :
            # « quels sont vos horaires ? » + « consultation dermatologique » ramenait un TARIF. Si aucune
            # fiche du type n'est assez proche avec le contexte, on reprend la question seule.
            if question != seule and masque.any() and s[masque].max() < self.seuil:
                question, s = seule, self.scores(seule)
            # Seules les fiches du type demandé restent candidates (masque : les autres valent 0) ; parmi
            # elles, on classe par l'OBJET seul (« irm », « examen sang ») : le mot de type (« prix »),
            # commun à toutes, ne doit plus départager (« prix IRM » donnait le tarif d'une consultation).
            masque = np.array([f.sujet == sujet for f in self.fiches])
            objet = objet_question(question)
            if objet:
                s_objet = self.scores(objet)
                if (s_objet[masque] >= self.seuil).any():
                    s = s_objet
            if masque.any() and s[masque].max() >= self.seuil:
                s = np.where(masque, s, 0.0)
        ordre = np.argsort(-s)[:3]     # indices des 3 meilleures fiches (tri décroissant grâce au « - »)
        top = [(self.fiches[i].id, round(float(s[i]), 3)) for i in ordre]
        best = int(ordre[0])
        if s[best] < self.seuil:
            return ReponseFAQ(None, float(s[best]), top, MESSAGE_INCONNU, True)
        fiche = self.fiches[best]
        return ReponseFAQ(fiche, float(s[best]), top, fiche.reponse, False)
