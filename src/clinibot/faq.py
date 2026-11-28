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


def _nettoyer(texte: str) -> str:
    return " ".join(m for m in normaliser(texte).split() if m not in MOTS_VIDES)


@dataclass
class FicheFAQ:
    id: str
    sujet: str
    question: str
    reponse: str
    mots_cles: str


@dataclass
class ReponseFAQ:
    fiche: FicheFAQ | None       # None si aucune fiche assez proche
    score: float                 # similarité cosinus de la meilleure fiche (0 à 1)
    candidats: list[tuple[str, float]]  # top-3 (id, score), pour le journal / l'analyse
    message: str                 # texte à lire au patient
    transfert: bool              # True → passer la main à l'accueil


def charger_faq(chemin: Path = FAQ_CSV) -> list[FicheFAQ]:
    with open(chemin, encoding="utf-8") as f:
        fiches = [FicheFAQ(**r) for r in csv.DictReader(f)]
    # Extension dialecte : formulations en darija (lettres arabes) ajoutées aux mots-clés.
    # Les RÉPONSES restent celles de faq.csv (validées, en français).
    darija = chemin.with_name("faq_darija_ar.csv")
    if darija.exists():
        with open(darija, encoding="utf-8") as f:
            ajouts = {r["id"]: r["mots_cles"] for r in csv.DictReader(f)}
        for fi in fiches:
            if fi.id in ajouts:
                fi.mots_cles = fi.mots_cles + ";" + ajouts[fi.id]
    return fiches


class FAQ:
    def __init__(self, fiches: list[FicheFAQ] | None = None, mode: str = "caracteres",
                 seuil: float = SEUIL):
        self.fiches = fiches or charger_faq()
        self.seuil = seuil
        if mode == "caracteres":
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        elif mode == "mots":
            self.vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
        else:
            raise ValueError(mode)
        # Chaque fiche est indexée en PLUSIEURS entrées : sa question, chacun de ses
        # mots-clés (formulations attendues, dialecte, arabe) et sa réponse.
        # Score d'une fiche = score de sa meilleure entrée. Ainsi une question
        # courte (« Vous acceptez la CNAM ? ») n'est pas « diluée » dans une longue fiche.
        docs, fiche_de = [], []
        for k, f in enumerate(self.fiches):
            for morceau in [f.question, *f.mots_cles.split(";"), f.reponse]:
                if _nettoyer(morceau):
                    docs.append(_nettoyer(morceau))
                    fiche_de.append(k)
        self._fiche_de = np.array(fiche_de)
        self.matrice = self.vec.fit_transform(docs)

    def scores(self, question: str) -> np.ndarray:
        """Similarité cosinus (0 à 1) entre la question et chaque fiche."""
        q = self.vec.transform([_nettoyer(question)])
        s = cosine_similarity(q, self.matrice)[0]
        out = np.zeros(len(self.fiches))
        np.maximum.at(out, self._fiche_de, s)
        return out

    def repondre(self, question: str) -> ReponseFAQ:
        s = self.scores(question)
        ordre = np.argsort(-s)[:3]
        top = [(self.fiches[i].id, round(float(s[i]), 3)) for i in ordre]
        best = int(ordre[0])
        if s[best] < self.seuil:
            return ReponseFAQ(None, float(s[best]), top, MESSAGE_INCONNU, True)
        fiche = self.fiches[best]
        return ReponseFAQ(fiche, float(s[best]), top, fiche.reponse, False)
