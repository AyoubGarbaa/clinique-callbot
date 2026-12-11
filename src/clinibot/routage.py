"""WP3 — Routage d'un tour : texte transcrit → que fait-on ?

    texte ──► ① script d'urgence ── oui ──► message fixe (NUMERO_URGENCE) + TRANSFERT (NUMERO_TRANSFERT)
                     │ non
                     ▼
              ② détecteur de frustration (MLP, étape 6) ── frustré ──► excuse + TRANSFERT humain
                     │ non
                     ▼
              ③ qualification (4 branches) : modèle d'intention (modèle 2) sous garde des règles,
                ou règles seules (QUALIFICATION=regles dans le .env)
                     ├─ nouveau_rdv   ──► Bot niveau 1 (bot.py) : identifier / clarifier / proposer_MG
                     ├─ rdv_existant  ──► agent virtuel (étape 8)
                     ├─ info_generale ──► ④ RAG sur la FAQ ──► réponse, ou transfert si rien trouvé
                     ├─ autre         ──► TRANSFERT humain (résultats, question médicale…)
                     └─ inconnue      ──► reposer la question fermée

L'urgence passe AVANT tout : elle est testée à chaque tour, quelle que soit la
branche en cours. Le détecteur de frustration n'est même pas appelé quand une urgence
est trouvée : une urgence ne peut donc JAMAIS être traitée comme de la frustration
(« il ne respire plus, vous ne comprenez rien ! » doit donner le 190, pas une excuse).

Le seuil de décision du détecteur est celui choisi sur la validation à l'étape 6 ;
il est enregistré avec le modèle (models/frustration_mlp.pt) et relu ici, jamais recopié.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

from clinibot.bot import Bot, _sans_outils
from clinibot.faq import FAQ, objet_question, type_question
from clinibot.frustration import FICHIER_MODELE, DetecteurFrustration, regle_frustration
from clinibot.config import lire
from clinibot.qualification import QUESTION_FERMEE, qualifier
from clinibot.urgence import detecter_urgence

MSG_TRANSFERT_AUTRE = ("Je ne peux pas répondre à cette demande, et je ne donne jamais d'avis "
                       "médical. Je vous mets en relation avec un membre de l'équipe, "
                       "merci de patienter.")
MSG_FRUSTRATION = ("Je suis désolé pour ce désagrément. Je vous mets en relation avec un membre "
                   "de l'équipe, merci de patienter.")

# Un détecteur : texte → (frustré ?, probabilité). DetecteurFrustration en est un.
# Callable[[str], …] = « toute fonction (ou objet appelable) qui prend une chaîne ».
# Cela permet aux tests de passer un faux détecteur simple (lambda) à la place du MLP.
Detecteur = Callable[[str], "tuple[bool, float]"]
AUTO = "auto"


@dataclass
class DecisionRoutage:
    """Ce que le routeur a décidé pour une phrase (et pourquoi)."""
    etape: str                 # "urgence" | "frustration" | "qualification"
    branche: str | None        # branche retenue (None si urgence ou frustration)
    action: str                # script_urgence · transferer_humain · repondre_FAQ
                               # · identifier · clarifier · proposer_MG (Bot)
                               # · vers_agent · question_fermee
    message: str | None        # texte à lire au patient (None si la suite du pipeline répond)
    transfert: bool
    details: dict = field(default_factory=dict)  # explication (motifs trouvés, scores, fiche FAQ)


class Routeur:
    """Enchaîne urgence → frustration → qualification → (Bot | FAQ | agent | transfert)."""

    def __init__(self, faq: FAQ | None = None, bot: Bot | None = None,
                 frustration: Detecteur | None | str = AUTO, intention=AUTO):
        """`frustration` : "auto" charge le MLP de l'étape 6 s'il existe ; None le désactive
        (évaluation de la qualification seule) ; ou tout détecteur texte → (bool, proba).

        `intention` (modèle 2, qualification par un modèle) : "auto" charge le classifieur
        d'intention s'il existe, sauf si QUALIFICATION=regles dans le .env ; None = règles seules ;
        ou tout classifieur texte → (branche, proba) avec un attribut `seuil`."""
        self.faq = faq or FAQ()
        if bot is None:
            # Choix de la prestation (PRESTATION dans le .env), si le modèle 4 est entraîné :
            #   modele (défaut) hybride : règles (gazetteer) + recherche floue + modèle 4 en repli
            #                   et en accord (rétabli le 11/12/2026 : meilleurs scores mesurés)
            #   seul            le modèle 4 SEUL, sans gazetteer ni recherche floue
            #   flou            recherche floue seule
            from .prestation import FICHIER_MODELE as MODELE_PREST, ClassifieurPrestation
            mode = lire("PRESTATION", "modele")
            if not MODELE_PREST.exists() or mode == "flou":
                bot = Bot()
            else:
                bot = Bot(classifieur=ClassifieurPrestation(), seul=(mode != "modele"))
        self.bot = bot
        if frustration == AUTO:
            if FICHIER_MODELE.exists():
                frustration = DetecteurFrustration()
            else:
                warnings.warn(f"{FICHIER_MODELE} absent (scripts/train_frustration.py) : "
                              "routage SANS détecteur de frustration.", stacklevel=2)
                frustration = None
        self.frustration = frustration
        if intention == AUTO:
            from .intention import FICHIER_MODELE as MODELE_INT, ClassifieurIntention
            if lire("QUALIFICATION", "modele") == "regles":
                intention = None                         # choix explicite : règles seules
            elif MODELE_INT.exists():
                intention = ClassifieurIntention()
            else:
                warnings.warn(f"{MODELE_INT} absent (scripts/train_intentions.py) : "
                              "qualification par les RÈGLES seules.", stacklevel=2)
                intention = None
        self.intention = intention

    def consultation_citee(self, texte: str, prestation_defaut: str | None = None) -> tuple[str, str] | None:
        """Question de TARIF : (code, nom de la spécialité) de la consultation dont parle la phrase, ou None.

        Utilise la même recherche que la prise de rendez-vous (floue + modèle 4) : elle tolère les fautes
        (« genycoloque » → Consultation gynécologique). Sans prestation dans la phrase, `prestation_defaut`
        (celle déjà choisie dans le dialogue) sert. None si ce n'est pas une consultation (« prix IRM » :
        la FAQ garde sa recherche habituelle)."""
        if type_question(texte) != "tarifs":
            return None
        # « c'est combien ? » ne nomme rien : la recherche (avec le modèle 4) y renvoie des candidats
        # au hasard ; on prend alors la prestation déjà choisie dans le dialogue.
        top = self.bot.identifier(texte).top if objet_question(texte) else []
        pid = top[0] if top else prestation_defaut
        p = self.bot.prestations.get(pid) if pid else None
        if p is None or "consultation" not in p.type:
            return None
        return p.specialite, self.bot.noms_specialites.get(p.specialite, p.specialite)

    def router(self, texte: str, contexte: str | None = None) -> DecisionRoutage:
        """Décide quoi faire d'une phrase du patient (voir le schéma en tête de fichier).

        contexte : l'objet de la conversation (« examen sang »), qui complète une question d'information
        sans objet (« prix », « c'est combien ? ») pour la recherche dans la FAQ."""
        # ① Urgence, toujours en premier.
        u = detecter_urgence(texte)
        if u.urgence:
            return DecisionRoutage("urgence", None, "script_urgence", u.message, True,
                                   {"groupes": u.groupes, "extraits": u.extraits})

        # ② Frustration (si un détecteur est disponible).
        det = {}
        # Une phrase sans aucun mot utile (« bonsoir », « allô ») ne peut pas exprimer une frustration :
        # le MLP y voyait une alerte (« bonsoir » transféré). Le lexique, lui, reste vérifié par le MLP
        # sur toute phrase qui contient des mots (« je raccroche »).
        if self.frustration is not None and _sans_outils(texte):
            frustre, p = self.frustration(texte)
            det["proba_frustration"] = round(float(p), 3)
            if frustre and not regle_frustration(texte) and type_question(texte):
                # Garde-fou : le MLP SEUL (aucun mot du lexique) ne transfère pas une question pratique
                # reconnue (prix, horaires, résultats, CNAM). « quels sont vos horaires » (0,78) et
                # « Vous êtes conventionnés avec la CNAM ? » (0,92) partaient chez un humain avec des
                # excuses. Sur les données du projet : 0 phrase frustrée perdue.
                frustre = False
                det["frustration_ignoree"] = True
            if frustre:
                return DecisionRoutage("frustration", None, "transferer_humain", MSG_FRUSTRATION,
                                       True, det)

        # ③ Qualification en 4 branches.
        # Modèle d'intention (avec ses garde-fous, intention.py) s'il est chargé, sinon règles seules.
        if self.intention is not None:
            from .intention import qualifier_avec_modele
            q = qualifier_avec_modele(texte, self.intention)
        else:
            q = qualifier(texte)
        # `det |= {...}` fusionne le dict de droite dans `det` (Python ≥ 3.9).
        det |= {"scores": q.scores, "indices": q.indices, "ambigu": q.ambigu,
                "qualification": q.source, "proba_intention": q.proba_modele}
        if q.branche == "autre":
            return DecisionRoutage("qualification", "autre", "transferer_humain",
                                   MSG_TRANSFERT_AUTRE, True, det)
        if q.branche == "info_generale":
            # ④ Recherche dans la FAQ.
            r = self.faq.repondre(texte, contexte, self.consultation_citee(texte))
            det |= {"faq": r.fiche.id if r.fiche else None, "score_faq": round(r.score, 3),
                    "candidats": r.candidats}
            action = "transferer_humain" if r.transfert else "repondre_FAQ"
            return DecisionRoutage("qualification", "info_generale", action, r.message,
                                   r.transfert, det)
        if q.branche == "nouveau_rdv":
            # Bot niveau 1 (étape 5) : identifier · clarifier · proposer_MG
            b = self.bot.identifier(texte)
            det |= {"bot_top": b.top[:3], "bot_confiance": b.confiance, "bot_raisons": b.raisons,
                    "prestation": b.prestation_id}
            return DecisionRoutage("qualification", "nouveau_rdv", b.action, b.message, False, det)
        if q.branche == "rdv_existant":
            return DecisionRoutage("qualification", "rdv_existant", "vers_agent", None, False, det)
        # Aucune branche reconnue : on pose la question fermée (« nouveau rendez-vous, … ? »).
        return DecisionRoutage("qualification", "inconnue", "question_fermee",
                               QUESTION_FERMEE, False, det)
