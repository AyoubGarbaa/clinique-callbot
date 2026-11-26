"""WP3 — Routage d'un tour : texte transcrit → que fait-on ?

    texte ──► ① script d'urgence ── oui ──► message fixe (NUMERO_URGENCE) + TRANSFERT (NUMERO_TRANSFERT)
                     │ non
                     ▼
              ② qualification (4 branches, règles)
                     ├─ nouveau_rdv   ──► Bot niveau 1 (bot.py) : identifier / clarifier / proposer_MG
                     ├─ rdv_existant  ──► agent virtuel (étape 8)
                     ├─ info_generale ──► ③ RAG sur la FAQ ──► réponse, ou transfert si rien trouvé
                     ├─ autre         ──► TRANSFERT humain (résultats, question médicale…)
                     └─ inconnue      ──► reposer la question fermée

L'urgence passe AVANT tout : elle est testée à chaque tour, quelle que soit la
branche en cours.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from clinibot.bot import Bot
from clinibot.faq import FAQ
from clinibot.qualification import QUESTION_FERMEE, qualifier
from clinibot.urgence import detecter_urgence

MSG_TRANSFERT_AUTRE = ("Je ne peux pas répondre à cette demande, et je ne donne jamais d'avis "
                       "médical. Je vous mets en relation avec un membre de l'équipe, "
                       "merci de patienter.")


@dataclass
class DecisionRoutage:
    etape: str                 # "urgence" | "qualification"
    branche: str | None        # branche retenue (None si urgence)
    action: str                # script_urgence · transferer_humain · repondre_FAQ
                               # · identifier · clarifier · proposer_MG (Bot)
                               # · vers_agent · question_fermee
    message: str | None        # texte à lire au patient (None si la suite du pipeline répond)
    transfert: bool
    details: dict = field(default_factory=dict)  # explication (motifs trouvés, scores, fiche FAQ)


class Routeur:
    def __init__(self, faq: FAQ | None = None, bot: Bot | None = None):
        self.faq = faq or FAQ()
        self.bot = bot or Bot()

    def router(self, texte: str) -> DecisionRoutage:
        u = detecter_urgence(texte)
        if u.urgence:
            return DecisionRoutage("urgence", None, "script_urgence", u.message, True,
                                   {"groupes": u.groupes, "extraits": u.extraits})

        q = qualifier(texte)
        det = {"scores": q.scores, "indices": q.indices, "ambigu": q.ambigu}
        if q.branche == "autre":
            return DecisionRoutage("qualification", "autre", "transferer_humain",
                                   MSG_TRANSFERT_AUTRE, True, det)
        if q.branche == "info_generale":
            r = self.faq.repondre(texte)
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
        return DecisionRoutage("qualification", "inconnue", "question_fermee",
                               QUESTION_FERMEE, False, det)
