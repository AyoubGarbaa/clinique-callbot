"""Périmètre linguistique : l'agent ne traite QUE le français (décision du projet, étape 9).

Le dialecte tunisien (arabizi : « n7eb maw3ed », « wa9teh y7el el clinique ») et l'arabe sont
reconnus pour être REFUSÉS poliment (« je ne comprends que le français »), puis transférés à un
humain s'ils reviennent. Exception de sécurité : le script d'urgence est testé AVANT ce contrôle et
garde ses motifs en dialecte et en arabe : « bouya ma ya9derch yetnaffes » donne toujours le 190.

Indices (un seul suffit, sauf les mots courants : il en faut deux) :
    - un mot qui mêle lettres et chiffres-lettres de l'arabizi (2, 3, 5, 7, 8, 9 : « 3andi »,
      « n7eb », « ya5i »), en écartant les heures et ordinaux français (« 10h30 », « 2e », « 3ème ») ;
    - des caractères arabes ;
    - au moins DEUX mots courants du dialecte sans chiffre (« nheb », « barcha », « chnowa »…).
"""
from __future__ import annotations

import re

from .texte import normaliser

_ARABIZI = re.compile(r"[a-z][235789]|[235789][a-z]")
_FRANCAIS_CHIFFRE = re.compile(r"^\d+(?:h\d*|e|er|ere|eme|emes|nd|nde|ans?|mn|min|mois|kg|cm|mg|ml)$")
_ARABE = re.compile(r"[؀-ۿ]")
_MOTS_DIALECTE = set("""nheb nhebb nhab n7eb chnowa chnoua chnouwa barcha behi famma fama mouch mech
    kifech kifeh kifach wakteh waktech wakteh bech lazem lazemni lazmou lazmha rani rahi chkoun chkon
    chwaya chouia chouaya nchouf nahki nkalem yezzi sahbi ena enti inti howa hiya ahna ismi esmi
    tbib tbiba ey eyh ih iyeh mta3 mte3i maw3ed""".split())


def est_dialecte(texte: str) -> bool:
    """True si la phrase est en dialecte / arabe (hors du périmètre « français seulement »)."""
    if _ARABE.search(texte or ""):
        return True
    mots = normaliser(texte).split()
    if any(_ARABIZI.search(m) and not _FRANCAIS_CHIFFRE.match(m) for m in mots):
        return True
    return sum(m in _MOTS_DIALECTE for m in mots) >= 2


def langues_acceptees() -> set[str]:
    """LANGUES dans le .env : « fr » (défaut, périmètre noté du projet) ou « fr,darija »
    (extension dialecte : le darija est COMPRIS ; les réponses restent en français)."""
    from .config import lire
    return {x.strip() for x in (lire("LANGUES", "fr") or "fr").lower().split(",") if x.strip()}


def hors_langue(texte: str) -> bool:
    """True si la phrase doit recevoir « je ne comprends que le français »."""
    return "darija" not in langues_acceptees() and est_dialecte(texte)


MSG_FRANCAIS = ("Je suis désolé, je ne comprends que le français. "
                "Pouvez-vous reformuler votre demande en français, s'il vous plaît ?")
MSG_TRANSFERT_LANGUE = ("Je vous mets en relation avec un membre de l'équipe qui pourra vous répondre. "
                        "Merci de patienter.")
