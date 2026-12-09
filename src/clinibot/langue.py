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

# Une lettre suivie d'un chiffre arabizi, OU un chiffre arabizi suivi d'une lettre :
# trouve « n7 » dans « n7eb » ou « 3a » dans « 3andi ».
_ARABIZI = re.compile(r"[a-z][235789]|[235789][a-z]")
# Mots français qui mélangent aussi chiffres et lettres et qu'il ne faut PAS prendre pour de
# l'arabizi : « 10h30 », « 2e », « 1er », « 3eme », « 25ans », « 5mn », « 500mg »…
# ^…$ : le mot entier doit correspondre ; (?:…) regroupe les suffixes possibles.
_FRANCAIS_CHIFFRE = re.compile(r"^\d+(?:h\d*|e|er|ere|eme|emes|nd|nde|ans?|mn|min|mois|kg|cm|mg|ml)$")
# Plage Unicode U+0600–U+06FF : le bloc des caractères arabes.
_ARABE = re.compile(r"[؀-ۿ]")
# Mots courants du dialecte écrits sans chiffre (un `set` permet un test « in » très rapide).
_MOTS_DIALECTE = set("""nheb nhebb nhab n7eb chnowa chnoua chnouwa barcha behi famma fama mouch mech
    kifech kifeh kifach wakteh waktech wakteh bech lazem lazemni lazmou lazmha rani rahi chkoun chkon
    chwaya chouia chouaya nchouf nahki nkalem yezzi sahbi ena enti inti howa hiya ahna ismi esmi
    tbib tbiba ey eyh ih iyeh mta3 mte3i maw3ed""".split())


def est_dialecte(texte: str) -> bool:
    """True si la phrase est en dialecte / arabe (hors du périmètre « français seulement »)."""
    # Indice 1 : un seul caractère arabe suffit.
    if _ARABE.search(texte or ""):
        return True
    mots = normaliser(texte).split()
    # Indice 2 : un mot arabizi (lettres + chiffres) qui n'est pas une heure ou un ordinal français.
    if any(_ARABIZI.search(m) and not _FRANCAIS_CHIFFRE.match(m) for m in mots):
        return True
    # Indice 3 : au moins deux mots du dialecte. sum() sur des booléens compte les True
    # (True vaut 1, False vaut 0). Deux mots exigés car « ey » ou « ena » isolés sont ambigus.
    return sum(m in _MOTS_DIALECTE for m in mots) >= 2


# Messages lus au patient : 1er refus poli, puis transfert si le dialecte revient.
MSG_FRANCAIS = ("Je suis désolé, je ne comprends que le français. "
                "Pouvez-vous reformuler votre demande en français, s'il vous plaît ?")
MSG_TRANSFERT_LANGUE = ("Je vous mets en relation avec un membre de l'équipe qui pourra vous répondre. "
                        "Merci de patienter.")
