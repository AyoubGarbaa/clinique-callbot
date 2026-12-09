"""Normalisation du texte, partagée par l'urgence, la qualification et la FAQ.

Le texte vient de Whisper (étape 3) : majuscules, accents et ponctuation
varient d'un appel à l'autre. On ramène tout à une forme simple avant de
chercher des mots-clés :

    « Bonjour, j'AI une Douleur thoracique ! »  →  « bonjour j ai une douleur thoracique »

Choix :
- les accents sont retirés (« échographie » = « echographie ») : ici on cherche
  des mots-clés, une faute d'accent ne doit pas faire rater une urgence ;
- les chiffres sont gardés : en dialecte tunisien écrit en lettres latines,
  3, 7, 9 notent des sons arabes (« 9alb » = cœur, « 3inin » = yeux) ;
- les lettres arabes sont gardées (seules les voyelles courtes, des signes
  combinants, disparaissent).
"""
from __future__ import annotations

import re
import unicodedata

# [^\w\s] : tout caractère qui n'est NI une lettre/chiffre (\w) NI un blanc (\s), donc la ponctuation.
_NON_MOT = re.compile(r"[^\w\s]", flags=re.UNICODE)
# \s+ : une suite d'un ou plusieurs blancs, remplacée plus bas par un seul espace.
_ESPACES = re.compile(r"\s+")


def normaliser(texte: str) -> str:
    """Forme simplifiée d'une phrase : minuscules, sans accents, sans ponctuation, espaces uniques.

    Exemple : « J'ai mal au cœur ! » → « j ai mal au coeur ».
    """
    # NFKD décompose chaque lettre accentuée en « lettre de base + accent » : « é » → « e » + « ´ ».
    # `texte or ""` protège contre None.
    t = unicodedata.normalize("NFKD", texte or "")
    # On jette les signes « combinants » (les accents détachés ci-dessus) : il ne reste que « e ».
    t = "".join(c for c in t if not unicodedata.combining(c))
    # Les ligatures ne sont pas décomposées par NFKD : on les remplace à la main.
    t = t.lower().replace("œ", "oe").replace("æ", "ae")
    # Apostrophes (droite et typographique), accent grave, tiret, souligné et barre → espace,
    # pour que « j'ai » donne deux mots « j ai » et « rendez-vous » donne « rendez vous ».
    t = re.sub(r"[’'`\-_/]", " ", t)
    t = _NON_MOT.sub(" ", t)          # le reste de la ponctuation devient un espace
    return _ESPACES.sub(" ", t).strip()  # espaces multiples → un seul ; pas d'espace aux bords


def compiler(motifs: list[str]) -> re.Pattern:
    """Assemble des motifs (déjà écrits sans accents) en une seule regex.

    Chaque motif doit commencer et finir sur une frontière de mot (\\b) : « os » ne
    doit pas être trouvé dans « dose ». Les motifs peuvent contenir des regex
    simples, ex. « douleurs? » (singulier ou pluriel).
    """
    # \b(?:m1|m2|m3)\b : (?:...) est un groupe « non capturant » qui sert juste à regrouper
    # l'alternative ; les \b autour imposent que le motif soit un mot (ou une suite de mots) entier.
    return re.compile(r"\b(?:" + "|".join(motifs) + r")\b")
