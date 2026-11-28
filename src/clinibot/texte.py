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

_NON_MOT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_ESPACES = re.compile(r"\s+")


def normaliser(texte: str) -> str:
    t = unicodedata.normalize("NFKD", texte or "")
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.lower().replace("œ", "oe").replace("æ", "ae")
    # arabe (extension dialecte) : variantes d'écriture que le STT darija alterne librement.
    # Les hamzas (أ إ آ → ا) et les voyelles brèves sont déjà retirées par NFKD + combining.
    t = t.replace("ة", "ه").replace("ى", "ي").replace("ـ", "")
    t = re.sub(r"[’'`\-_/]", " ", t)
    t = _NON_MOT.sub(" ", t)
    return _ESPACES.sub(" ", t).strip()


def compiler(motifs: list[str]) -> re.Pattern:
    """Assemble des motifs (déjà écrits sans accents) en une seule regex.

    Chaque motif doit commencer et finir sur une frontière de mot (\\b) : « os » ne
    doit pas être trouvé dans « dose ». Les motifs peuvent contenir des regex
    simples, ex. « douleurs? » (singulier ou pluriel).
    """
    return re.compile(r"\b(?:" + "|".join(motifs) + r")\b")
