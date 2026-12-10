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


# ---------------------------------------------------------------------------------------------------
# Numéro de téléphone dicté en lettres
# ---------------------------------------------------------------------------------------------------
# Whisper écrit d'habitude les chiffres (« 8 8 7 7 »), mais pas toujours : « huit huit sept sept »,
# ou par paires à la tunisienne « quatre-vingt-huit, soixante-dix-sept ». Quand l'agent attend un
# numéro, ces mots sont remplacés par des chiffres avant toute analyse (et avant le journal, qui
# masque ainsi le numéro).
_CHIFFRES_MOTS = {"zero": 0, "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
                  "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "treize": 13,
                  "quatorze": 14, "quinze": 15, "seize": 16}
_DIZAINES_MOTS = {"vingt": 20, "vingts": 20, "trente": 30, "quarante": 40, "cinquante": 50,
                  "soixante": 60, "septante": 70, "huitante": 80, "octante": 80, "nonante": 90}


def _cle(mot: str) -> str:
    """Forme de comparaison d'un mot : minuscules, sans accent ni ponctuation (« Zéro, » → « zero »)."""
    return normaliser(mot).replace(" ", "")


def _unite(mots: list[str], i: int, maxi: int) -> tuple[int, int]:
    """Lit à la position i un nombre de 1 à `maxi` (« sept », « dix-sept ») ; renvoie (valeur, nb de mots), (0, 0) sinon."""
    if i < len(mots) and mots[i] == "et":                      # « vingt et un », « soixante et onze »
        v, n = _unite(mots, i + 1, maxi)
        return (v, n + 1) if n else (0, 0)
    if i >= len(mots) or mots[i] not in _CHIFFRES_MOTS or _CHIFFRES_MOTS[mots[i]] == 0:
        return 0, 0
    v = _CHIFFRES_MOTS[mots[i]]
    # « dix-sept », « dix-huit », « dix-neuf » : deux mots pour un nombre.
    if v == 10 and i + 1 < len(mots) and mots[i + 1] in ("sept", "huit", "neuf"):
        v, n = 10 + _CHIFFRES_MOTS[mots[i + 1]], 2
    else:
        n = 1
    return (v, n) if v <= maxi else (0, 0)


def chiffres_dictes(texte: str) -> str:
    """Remplace les nombres de 0 à 99 écrits en lettres par des chiffres.

    « huit huit, sept sept » → « 8 8, 7 7 » ; « quatre-vingt-huit soixante-dix-sept » → « 88 77 ».
    Le reste de la phrase est gardé tel quel. « un » / « une » ne deviennent 1 que s'ils touchent un
    autre nombre (« c'est un numéro » reste intact).
    """
    # Découpe en mots ET séparateurs (espaces, tirets, ponctuation), pour pouvoir recoller le reste.
    morceaux = re.split(r"([\s\-,.;:!?]+)", texte or "")
    mots_idx = [k for k in range(0, len(morceaux), 2) if morceaux[k]]
    cles = [_cle(morceaux[k]) for k in mots_idx]
    sortie: dict[int, str] = {}          # position du 1er mot du nombre → chiffres
    effaces: set[int] = set()            # autres mots du même nombre (à supprimer)
    nombre_de: dict[int, int] = {}       # position d'un mot → n° du nombre dont il fait partie
    i = 0
    while i < len(cles):
        m, v, n = cles[i], None, 0
        if m == "quatre" and i + 1 < len(cles) and cles[i + 1] in ("vingt", "vingts"):
            u, k = _unite(cles, i + 2, 19)                     # quatre-vingt(-dix-huit)
            v, n = 80 + u, 2 + k
        elif m in _DIZAINES_MOTS:
            d = _DIZAINES_MOTS[m]
            u, k = _unite(cles, i + 1, 19 if d == 60 else 9)   # soixante-dix-sept → 77
            v, n = d + u, 1 + k
        elif m in _CHIFFRES_MOTS:
            u, k = _unite(cles, i, 19)
            v, n = (u, k) if k else (0, 1)                     # « zéro »
        if v is not None:
            seul_un = m in ("un", "une") and n == 1
            voisin = [cles[j] for j in (i - 1, i + 1) if 0 <= j < len(cles)]
            if seul_un and not any(w.isdigit() or w in _CHIFFRES_MOTS or w in _DIZAINES_MOTS for w in voisin):
                i += 1
                continue                                       # article « un » : pas un chiffre
            sortie[mots_idx[i]] = str(v)
            effaces.update(mots_idx[i + 1:i + n])
            for k in mots_idx[i:i + n]:
                nombre_de[k] = i
            i += n
        else:
            i += 1
    if not sortie:
        return texte or ""
    res = []
    for k, morceau in enumerate(morceaux):
        if k in sortie:
            res.append(sortie[k])
        elif k in effaces:
            continue
        elif k % 2 == 1 and nombre_de.get(k - 1, -1) == nombre_de.get(k + 1, -2):
            continue                     # tiret ou espace À L'INTÉRIEUR d'un nombre (« quatre-vingt-huit »)
        else:
            res.append(morceau)
    return "".join(res)
