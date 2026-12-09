"""WP2 — Word Error Rate (WER), implémenté à la main pour pouvoir l'expliquer.

WER = (S + D + I) / N
    S = substitutions, D = suppressions, I = insertions,
    N = nombre de mots de la référence.

On aligne la référence et l'hypothèse par distance d'édition (Levenshtein)
sur les MOTS, par programmation dynamique, puis on remonte le chemin pour
compter S, D et I.

Normalisation avant comparaison (sinon on pénalise des différences sans
importance) : minuscules, apostrophes et tirets → espaces, ponctuation
supprimée. Les accents sont CONSERVÉS : « écho » ≠ « echo » est une vraie
erreur de reconnaissance pour notre catalogue.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)   # tout ce qui n'est ni lettre/chiffre ni blanc


def normalize(text: str) -> list[str]:
    """Liste des mots de `text`, en minuscules, sans ponctuation (accents conservés)."""
    # NFC recompose les accents (« e » + « ´ » → « é ») pour que deux écritures d'un même mot soient égales.
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[’'\-]", " ", text)   # « j'ai » → « j ai », « rendez-vous » → « rendez vous »
    text = _PUNCT.sub(" ", text)
    return text.split()


@dataclass
class WerDetail:
    """Résultat détaillé d'une comparaison référence / hypothèse."""
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    n_ref: int
    errors: list[tuple[str, str, str]]  # (type, mot_ref, mot_hyp)


def wer_detail(reference: str, hypothesis: str) -> WerDetail:
    """WER entre la phrase attendue (`reference`) et la transcription (`hypothesis`), avec le détail."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    n, m = len(ref), len(hyp)
    # d[i][j] = coût minimal pour transformer ref[:i] en hyp[:j]
    # Matrice (n+1) × (m+1) remplie de 0 ; la ligne/colonne 0 représente « aucun mot ».
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i          # transformer i mots en rien : i suppressions
    for j in range(m + 1):
        d[0][j] = j          # transformer rien en j mots : j insertions
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            # Trois façons d'arriver en (i, j) ; on garde la moins chère.
            d[i][j] = min(d[i - 1][j] + 1,         # suppression
                          d[i][j - 1] + 1,         # insertion
                          d[i - 1][j - 1] + cost)  # substitution / correct

    # remontée du chemin optimal
    # On part du coin (n, m) et on revient vers (0, 0) en refaisant le choix qui a donné le minimum.
    i, j, s, dl, ins, errors = n, m, 0, 0, 0, []
    while i > 0 or j > 0:
        # Diagonale : (ref[i-1] != hyp[j-1]) vaut True=1 ou False=0, c'est le même `cost` qu'au-dessus.
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                s += 1
                errors.append(("S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            # Vers le haut : un mot de la référence a disparu.
            dl += 1
            errors.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            # Vers la gauche : un mot en trop dans la transcription.
            ins += 1
            errors.append(("I", "", hyp[j - 1]))
            j -= 1
    errors.reverse()   # la remontée produit les erreurs de la fin vers le début
    total = s + dl + ins
    # Référence vide : WER = 1 si la transcription contient quelque chose, sinon 0 (float(True) = 1.0).
    w = total / n if n else float(m > 0)
    return WerDetail(w, s, dl, ins, n, errors)


def wer(reference: str, hypothesis: str) -> float:
    """Seulement la valeur du WER (raccourci de wer_detail)."""
    return wer_detail(reference, hypothesis).wer


def corpus_wer(pairs: list[tuple[str, str]]) -> float:
    """WER global = somme des erreurs / somme des mots (et non moyenne des WER)."""
    # Ainsi une phrase de 2 mots ne pèse pas autant qu'une phrase de 20 mots.
    errs = refs = 0
    for r, h in pairs:
        d = wer_detail(r, h)
        errs += d.substitutions + d.deletions + d.insertions
        refs += d.n_ref
    return errs / refs if refs else 0.0
