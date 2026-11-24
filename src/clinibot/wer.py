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

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[’'\-]", " ", text)
    text = _PUNCT.sub(" ", text)
    return text.split()


@dataclass
class WerDetail:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    n_ref: int
    errors: list[tuple[str, str, str]]  # (type, mot_ref, mot_hyp)


def wer_detail(reference: str, hypothesis: str) -> WerDetail:
    ref, hyp = normalize(reference), normalize(hypothesis)
    n, m = len(ref), len(hyp)
    # d[i][j] = coût minimal pour transformer ref[:i] en hyp[:j]
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1,         # suppression
                          d[i][j - 1] + 1,         # insertion
                          d[i - 1][j - 1] + cost)  # substitution / correct

    # remontée du chemin optimal
    i, j, s, dl, ins, errors = n, m, 0, 0, 0, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                s += 1
                errors.append(("S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dl += 1
            errors.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ins += 1
            errors.append(("I", "", hyp[j - 1]))
            j -= 1
    errors.reverse()
    total = s + dl + ins
    w = total / n if n else float(m > 0)
    return WerDetail(w, s, dl, ins, n, errors)


def wer(reference: str, hypothesis: str) -> float:
    return wer_detail(reference, hypothesis).wer


def corpus_wer(pairs: list[tuple[str, str]]) -> float:
    """WER global = somme des erreurs / somme des mots (et non moyenne des WER)."""
    errs = refs = 0
    for r, h in pairs:
        d = wer_detail(r, h)
        errs += d.substitutions + d.deletions + d.insertions
        refs += d.n_ref
    return errs / refs if refs else 0.0
