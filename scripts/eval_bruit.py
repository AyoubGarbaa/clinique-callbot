"""Robustesse au BRUIT de transcription : règles seules contre hybride (règles + modèle).

Le texte réel vient de Whisper : sans accents ni ponctuation fiables, avec des mots écorchés
(« anuler mon rendevou », « derma tologue »). Les règles ont été écrites et ajustées sur du texte
propre ; les embeddings, eux, comparent le SENS. Ce test est le plus équitable des deux côtés :
ni les règles ni les modèles n'ont été ajustés sur ces textes bruités.

Niveaux (bruit appliqué aux phrases de test, graine fixe, 5 tirages par niveau de fautes) :
    propre            le texte tel qu'il est écrit
    brut              minuscules, sans accents ni ponctuation (sortie typique d'une transcription)
    brut + k % fautes chaque mot de 4 lettres ou plus est écorché avec la probabilité k : lettre
                      oubliée, doublée, inversée, voyelle remplacée, ou mot coupé en deux

Deux tâches :
    modèle 2  qualification du premier tour (391 phrases non urgentes des 416) ;
    modèle 3  réponses aux questions fermées (120 réponses du test externe).
Pour le modèle 3, « faux oui » est aussi compté (réponse lue oui alors que le patient n'a pas dit oui).

Sorties : results/bruit_resume.md, results/bruit_courbes.png.      Usage : python scripts/eval_bruit.py
"""
from __future__ import annotations

import random
import sys
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.frustration import encoder  # noqa: E402
from clinibot.intention import ClassifieurIntention  # noqa: E402
from clinibot.qualification import qualifier  # noqa: E402
from clinibot.reponses import CLASSES, ClassifieurReponses  # noqa: E402
from clinibot.training import predire_proba  # noqa: E402
from train_frustration import BLEU, ENCRE, ENCRE2, ORANGE, _axes_sobres  # noqa: E402
import train_intentions  # noqa: E402
import train_reponses  # noqa: E402

RES = ROOT / "results"
GRAINE = 42
TIRAGES = 5
NIVEAUX = [("propre", None), ("brut", 0.0), ("brut + 10 %", 0.10), ("brut + 20 %", 0.20), ("brut + 30 %", 0.30)]
VOYELLES = "aeiou"


def brut(texte: str) -> str:
    """Minuscules, sans accents ni ponctuation (apostrophes et tirets → espace)."""
    t = unicodedata.normalize("NFKD", texte.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = "".join(c if c.isalnum() or c.isspace() else " " for c in t)
    return " ".join(t.split())


def ecorcher(mot: str, rng: random.Random) -> str:
    """Une faute de transcription sur un mot : lettre oubliée, doublée, inversée, voyelle changée, coupure."""
    i = rng.randrange(1, len(mot) - 1)                   # jamais la première lettre
    op = rng.choice(["oubli", "double", "inversion", "voyelle", "coupure"])
    if op == "oubli":
        return mot[:i] + mot[i + 1:]
    if op == "double":
        return mot[:i] + mot[i] + mot[i:]
    if op == "inversion":
        return mot[:i] + mot[i + 1] + mot[i] + mot[i + 2:]
    if op == "voyelle":
        pos = [k for k, c in enumerate(mot) if c in VOYELLES and k > 0]
        if not pos:
            return mot
        k = rng.choice(pos)
        return mot[:k] + rng.choice([v for v in VOYELLES if v != mot[k]]) + mot[k + 1:]
    return mot[:i] + " " + mot[i:]                       # coupure : « derma tologue »


def bruiter(texte: str, taux: float | None, rng: random.Random) -> str:
    """Le texte au niveau de bruit demandé (None = propre)."""
    if taux is None:
        return texte
    return " ".join(ecorcher(m, rng) if len(m) >= 4 and rng.random() < taux else m for m in brut(texte).split())


def evaluer(textes, verite, methode, taux) -> list[float]:
    """Accuracy (et autres mesures) d'une méthode sur les textes bruités, moyenne de plusieurs tirages."""
    n = 1 if taux in (None, 0.0) else TIRAGES
    # Une graine par (tirage k, phrase j) : chaque phrase est écorchée de la même façon d'une exécution à
    # l'autre, et les deux méthodes (règles, hybride) voient EXACTEMENT les mêmes textes bruités.
    # 7919 (un nombre premier) écarte les graines de deux tirages voisins.
    return [methode([bruiter(t, taux, random.Random(GRAINE * 1000 + k * 7919 + j)) for j, t in enumerate(textes)],
                    verite) for k in range(n)]


def main() -> int:
    """Les deux tâches, tous les niveaux ; tableau + figure."""
    pp = pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv")
    ext3 = pp[pp.urgence == 0].reset_index(drop=True)
    ext4 = pd.read_csv(ROOT / "data" / "phrases" / "reponses_test.csv")
    c3, c4 = ClassifieurIntention(), ClassifieurReponses()

    def qualif_regles(ts, v):
        """Accuracy des règles seules (sans le modèle 2) sur la qualification."""
        return np.mean([qualifier(t).branche == b for t, b in zip(ts, v)])

    def qualif_hybride(ts, v):
        """Accuracy de l'hybride (règles + modèle 2, mêmes garde-fous que l'agent) ; embeddings en un seul lot."""
        P = predire_proba(c3.modele, encoder(ts, cache=False))
        return np.mean([train_intentions.hybride(t, qualifier(t), p, c3.seuil) == b for t, p, b in zip(ts, P, v)])

    def oui_non(ts, v, hybride: bool):
        """Réponses fermées : (accuracy, nombre de faux oui), règles seules ou hybride avec le modèle 3."""
        if hybride:
            P = predire_proba(c4.modele, encoder(ts, cache=False))
            pred = [train_reponses.hybride(t, p, c4.seuil) for t, p in zip(ts, P)]
        else:
            pred = [train_reponses.regles(t) for t in ts]
        pred, v = np.array(pred), np.array(v)
        return (pred == v).mean(), int(((pred == "oui") & (v != "oui")).sum())

    lignes = []
    for nom, taux in NIVEAUX:
        r3 = evaluer(ext3.texte, ext3.branche, qualif_regles, taux)
        h3 = evaluer(ext3.texte, ext3.branche, qualif_hybride, taux)
        r4 = evaluer(ext4.texte, ext4.classe, lambda ts, v: oui_non(ts, v, False), taux)
        h4 = evaluer(ext4.texte, ext4.classe, lambda ts, v: oui_non(ts, v, True), taux)
        lignes.append({"niveau": nom,
                       "M2 règles": np.mean(r3), "M2 hybride": np.mean(h3),
                       "M3 règles": np.mean([a for a, _ in r4]), "M3 hybride": np.mean([a for a, _ in h4]),
                       "M3 faux oui règles": np.mean([f for _, f in r4]),
                       "M3 faux oui hybride": np.mean([f for _, f in h4])})
        print(f"{nom:13} M2 règles {lignes[-1]['M2 règles']:.3f} hybride {lignes[-1]['M2 hybride']:.3f} │ "
              f"M3 règles {lignes[-1]['M3 règles']:.3f} hybride {lignes[-1]['M3 hybride']:.3f} "
              f"(faux oui {lignes[-1]['M3 faux oui règles']:.1f} / {lignes[-1]['M3 faux oui hybride']:.1f})")
    t = pd.DataFrame(lignes)

    # --- figure : deux panneaux (une tâche chacun), deux séries, marqueurs différents + étiquettes directes
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    x = np.arange(len(NIVEAUX))
    for ax, (titre, cr, ch) in zip(axes, [("Modèle 2 — qualification (391 phrases)", "M2 règles", "M2 hybride"),
                                          ("Modèle 3 — réponses fermées (120 réponses)", "M3 règles", "M3 hybride")]):
        _axes_sobres(ax)
        for col, couleur, marq, nom in [(cr, ORANGE, "s", "Règles seules"), (ch, BLEU, "o", "Hybride (règles + modèle)")]:
            ax.plot(x, t[col] * 100, color=couleur, linewidth=2, marker=marq, markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=nom, zorder=3)
            ax.annotate(f"{t[col].iloc[-1] * 100:.0f} %", (x[-1], t[col].iloc[-1] * 100), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9, color=ENCRE)
        ax.set_xticks(x, [n for n, _ in NIVEAUX], fontsize=8.5)
        ax.set_title(titre, fontsize=10.5, color=ENCRE, loc="left")
        ax.set_xlim(-0.3, len(NIVEAUX) - 0.4)
    axes[0].set_ylabel("Accuracy (%)", color=ENCRE2, fontsize=9.5)
    axes[0].set_ylim(40, 100)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Robustesse au bruit de transcription", fontsize=12, color=ENCRE, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RES / "bruit_courbes.png", dpi=150)

    fmt = dict(index=False, floatfmt=".3f")
    md = ["# Robustesse au bruit de transcription — règles seules contre hybride", "",
          "Généré par `scripts/eval_bruit.py` (graine 42 ; 5 tirages par niveau de fautes, moyenne).", "",
          "- **brut** : minuscules, sans accents ni ponctuation (sortie typique d'une transcription).",
          "- **brut + k % fautes** : chaque mot de 4 lettres ou plus est écorché avec la probabilité k "
          "(lettre oubliée, doublée, inversée, voyelle remplacée, mot coupé en deux).",
          "- Ni les règles ni les modèles n'ont été ajustés sur ces textes bruités.", "",
          "Modèle 2 : 391 phrases non urgentes des 416. Modèle 3 : 120 réponses du test externe "
          "(« faux oui » = réponse lue oui alors que le patient n'a pas dit oui ; moyenne sur les tirages).", "",
          t.to_markdown(**fmt), "",
          "Figure : `bruit_courbes.png`."]
    (RES / "bruit_resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
