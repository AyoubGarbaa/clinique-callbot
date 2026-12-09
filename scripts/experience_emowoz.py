"""Étape 6 (expérience) — Aide-t-il d'entraîner le détecteur de frustration sur EmoWOZ ?

EmoWOZ (anglais, réservation d'hôtels / restaurants / trains ; CC BY-NC 4.0) est converti par
scripts/build_emowoz.py : « insatisfait » et « abusif » → 1, les autres émotions → 0.
Il ne sert QU'À L'ENTRAÎNEMENT. Validation et test restent nos phrases de clinique, avec le MÊME
découpage que scripts/train_frustration.py :

    A  nos données seules        (train : nos phrases de train)
    B  EmoWOZ seul               (train : 8 230 tours EmoWOZ)
    C  nos données + EmoWOZ      (train : les deux)

Chaque entraînement suit exactement la même procédure que le modèle 1 : même grille de
108 configurations, même graine, même early stopping sur NOTRE validation, seuil choisi sur NOTRE
validation. Seules les données d'entraînement changent.

Sorties : results/emowoz_comparaison.md, results/emowoz_comparaison.csv,
          results/grid_frustration_{A,B,C}.csv, results/emowoz_erreurs.csv
Usage   : python scripts/build_emowoz.py && python scripts/experience_emowoz.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.frustration import encoder  # noqa: E402
from clinibot.training import (choisir_seuil, config_depuis, entrainer, predire_proba,  # noqa: E402
                               recherche_grille, scores)
from train_frustration import GRAINE, RES, charger, taux_fausses_alertes  # noqa: E402

torch.set_num_threads(6)
EMOWOZ = ROOT / "data" / "externe" / "emowoz_frustration.csv"


def main() -> int:
    """Mesure si ajouter EmoWOZ à l'entraînement aide le détecteur de frustration (validation et holdout)."""
    t0 = time.time()
    if not EMOWOZ.exists():
        print("Lancer d'abord : python scripts/build_emowoz.py")
        return 1
    df, ext = charger()
    emo = pd.read_csv(EMOWOZ)
    tr, va, te = (df.jeu == "train").to_numpy(), (df.jeu == "val").to_numpy(), (df.jeu == "test").to_numpy()
    print(f"Nos données : train {tr.sum()} · val {va.sum()} · test {te.sum()} ; "
          f"EmoWOZ : {len(emo)} tours ({emo.frustration.mean():.0%} frustrés) ; externe {len(ext)}")

    X, Xext = encoder(df.texte.tolist()), encoder(ext.texte.tolist())
    print("Embeddings EmoWOZ…")
    Xemo = encoder(emo.texte.tolist())
    y, yext, yemo = df.frustration.to_numpy(), ext.frustration.to_numpy(), emo.frustration.to_numpy()

    jeux = {
        "A": ("nos données seules", X[tr], y[tr]),
        "B": ("EmoWOZ seul", Xemo, yemo),
        "C": ("nos données + EmoWOZ", np.vstack([X[tr], Xemo]), np.concatenate([y[tr], yemo])),
    }
    dte = df[te].reset_index(drop=True)
    lignes, erreurs = [], []
    for cle, (nom, Xtr, ytr) in jeux.items():
        t1 = time.time()
        print(f"\n[{cle}] {nom} : {len(ytr)} phrases d'entraînement — grille…")
        essais = recherche_grille(Xtr, ytr, X[va], y[va], graine=GRAINE)
        pd.DataFrame(essais).to_csv(RES / f"grid_frustration_{cle}.csv", index=False)
        cfg = config_depuis(essais[0])
        modele, hist = entrainer(Xtr, ytr, X[va], y[va], cfg, GRAINE)
        seuil, f1_val = choisir_seuil(y[va], predire_proba(modele, X[va]))
        p_te, p_ext = predire_proba(modele, X[te]), predire_proba(modele, Xext)
        pi, pe = (p_te >= seuil).astype(int), (p_ext >= seuil).astype(int)
        si, se, s05 = scores(y[te], pi), scores(yext, pe), scores(y[te], (p_te >= 0.5).astype(int))
        ligne = {
            "Entraînement": f"{cle} — {nom}", "n train": len(ytr), "config": cfg.nom(),
            "époques": f"{hist['meilleure_epoque']}/{hist['epoques']}", "seuil": seuil,
            "F1 val": f1_val, "P test": si["precision"], "R test": si["rappel"], "F1 test": si["f1"],
            "F1 test (seuil 0,5)": s05["f1"],
            "P ext.": se["precision"], "R ext.": se["rappel"], "F1 ext.": se["f1"],
        }
        for c, d, p in (("inquiétude test", dte, pi), ("colère maladie test", dte, pi),
                        ("frustration autre test", dte, pi), ("inquiétude ext.", ext, pe),
                        ("urgences ext.", ext, pe), ("autres ext.", ext, pe)):
            cat = {"inquiétude test": "inquietude_sante", "colère maladie test": "colere_maladie",
                   "frustration autre test": "frustration_autre", "inquiétude ext.": "inquietude_sante",
                   "urgences ext.": "urgence", "autres ext.": "autre"}[c]
            fa, n = taux_fausses_alertes(d, p, cat)
            ligne[c] = f"{fa}/{n}"
        for lang in ("fr", "mixte", "darija"):
            m = (dte.langue == lang).to_numpy()
            ligne[f"F1 test {lang}"] = scores(y[te][m], pi[m])["f1"]
        lignes.append(ligne)
        for jeu, d, p, pr in (("test", dte, pi, p_te), ("externe", ext, pe, p_ext)):
            m = (d.frustration.to_numpy() != p)
            erreurs.append(d[m].assign(entrainement=cle, jeu=jeu, proba=pr[m].round(3), pred=p[m])
                           [["entrainement", "jeu", "texte", "frustration", "categorie", "langue", "proba", "pred"]])
        print(f"[{cle}] {cfg.nom()} — F1 val {f1_val:.3f}, F1 test {si['f1']:.3f}, "
              f"F1 externe {se['f1']:.3f} ({time.time() - t1:.0f} s)")

    tab = pd.DataFrame(lignes)
    tab.to_csv(RES / "emowoz_comparaison.csv", index=False)
    pd.concat(erreurs).to_csv(RES / "emowoz_erreurs.csv", index=False)

    principales = ["Entraînement", "n train", "seuil", "F1 val", "P test", "R test", "F1 test",
                   "F1 test (seuil 0,5)", "F1 ext.", "P ext.", "R ext."]
    alertes = ["Entraînement", "inquiétude test", "colère maladie test", "frustration autre test",
               "inquiétude ext.", "urgences ext.", "autres ext."]
    langues = ["Entraînement", "F1 test fr", "F1 test mixte", "F1 test darija"]
    md = [
        "# Expérience EmoWOZ — A / B / C (étape 6)", "",
        f"Généré par `scripts/experience_emowoz.py` (graine {GRAINE}, {time.time() - t0:.0f} s). "
        "Même validation et même test (nos phrases de clinique) pour les trois entraînements ; "
        "même grille de 108 configurations, même early stopping, seuil choisi sur notre validation.", "",
        "EmoWOZ : Feng et al., LREC 2022 — licence **CC BY-NC 4.0** (usage non commercial, "
        "attribution). Partie « train » officielle ; « insatisfait » + « abusif » → 1, autres → 0 ; "
        "tous les tours frustrés + autant de tours non frustrés tirés au hasard (graine 42).", "",
        "## Scores", "", tab[principales].to_markdown(index=False, floatfmt=".2f"), "",
        "## Fausses alertes (phrases étiquetées 0)", "",
        "fausses alertes / nombre de phrases", "", tab[alertes].to_markdown(index=False), "",
        "## Par langue (test interne)", "", tab[langues].to_markdown(index=False, floatfmt=".2f"), "",
        "## Configurations retenues", "",
        tab[["Entraînement", "config", "époques"]].to_markdown(index=False), "",
        "Erreurs : `emowoz_erreurs.csv` ; grilles : `grid_frustration_{A,B,C}.csv`.",
    ]
    (RES / "emowoz_comparaison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + tab[principales].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(tab[alertes].to_string(index=False))
    print(f"→ results/emowoz_comparaison.md ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
