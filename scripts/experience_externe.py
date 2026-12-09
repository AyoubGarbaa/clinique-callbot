"""Étape 6 (expérience) — Des données RÉELLES externes aident-elles le détecteur de frustration ?

Deux jeux réels, en ANGLAIS, utilisés UNIQUEMENT pour l'entraînement :
    EmoWOZ     (scripts/build_emowoz.py)     dialogues de réservation homme-machine ; CC BY-NC 4.0 ;
               « insatisfait » + « abusif » → 1 : frustration ENVERS LE SYSTÈME, comme notre tâche.
    GoEmotions (scripts/build_goemotions.py) commentaires Reddit ; Apache 2.0 ;
               « anger » + « annoyance » → 1 : colère GÉNÉRALE, pas dirigée vers un système.
Validation et test restent nos phrases de clinique, avec le MÊME découpage que
scripts/train_frustration.py :

    A  nos données seules              B  EmoWOZ seul          C  nos données + EmoWOZ
                                       D  GoEmotions seul      E  nos données + GoEmotions

Même procédure pour tous : grille de 108 configurations, graine 42, early stopping sur NOTRE
validation, seuil choisi sur NOTRE validation. Seules les données d'entraînement changent.

Sorties : results/externes_comparaison.{md,csv}, results/externes_erreurs.csv,
          results/grid_frustration_{A..E}.csv
Usage   : python scripts/experience_externe.py               (les 5)
          python scripts/experience_externe.py --jeux D,E    (complète un tableau existant)
"""
from __future__ import annotations

import argparse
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
EXTERNES = {"EmoWOZ": ROOT / "data" / "externe" / "emowoz_frustration.csv",
            "GoEmotions": ROOT / "data" / "externe" / "goemotions_frustration.csv"}
TABLEAU, ERREURS = RES / "externes_comparaison.csv", RES / "externes_erreurs.csv"
ALERTES = {"inquiétude test": ("test", "inquietude_sante"), "colère maladie test": ("test", "colere_maladie"),
           "frustration autre test": ("test", "frustration_autre"), "inquiétude ext.": ("ext", "inquietude_sante"),
           "urgences ext.": ("ext", "urgence"), "autres ext.": ("ext", "autre")}


def main() -> int:
    """Compare les jeux d'entraînement A–E (nos données, EmoWOZ, GoEmotions, mélanges) sur la même validation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--jeux", default="A,B,C,D,E")
    choix = ap.parse_args().jeux.split(",")
    t0 = time.time()
    df, ext = charger()
    tr, va, te = (df.jeu == "train").to_numpy(), (df.jeu == "val").to_numpy(), (df.jeu == "test").to_numpy()
    X, Xext = encoder(df.texte.tolist()), encoder(ext.texte.tolist())
    y, yext = df.frustration.to_numpy(), ext.frustration.to_numpy()
    externes = {}
    for nom, chemin in EXTERNES.items():
        if chemin.exists():
            d = pd.read_csv(chemin)
            print(f"Embeddings {nom} ({len(d)})…")
            externes[nom] = (encoder(d.texte.tolist()), d.frustration.to_numpy())

    def avec(nom):
        """Embeddings et étiquettes du jeu externe `nom` ; arrête le script s'il n'a pas été construit."""
        if nom not in externes:
            raise SystemExit(f"{nom} absent : lancer scripts/build_{nom.lower()}.py")
        return externes[nom]

    def jeu(cle):
        """(description, X, y) du jeu d'entraînement `cle` (A = nos données ; B–E = externe seul ou mélangé)."""
        if cle == "A":
            return "nos données seules", X[tr], y[tr]
        nom = "EmoWOZ" if cle in "BC" else "GoEmotions"
        Xe, ye = avec(nom)
        if cle in "BD":
            return f"{nom} seul", Xe, ye
        return f"nos données + {nom}", np.vstack([X[tr], Xe]), np.concatenate([y[tr], ye])

    print(f"Nos données : train {tr.sum()} · val {va.sum()} · test {te.sum()} ; externe {len(ext)}")
    dte = df[te].reset_index(drop=True)
    lignes, erreurs = [], []
    for cle in choix:
        nom, Xtr, ytr = jeu(cle)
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
        ligne = {"clé": cle, "Entraînement": f"{cle} — {nom}", "n train": len(ytr), "config": cfg.nom(),
                 "époques": f"{hist['meilleure_epoque']}/{hist['epoques']}", "seuil": seuil,
                 "F1 val": f1_val, "P test": si["precision"], "R test": si["rappel"], "F1 test": si["f1"],
                 "F1 test (seuil 0,5)": s05["f1"],
                 "P ext.": se["precision"], "R ext.": se["rappel"], "F1 ext.": se["f1"]}
        for col, (ou, cat) in ALERTES.items():
            fa, n = taux_fausses_alertes(dte, pi, cat) if ou == "test" else taux_fausses_alertes(ext, pe, cat)
            ligne[col] = f"{fa}/{n}"
        for lang in ("fr", "mixte", "darija"):
            m = (dte.langue == lang).to_numpy()
            ligne[f"F1 test {lang}"] = scores(y[te][m], pi[m])["f1"]
        lignes.append(ligne)
        for j, d, p, pr in (("test", dte, pi, p_te), ("externe", ext, pe, p_ext)):
            m = d.frustration.to_numpy() != p
            erreurs.append(d[m].assign(entrainement=cle, jeu=j, proba=pr[m].round(3), pred=p[m])
                           [["entrainement", "jeu", "texte", "frustration", "categorie", "langue", "proba", "pred"]])
        print(f"[{cle}] {cfg.nom()} — F1 val {f1_val:.3f}, F1 test {si['f1']:.3f}, "
              f"F1 externe {se['f1']:.3f} ({time.time() - t1:.0f} s)")

    # Fusion avec les résultats déjà calculés pour les autres jeux
    tab, err = pd.DataFrame(lignes), pd.concat(erreurs)
    if TABLEAU.exists():
        ancien = pd.read_csv(TABLEAU)
        tab = pd.concat([ancien[~ancien["clé"].isin(choix)], tab])
    if ERREURS.exists():
        ancien = pd.read_csv(ERREURS)
        err = pd.concat([ancien[~ancien.entrainement.isin(choix)], err])
    tab = tab.sort_values("clé").reset_index(drop=True)
    tab.to_csv(TABLEAU, index=False)
    err.to_csv(ERREURS, index=False)

    principales = ["Entraînement", "n train", "seuil", "F1 val", "P test", "R test", "F1 test",
                   "F1 test (seuil 0,5)", "F1 ext.", "P ext.", "R ext."]
    md = [
        "# Données réelles externes — A / B / C / D / E (étape 6)", "",
        f"Généré par `scripts/experience_externe.py` (graine {GRAINE}). Même validation et même test "
        "(nos phrases de clinique) pour tous ; même grille de 108 configurations, même early stopping, "
        "seuil choisi sur notre validation. Les jeux externes servent UNIQUEMENT à l'entraînement.", "",
        "- **EmoWOZ** (Feng et al., LREC 2022) — CC BY-NC 4.0 — dialogues de réservation en anglais ; "
        "« insatisfait » + « abusif » → 1 (frustration envers le système).",
        "- **GoEmotions** (Demszky et al., ACL 2020) — Apache 2.0 — commentaires Reddit en anglais ; "
        "« anger » + « annoyance » → 1 (colère générale).", "",
        "## Scores", "", tab[principales].to_markdown(index=False, floatfmt=".2f"), "",
        "## Fausses alertes (phrases étiquetées 0)", "", "fausses alertes / nombre de phrases", "",
        tab[["Entraînement", *ALERTES]].to_markdown(index=False), "",
        "## Par langue (test interne)", "",
        tab[["Entraînement", "F1 test fr", "F1 test mixte", "F1 test darija"]].to_markdown(index=False, floatfmt=".2f"), "",
        "## Configurations retenues", "", tab[["Entraînement", "config", "époques"]].to_markdown(index=False), "",
        "Erreurs : `externes_erreurs.csv` ; grilles : `grid_frustration_{A..E}.csv`.",
    ]
    (RES / "externes_comparaison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + tab[principales].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(tab[["Entraînement", *ALERTES]].to_string(index=False))
    print(f"→ results/externes_comparaison.md ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
