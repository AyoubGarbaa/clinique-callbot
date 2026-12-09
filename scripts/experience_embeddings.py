"""Étape 6 (expérience) — Quel modèle d'embeddings pour le détecteur de frustration ?

Hypothèse : le détecteur rate la frustration en dialecte (« ya5i ma famma 7ad yjeweb… » → 0,01)
parce que le modèle d'embeddings ne comprend pas l'arabizi tunisien. Le MLP ne peut pas apprendre
ce que les embeddings ne représentent pas : ajouter des données n'y changerait rien.

On compare plusieurs modèles d'embeddings GELÉS, avec EXACTEMENT les mêmes données (v2), le même
découpage, la même grille de 108 configurations, la même graine.
La sélection se fait UNIQUEMENT sur la validation (et la validation croisée 5 plis sur
train + val). Ni le test interne, ni les 416 phrases, ni le holdout ne sont regardés ici :
le modèle retenu sera évalué une seule fois, à la fin.

Sorties : results/embeddings_comparaison.{md,csv}, results/grid_frustration_emb_<nom>.csv
Usage   : python scripts/experience_embeddings.py [--modeles minilm,labse,e5,bge]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.frustration import encoder  # noqa: E402
from clinibot.training import (Config, config_depuis, entrainer, predire_proba,  # noqa: E402
                               recherche_grille, scores)
from train_frustration import GRAINE, RES, charger  # noqa: E402

torch.set_num_threads(6)
MODELES = {
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",   # actuel (v1, v2)
    "labse": "sentence-transformers/LaBSE",
    "e5": "intfloat/multilingual-e5-base",
    "bge": "BAAI/bge-m3",
}


def main() -> int:
    """Compare plusieurs modèles d'embeddings gelés pour le détecteur de frustration (même grille, même découpage)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", default=",".join(MODELES))
    choix = ap.parse_args().modeles.split(",")
    df, _ = charger()
    tr, va = (df.jeu == "train").to_numpy(), (df.jeu == "val").to_numpy()
    y, groupes = df.frustration.to_numpy(), df.groupe.to_numpy()
    lignes = []
    for cle in choix:
        nom = MODELES[cle]
        t0 = time.time()
        print(f"\n[{cle}] {nom} — embeddings…")
        X = encoder(df.texte.tolist(), modele=nom)
        t_un = []                                   # latence d'UNE phrase (comme dans un tour)
        for t in df.texte[va].head(20):
            t1 = time.perf_counter(); encoder([t], cache=False, modele=nom)
            t_un.append(time.perf_counter() - t1)
        print(f"[{cle}] dimension {X.shape[1]} — grille…")
        essais = recherche_grille(X[tr], y[tr], X[va], y[va], graine=GRAINE)
        pd.DataFrame(essais).to_csv(RES / f"grid_frustration_emb_{cle}.csv", index=False)
        best = essais[0]
        cfg = config_depuis(best)
        modele, hist = entrainer(X[tr], y[tr], X[va], y[va], cfg, GRAINE)
        p_va = (predire_proba(modele, X[va]) >= best["seuil"]).astype(int)
        dva = df[va].reset_index(drop=True)
        par_langue = {}
        for lang in ("fr", "mixte", "darija"):
            m = (dva.langue == lang).to_numpy()
            par_langue[lang] = (scores(y[va][m], p_va[m])["f1"], int(m.sum()))

        # Validation croisée 5 plis sur train + val (par groupe), époques fixées
        tv = tr | va
        cfg_cv = Config(**{**cfg.__dict__, "max_epoques": hist["meilleure_epoque"],
                           "patience": hist["meilleure_epoque"] + 1})
        f1_cv = []
        for k, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=GRAINE)
                                   .split(X[tv], y[tv], groupes[tv])):
            m, _ = entrainer(X[tv][a], y[tv][a], X[tv][b], y[tv][b], cfg_cv, GRAINE + k)
            f1_cv.append(scores(y[tv][b], (predire_proba(m, X[tv][b]) >= best["seuil"]).astype(int))["f1"])

        lignes.append({
            "clé": cle, "modèle": nom, "dim": X.shape[1], "config": cfg.nom(), "seuil": best["seuil"],
            "F1 val": best["f1_val"], "F1 CV moyen": round(float(np.mean(f1_cv)), 3),
            "F1 CV écart-type": round(float(np.std(f1_cv)), 3),
            **{f"F1 val {l}": round(f, 3) for l, (f, _) in par_langue.items()},
            **{f"n val {l}": n for l, (_, n) in par_langue.items()},
            "ms / phrase": round(1000 * float(np.median(t_un)), 1),
            "durée (s)": round(time.time() - t0),
        })
        print(f"[{cle}] F1 val {best['f1_val']:.3f} · CV {np.mean(f1_cv):.3f} ± {np.std(f1_cv):.3f} · "
              f"darija {par_langue['darija'][0]:.2f} · {lignes[-1]['ms / phrase']} ms/phrase")

    tab = pd.DataFrame(lignes)
    chemin = RES / "embeddings_comparaison.csv"
    if chemin.exists():                          # complète un tableau existant
        ancien = pd.read_csv(chemin)
        tab = pd.concat([ancien[~ancien["clé"].isin(choix)], tab])
    tab = tab.sort_values(["F1 CV moyen", "F1 val"], ascending=False).reset_index(drop=True)
    tab.to_csv(chemin, index=False)
    md = [
        "# Modèles d'embeddings pour le détecteur de frustration (étape 6)", "",
        "Généré par `scripts/experience_embeddings.py`. Mêmes données (v2, 532 phrases), même découpage, "
        "même grille de 108 configurations, graine 42. **Sélection sur la validation et la validation "
        "croisée seulement** : test interne, 416 phrases et holdout ne sont pas regardés ici.", "",
        tab[["modèle", "dim", "F1 val", "F1 CV moyen", "F1 CV écart-type", "F1 val fr", "F1 val mixte",
             "F1 val darija", "seuil", "ms / phrase"]].to_markdown(index=False, floatfmt=".3f"), "",
        f"Effectifs de validation par langue : fr {int(tab['n val fr'].iloc[0])}, "
        f"mixte {int(tab['n val mixte'].iloc[0])}, darija {int(tab['n val darija'].iloc[0])} "
        "(le F1 darija repose sur très peu de phrases).", "",
        "## Configurations retenues", "", tab[["modèle", "config", "durée (s)"]].to_markdown(index=False), "",
    ]
    (RES / "embeddings_comparaison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md[4:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
