"""Modèle 4 — Entraînement et évaluation du classifieur de prestation (181 classes).

Même méthode que les modèles 1 à 3 (src/clinibot/training.py) :
    1. découpage 70 / 15 / 15 stratifié par prestation, par groupe (une phrase et sa variante fautive
       restent ensemble) — data/phrases/prestations.csv (scripts/build_prestations.py) ;
    2. embeddings gelés paraphrase-multilingual-MiniLM-L12-v2 + MLP ;
    3. grille de 108 configurations notée par le F1 MACRO de validation, early stopping ;
    4. seuil de confiance choisi sur la validation (plus petit seuil où les prédictions acceptées sont
       justes à ≥ 90 %) : sous ce seuil, le Bot ne propose pas la prestation du modèle ;
    5. UN SEUL passage sur le test : interne (15 %) et externe = les phrases « nouveau RDV » à
       identifier des 416 (manuel · gabarit · gabarit+fautes), jamais vues.
La comparaison avec la recherche floue, dans le Bot complet, est faite par scripts/eval_bot.py.

Sorties : results/grid_prestations.csv, results/prestations_courbes.png, results/prestations_resume.md ;
modèle : models/prestation_mlp.pt (non versionné).        Usage : python scripts/train_prestations.py
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.frustration import MODELE_EMB, decouper, encoder  # noqa: E402
from clinibot.prestation import FICHIER_MODELE  # noqa: E402
from clinibot.training import (config_depuis, entrainer, f1_macro, n_parametres,  # noqa: E402
                               predire_proba, recherche_grille)
from eval_bot import ajouter_fautes  # noqa: E402
from train_intentions import choisir_seuil_conf, figure_courbes  # noqa: E402

GRAINE = 42
RES = ROOT / "results"
torch.set_num_threads(6)


def topk(proba: np.ndarray, codes: list[str], vrai: list[str], k: int) -> float:
    """Part des phrases dont une prestation attendue (« A|B » possible) est dans les k plus probables."""
    # argsort(-proba) : indices des prestations de la plus à la moins probable, ligne par ligne ;
    # [:, :k] garde les k premières colonnes (les k plus probables de chaque phrase).
    idx = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([bool(set(v.split("|")) & {codes[i] for i in ligne}) for ligne, v in zip(idx, vrai)]))


def main() -> int:
    """Grille, seuil, test unique (interne + externe), sauvegarde, résumé."""
    t0 = time.time()
    df = pd.read_csv(ROOT / "data" / "phrases" / "prestations.csv")
    df["jeu"] = decouper(df, GRAINE, col_strat="strate")
    codes = sorted(df.prestation_id.unique())
    idx = {c: i for i, c in enumerate(codes)}
    K = len(codes)
    tr, va, te = [(df.jeu == j).to_numpy() for j in ("train", "val", "test")]
    y = df.prestation_id.map(idx).to_numpy()
    print(f"{len(df)} phrases, {K} prestations → train {tr.sum()} · val {va.sum()} · test {te.sum()}")

    # Test externe : même construction que scripts/eval_bot.py (gabarits + leur version fautive).
    pp = pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv", dtype=str).fillna("")
    ext = pp[(pp.branche == "nouveau_rdv") & (pp.action_attendue == "identifier")].copy()
    ext["jeu"] = ext.source
    rng = random.Random(42)
    fautes = ext[ext.source == "gabarit"].copy()
    # Même graine (42) et même fonction que scripts/eval_bot.py : exactement les mêmes phrases fautives.
    fautes["texte"] = [ajouter_fautes(t, rng) for t in fautes.texte]
    fautes["jeu"] = "gabarit+fautes"
    ext = pd.concat([ext, fautes], ignore_index=True)

    X, Xext = encoder(df.texte.tolist()), encoder(ext.texte.tolist())
    print("Recherche en grille (F1 macro de validation)…")
    essais = recherche_grille(X[tr], y[tr], X[va], y[va], graine=GRAINE, n_classes=K)
    grille = pd.DataFrame(essais).drop(columns="seuil").rename(columns={"f1_val": "f1_macro_val"})
    grille.insert(0, "rang", range(1, len(grille) + 1))
    grille.to_csv(RES / "grid_prestations.csv", index=False)
    cfg = config_depuis(essais[0])
    modele, hist = entrainer(X[tr], y[tr], X[va], y[va], cfg, GRAINE, K)
    figure_courbes(hist, cfg.nom(), RES / "prestations_courbes.png", titre="Classifieur de prestation")
    p_va = predire_proba(modele, X[va])
    seuil, prec_val, couv_val = choisir_seuil_conf(p_va, y[va])
    f1_val = f1_macro(y[va], p_va.argmax(1), K)
    print(f"Meilleure : {cfg.nom()} → F1 macro val {f1_val:.3f} ; seuil {seuil} "
          f"(val : {prec_val:.0%} justes sur {couv_val:.0%} acceptées)")

    lignes = []
    p_te = predire_proba(modele, X[te])
    vrai_te = df.prestation_id[te].tolist()
    lignes.append({"jeu": "test interne", "n": int(te.sum()), "top-1": topk(p_te, codes, vrai_te, 1),
                   "top-3": topk(p_te, codes, vrai_te, 3)})
    p_ext = predire_proba(modele, Xext)
    for j in ("manuel", "gabarit", "gabarit+fautes"):
        m = (ext.jeu == j).to_numpy()
        lignes.append({"jeu": f"416 — {j}", "n": int(m.sum()), "top-1": topk(p_ext[m], codes, ext.prestation_id[m].tolist(), 1),
                       "top-3": topk(p_ext[m], codes, ext.prestation_id[m].tolist(), 3)})
    tab = pd.DataFrame(lignes)

    FICHIER_MODELE.parent.mkdir(exist_ok=True)
    torch.save({"etat": modele.state_dict(), "dim": X.shape[1], "couches": list(cfg.couches),
                "dropout": cfg.dropout, "seuil": seuil, "codes": codes, "embeddings": MODELE_EMB}, FICHIER_MODELE)
    md = ["# Classifieur de prestation — résultats (modèle 4, 181 classes)", "",
          f"Généré par `scripts/train_prestations.py` (graine {GRAINE}, {time.time() - t0:.0f} s).", "",
          f"- `data/phrases/prestations.csv` : {len(df)} phrases, {K} prestations ; train {tr.sum()} · val {va.sum()} · "
          f"test {te.sum()}. Aucun mot-clé de symptôme (principe directeur).",
          f"- Embeddings gelés `{MODELE_EMB}`.", "",
          f"Meilleure configuration : **{cfg.nom()}** — {n_parametres(modele):,} paramètres ; ".replace(",", " ")
          + f"F1 macro val {f1_val:.3f} ; meilleure époque {hist['meilleure_epoque']} / {hist['epoques']}.", "",
          f"**Seuil de confiance : {seuil}** (validation : {prec_val:.0%} justes sur {couv_val:.0%} acceptées).", "",
          "## Test (un seul passage) — MLP seul, sans les règles du Bot", "",
          tab.to_markdown(index=False, floatfmt=".3f"), "",
          "Comparaison avec la recherche floue dans le Bot complet : `results/bot_resume.md` (scripts/eval_bot.py).", "",
          "## Grille (10 premières)", "",
          grille.head(10)[["rang", "lr", "batch", "couches", "dropout", "weight_decay", "f1_macro_val",
                           "perte_val", "meilleure_epoque"]].to_markdown(index=False)]
    (RES / "prestations_resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
