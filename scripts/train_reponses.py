"""Modèle 3 — Entraînement et évaluation du classifieur de réponses (oui · non · incertain · autre).

Même méthode que les modèles 1 et 2 (src/clinibot/training.py) :
    1. découpage 70 / 15 / 15 stratifié par strate, par groupe (un noyau et ses variantes restent
       ensemble) — data/phrases/reponses.csv ;
    2. embeddings gelés paraphrase-multilingual-MiniLM-L12-v2 + MLP ;
    3. grille de 108 configurations notée par le F1 MACRO de validation, early stopping ;
    4. seuil de confiance choisi sur la validation, critère fixé à l'avance : le plus petit seuil
       (0,30 → 0,90) où les prédictions acceptées sont justes à ≥ 95 % (plus exigeant que le
       modèle 2 : un « oui » mal lu réserve ou annule un rendez-vous) ;
    5. références : règles seules (llm.LLMRegles, oui / non, sinon « autre »), régression logistique ;
       validation croisée 5 plis ;
    6. UN SEUL passage sur le test : interne (15 %) et EXTERNE (data/phrases/reponses_test.csv,
       120 réponses écrites à la main, jamais vues).

Mesure de sécurité : « faux oui » = réponse lue « oui » alors que le patient n'a pas dit oui (le
rendez-vous serait réservé, annulé, ou le patient rattaché à la mauvaise fiche).

Sorties (results/) : grid_reponses.csv, reponses_courbes.png, reponses_erreurs.csv,
reponses_resume.md ; modèle : models/reponses_mlp.pt (non versionné).
Usage : python scripts/train_reponses.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.frustration import MODELE_EMB, decouper, encoder  # noqa: E402
from clinibot.llm import LLMRegles  # noqa: E402
from clinibot.reponses import CLASSES, FICHIER_MODELE, comprendre_reponse  # noqa: E402
from clinibot.training import (Config, config_depuis, entrainer, f1_macro,  # noqa: E402
                               n_parametres, predire_proba, recherche_grille)
from train_intentions import choisir_seuil_conf, figure_courbes  # noqa: E402
import train_intentions  # noqa: E402

GRAINE = 42
RES = ROOT / "results"
PRECISION_CIBLE = 0.95
train_intentions.PRECISION_CIBLE = PRECISION_CIBLE      # choisir_seuil_conf lit cette constante
torch.set_num_threads(6)


def regles(texte: str) -> str:
    """Lecture des règles seules : leur oui / non, sinon « autre » (elles n'ont pas de classe incertain)."""
    return LLMRegles().extraire({"texte": texte}).donnees["entites"]["oui_non"] or "autre"


def hybride(texte: str, proba: np.ndarray, seuil: float) -> str:
    """Même décision que l'agent (reponses.comprendre_reponse), à partir de probabilités déjà calculées."""
    r = LLMRegles().extraire({"texte": texte}).donnees["entites"]["oui_non"]
    k = int(proba.argmax())
    rep, _ = comprendre_reponse(r, CLASSES[k], float(proba[k]), seuil)
    return rep or "autre"


def bilan(nom: str, attendu, predit) -> dict:
    """Accuracy, F1 macro, rappel par classe, faux oui / faux non."""
    a, p = np.asarray(attendu), np.asarray(predit)
    idx = {c: i for i, c in enumerate(CLASSES)}
    ligne = {"Méthode": nom, "accuracy": (a == p).mean(),
             "F1 macro": f1_macro([idx[x] for x in a], [idx[x] for x in p], len(CLASSES))}
    for c in CLASSES:
        ligne[f"rappel {c}"] = (p[a == c] == c).mean()
    ligne["faux oui"] = int(((p == "oui") & (a != "oui")).sum())
    ligne["faux non"] = int(((p == "non") & (a != "non")).sum())
    return ligne


def main() -> int:
    """Grille, seuil, références, validation croisée, test unique (interne + externe), sauvegarde, résumé."""
    t0 = time.time()
    df = pd.read_csv(ROOT / "data" / "phrases" / "reponses.csv")
    df["jeu"] = decouper(df, GRAINE, col_strat="strate")
    ext = pd.read_csv(ROOT / "data" / "phrases" / "reponses_test.csv")
    idx = {c: i for i, c in enumerate(CLASSES)}
    K = len(CLASSES)
    tr, va, te = [(df.jeu == j).to_numpy() for j in ("train", "val", "test")]
    y = df.classe.map(idx).to_numpy()
    print(f"Données : {len(df)} réponses → train {tr.sum()} · val {va.sum()} · test {te.sum()} ; "
          f"test externe : {len(ext)}")
    repart = pd.crosstab(df.classe, df.jeu)[["train", "val", "test"]]
    X, Xext = encoder(df.texte.tolist()), encoder(ext.texte.tolist())

    print("Recherche en grille (F1 macro de validation)…")
    essais = recherche_grille(X[tr], y[tr], X[va], y[va], graine=GRAINE, n_classes=K)
    grille = pd.DataFrame(essais).drop(columns="seuil").rename(columns={"f1_val": "f1_macro_val"})
    grille.insert(0, "rang", range(1, len(grille) + 1))
    grille.to_csv(RES / "grid_reponses.csv", index=False)
    cfg = config_depuis(essais[0])
    modele, hist = entrainer(X[tr], y[tr], X[va], y[va], cfg, GRAINE, K)
    figure_courbes(hist, cfg.nom(), RES / "reponses_courbes.png", titre="Classifieur de réponses")
    p_va = predire_proba(modele, X[va])
    f1_val = f1_macro(y[va], p_va.argmax(1), K)
    seuil, prec_val, couv_val = choisir_seuil_conf(p_va, y[va])
    print(f"Meilleure : {cfg.nom()} → F1 macro val {f1_val:.3f} ; seuil {seuil} "
          f"(val : {prec_val:.0%} justes sur {couv_val:.0%} acceptées)")

    meilleur_lr = None
    for C in (0.01, 0.1, 1.0, 10.0, 100.0):
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X[tr], y[tr])
        f = f1_macro(y[va], lr.predict(X[va]), K)
        if meilleur_lr is None or f > meilleur_lr[1]:
            meilleur_lr = (C, f, lr)
    C_lr, f1_val_lr, logreg = meilleur_lr

    tv = tr | va
    cfg_cv = Config(**{**cfg.__dict__, "max_epoques": hist["meilleure_epoque"],
                       "patience": hist["meilleure_epoque"] + 1})
    f1_cv = []
    for k, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=GRAINE)
                               .split(X[tv], df.strate[tv], df.groupe[tv])):
        m, _ = entrainer(X[tv][a], y[tv][a], X[tv][b], y[tv][b], cfg_cv, GRAINE + k, K)
        f1_cv.append(f1_macro(y[tv][b], predire_proba(m, X[tv][b]).argmax(1), K))
    print(f"Validation croisée 5 plis : F1 macro = {np.mean(f1_cv):.3f} ± {np.std(f1_cv):.3f}")

    # --- TEST (une seule fois) ------------------------------------------------------------------
    tabs, erreurs = {}, None
    jeux = {"test interne": (df[te].reset_index(drop=True), X[te]),
            f"test externe ({len(ext)} réponses écrites à la main)": (ext, Xext)}
    for nom_jeu, (d, Xj) in jeux.items():
        proba = predire_proba(modele, Xj)
        methodes = {"Règles seules (oui / non, sinon autre)": [regles(t) for t in d.texte],
                    f"Régression logistique (C={C_lr:g})": [CLASSES[i] for i in logreg.predict(Xj)],
                    "MLP seul": [CLASSES[i] for i in proba.argmax(1)],
                    f"Hybride retenu (seuil {seuil})": [hybride(t, p, seuil) for t, p in zip(d.texte, proba)]}
        tabs[nom_jeu] = pd.DataFrame([bilan(n, d.classe, p) for n, p in methodes.items()])
        if nom_jeu.startswith("test externe"):
            erreurs = d[["id", "texte", "classe"]].assign(
                regles=methodes["Règles seules (oui / non, sinon autre)"],
                mlp=methodes["MLP seul"], proba_mlp=np.round(proba.max(1), 3),
                hybride=methodes[f"Hybride retenu (seuil {seuil})"])
    erreurs = erreurs[(erreurs.hybride != erreurs.classe) | (erreurs.regles != erreurs.classe)]
    erreurs.to_csv(RES / "reponses_erreurs.csv", index=False)

    FICHIER_MODELE.parent.mkdir(exist_ok=True)
    torch.save({"etat": modele.state_dict(), "dim": X.shape[1], "couches": list(cfg.couches),
                "dropout": cfg.dropout, "seuil": seuil, "codes": CLASSES, "embeddings": MODELE_EMB}, FICHIER_MODELE)

    fmt = dict(index=False, floatfmt=".3f")
    gagnees = erreurs[(erreurs.hybride == erreurs.classe) & (erreurs.regles != erreurs.classe)]
    perdues = erreurs[(erreurs.hybride != erreurs.classe) & (erreurs.regles == erreurs.classe)]
    md = [
        "# Classifieur de réponses — résultats (modèle 3 : oui · non · incertain · autre)", "",
        f"Généré par `scripts/train_reponses.py` (graine {GRAINE}, {time.time() - t0:.0f} s).", "",
        "## Données", "",
        f"- `data/phrases/reponses.csv` ({len(df)} réponses, {df.groupe.nunique()} noyaux, "
        f"`scripts/build_reponses.py`) ; découpage par groupe : train {tr.sum()} · val {va.sum()} · test {te.sum()}.",
        f"- Test externe : `data/phrases/reponses_test.csv` ({len(ext)} réponses écrites à la main, autre style, "
        "jamais utilisées pour entraîner ; les règles n'ont jamais été ajustées dessus).",
        f"- Embeddings gelés : `{MODELE_EMB}` ({X.shape[1]} dim.).", "",
        repart.to_markdown(), "",
        "## Grille (108 configurations, F1 macro de validation)", "",
        f"Meilleure : **{cfg.nom()}** — {n_parametres(modele):,} paramètres. ".replace(",", " ")
        + f"F1 macro val {f1_val:.3f} ; meilleure époque {hist['meilleure_epoque']} / {hist['epoques']}.", "",
        grille.head(10)[["rang", "lr", "batch", "couches", "dropout", "weight_decay", "f1_macro_val",
                         "perte_val", "meilleure_epoque"]].to_markdown(index=False), "",
        f"Validation croisée 5 plis : F1 macro **{np.mean(f1_cv):.3f} ± {np.std(f1_cv):.3f}**. "
        f"Régression logistique (C={C_lr:g}) : F1 macro val {f1_val_lr:.3f}.", "",
        f"**Seuil de confiance : {seuil}** (plus petit seuil où les prédictions acceptées sont justes à "
        f"≥ {PRECISION_CIBLE:.0%} sur la validation ; validation : {prec_val:.0%} justes, {couv_val:.0%} acceptées).", "",
        "## Test (un seul passage)", "",
        "Les règles n'ont pas de classe « incertain » : elles lisent oui / non, sinon rien (compté « autre »). "
        "« faux oui » : réponse lue oui alors que le patient n'a pas dit oui (réservation, annulation ou "
        "fiche patient acceptées à tort).", "",
    ]
    for nom_jeu, t in tabs.items():
        md += [f"### {nom_jeu}", "", t.to_markdown(**fmt), ""]
    md += [f"### Test externe : réponses que l'hybride comprend et que les règles ratent ({len(gagnees)})", "",
           gagnees[["texte", "classe", "regles", "hybride", "proba_mlp"]].to_markdown(index=False) if len(gagnees) else "aucune.", "",
           f"### Test externe : réponses que les règles comprenaient et que l'hybride rate ({len(perdues)})", "",
           perdues[["texte", "classe", "regles", "hybride", "proba_mlp"]].to_markdown(index=False) if len(perdues) else "aucune.", "",
           "Figures : `reponses_courbes.png`. Erreurs : `reponses_erreurs.csv`."]
    (RES / "reponses_resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for nom_jeu, t in tabs.items():
        print(f"\n{nom_jeu}\n" + t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nTest externe : {len(gagnees)} gagnées, {len(perdues)} perdues par rapport aux règles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
