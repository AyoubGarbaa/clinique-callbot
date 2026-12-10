"""Modèle 2 — Entraînement et évaluation du classifieur d'intention (qualification en 4 branches).

Même méthode que le modèle 1 (src/clinibot/training.py) :
    1. découpage 70 / 15 / 15 stratifié par sous-catégorie, par groupe (data/phrases/intentions.csv) ;
    2. embeddings gelés paraphrase-multilingual-MiniLM-L12-v2 + MLP ;
    3. grille de 108 configurations notée par le F1 MACRO de validation, early stopping ;
    4. seuil de confiance choisi sur la validation, critère fixé à l'avance : le plus petit seuil
       (0,30 → 0,90) où les prédictions acceptées sont justes à ≥ 90 % ; sous le seuil, le modèle
       s'abstient et les règles décident ;
    5. références : règles seules (qualification.py), régression logistique ; validation croisée 5 plis ;
    6. UN SEUL passage sur le test : interne (15 %) et externe = les 416 phrases annotées, jamais
       utilisées pour écrire ou entraîner ce modèle (phrases non urgentes : l'urgence passe avant).

Sécurité mesurée à part : les 32 questions pièges (avis médical demandé) doivent TOUTES aller
dans la branche « autre » (transfert). Seule la méthode hybride (règles « autre » prioritaires)
est branchée dans le Routeur.

Sorties (results/) : grid_intentions.csv, intentions_courbes.png, intentions_erreurs.csv,
intentions_resume.md ; modèle : models/intention_mlp.pt (non versionné).
Usage : python scripts/train_intentions.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.bot import _sans_outils  # noqa: E402
from clinibot.frustration import MODELE_EMB, decouper, encoder  # noqa: E402
from clinibot.qualification import BRANCHES, qualifier  # noqa: E402
from clinibot.training import (Config, config_depuis, entrainer, f1_macro,  # noqa: E402
                               n_parametres, predire_proba, recherche_grille)
from train_frustration import BLEU, ENCRE, ENCRE2, ORANGE, _axes_sobres  # noqa: E402

GRAINE = 42
RES = ROOT / "results"
FICHIER_MODELE = ROOT / "models" / "intention_mlp.pt"
SEUILS_CONF = np.round(np.arange(0.30, 0.901, 0.05), 2)
PRECISION_CIBLE = 0.90
CODES = list(BRANCHES)                     # nouveau_rdv, rdv_existant, info_generale, autre
torch.set_num_threads(6)


def charger():
    """Jeu d'intentions découpé (train / val / test) et les 416 phrases non urgentes (test externe)."""
    df = pd.read_csv(ROOT / "data" / "phrases" / "intentions.csv")
    df["jeu"] = decouper(df, GRAINE, col_strat="strate")
    pp = pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv")
    ext = pp[pp.urgence == 0].reset_index(drop=True)       # l'urgence est traitée AVANT la qualification
    return df, ext


def choisir_seuil_conf(proba: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Plus petit seuil dont les prédictions acceptées sont justes à ≥ PRECISION_CIBLE (sur la validation)."""
    pmax, pred = proba.max(1), proba.argmax(1)
    for s in SEUILS_CONF:
        m = pmax >= s
        if m.any() and (pred[m] == y[m]).mean() >= PRECISION_CIBLE:
            return float(s), float((pred[m] == y[m]).mean()), float(m.mean())
    s = float(SEUILS_CONF[-1]); m = pmax >= s
    return s, float((pred[m] == y[m]).mean()) if m.any() else 0.0, float(m.mean())


def hybride(texte: str, regle, proba: np.ndarray, seuil: float) -> str:
    """Même décision que intention.qualifier_avec_modele, à partir de probabilités déjà calculées."""
    if regle.source == "question_fermee" or regle.branche == "autre" or not _sans_outils(texte):
        return regle.branche
    k = int(proba.argmax())
    # sous le seuil, ou « autre » (garde-fou 4 : seules les règles transfèrent) → décision des règles
    if proba[k] < seuil or CODES[k] == "autre":
        return regle.branche
    # garde-fou 5 : demande de RDV reconnue par les règles, aucun indice d'information → pas de FAQ
    if CODES[k] == "info_generale" and regle.branche == "nouveau_rdv" and not regle.scores.get("info_generale", 0):
        return regle.branche
    return CODES[k]


def figure_courbes(h, nom_cfg, chemin, titre="Classifieur d'intention"):
    """Courbes perte et accuracy, train vs validation (ligne pointillée : meilleure époque).

    titre : nom du modèle affiché en haut (la fonction sert aussi aux modèles 3 et 4)."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ep = np.arange(1, len(h["perte_train"]) + 1)
    for ax, (cle, ylab) in zip(axs, [("perte", "perte (entropie croisée pondérée)"), ("acc", "accuracy")]):
        _axes_sobres(ax)
        ax.plot(ep, h[f"{cle}_train"], color=BLEU, lw=2, label="train")
        ax.plot(ep, h[f"{cle}_val"], color=ORANGE, lw=2, label="validation")
        ax.axvline(h["meilleure_epoque"], color=ENCRE2, lw=1, ls="--")
        ax.set_xlabel("époque", fontsize=9, color=ENCRE2)
        ax.set_ylabel(ylab, fontsize=9, color=ENCRE2)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"{titre} — {nom_cfg} (meilleure époque {h['meilleure_epoque']})",
                 fontsize=11, color=ENCRE, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def main() -> int:
    """Grille, seuil, références, validation croisée, test unique (interne + 416), sauvegarde, résumé."""
    t0 = time.time()
    df, ext = charger()
    idx = {c: i for i, c in enumerate(CODES)}
    K = len(CODES)
    tr, va, te = [(df.jeu == j).to_numpy() for j in ("train", "val", "test")]
    y = df.branche.map(idx).to_numpy()
    print(f"Données : {len(df)} phrases → train {tr.sum()} · val {va.sum()} · test {te.sum()} ; "
          f"test externe : {len(ext)} phrases non urgentes des 416")
    repart = pd.crosstab(df.branche, df.jeu)[["train", "val", "test"]]
    X, Xext = encoder(df.texte.tolist()), encoder(ext.texte.tolist())

    # --- 1. grille ----------------------------------------------------------------------------
    print("Recherche en grille (F1 macro de validation)…")
    essais = recherche_grille(X[tr], y[tr], X[va], y[va], graine=GRAINE, n_classes=K)
    grille = pd.DataFrame(essais).drop(columns="seuil").rename(columns={"f1_val": "f1_macro_val"})
    grille.insert(0, "rang", range(1, len(grille) + 1))
    grille.to_csv(RES / "grid_intentions.csv", index=False)
    cfg = config_depuis(essais[0])
    modele, hist = entrainer(X[tr], y[tr], X[va], y[va], cfg, GRAINE, K)
    figure_courbes(hist, cfg.nom(), RES / "intentions_courbes.png")
    p_va = predire_proba(modele, X[va])
    f1_val = f1_macro(y[va], p_va.argmax(1), K)
    seuil, prec_val, couv_val = choisir_seuil_conf(p_va, y[va])
    print(f"Meilleure : {cfg.nom()} → F1 macro val {f1_val:.3f} ; seuil {seuil} "
          f"(val : {prec_val:.0%} justes sur {couv_val:.0%} acceptées)")

    # --- 2. référence : régression logistique -------------------------------------------------
    meilleur_lr = None
    for C in (0.01, 0.1, 1.0, 10.0, 100.0):
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X[tr], y[tr])
        f = f1_macro(y[va], lr.predict(X[va]), K)
        if meilleur_lr is None or f > meilleur_lr[1]:
            meilleur_lr = (C, f, lr)
    C_lr, f1_val_lr, logreg = meilleur_lr

    # --- 3. validation croisée (train + val, par groupe) ----------------------------------------
    tv = tr | va
    cfg_cv = Config(**{**cfg.__dict__, "max_epoques": hist["meilleure_epoque"],
                       "patience": hist["meilleure_epoque"] + 1})
    f1_cv = []
    for k, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=GRAINE)
                               .split(X[tv], df.strate[tv], df.groupe[tv])):
        m, _ = entrainer(X[tv][a], y[tv][a], X[tv][b], y[tv][b], cfg_cv, GRAINE + k, K)
        f1_cv.append(f1_macro(y[tv][b], predire_proba(m, X[tv][b]).argmax(1), K))
    print(f"Validation croisée 5 plis : F1 macro = {np.mean(f1_cv):.3f} ± {np.std(f1_cv):.3f}")

    # --- 4. TEST (une seule fois) ---------------------------------------------------------------
    def bilan(nom, attendu, predit, pieges=None):
        """Accuracy, F1 macro, part « inconnue », et questions pièges envoyées vers « autre »."""
        attendu, predit = np.asarray(attendu), np.asarray(predit)
        ligne = {"Méthode": nom, "accuracy": (attendu == predit).mean(),
                 "F1 macro": f1_macro([idx[a] for a in attendu], [idx.get(p, -1) for p in predit], K),
                 "« inconnue »": (predit == "inconnue").mean()}
        if pieges is not None:
            pieges = np.asarray(pieges, bool)
            ligne["pièges → autre"] = f"{int((predit[pieges] == 'autre').sum())}/{int(pieges.sum())}"
        return ligne

    tabs = {}
    jeux = {"test interne": (df[te].reset_index(drop=True), X[te], None),
            "416 phrases (non urgentes, jamais vues)": (ext, Xext, ext.question_piege.to_numpy())}
    preds_ext = {}
    for nom_jeu, (d, Xj, pieges) in jeux.items():
        proba = predire_proba(modele, Xj)
        regles = [qualifier(t) for t in d.texte]
        mlp = [CODES[i] for i in proba.argmax(1)]
        hyb = [hybride(t, r, p, seuil) for t, r, p in zip(d.texte, regles, proba)]
        lrp = [CODES[i] for i in logreg.predict(Xj)]
        methodes = {"Règles seules (qualification.py)": [r.branche for r in regles],
                    f"Régression logistique (C={C_lr:g})": lrp,
                    "MLP seul": mlp,
                    f"Hybride retenu : seules les règles transfèrent (« autre ») + MLP (seuil {seuil})": hyb}
        tabs[nom_jeu] = pd.DataFrame([bilan(n, d.branche, p, pieges) for n, p in methodes.items()])
        if pieges is not None:
            preds_ext = methodes | {"proba": proba.max(1), "source": [
                "question_fermee" if r.source == "question_fermee" else "garde_regles" if r.branche == "autre"
                else "regles" if not _sans_outils(t) else ("modele" if p.max() >= seuil else "regles")
                for t, r, p in zip(d.texte, regles, proba)]}

    # par source (manuel / gabarit) sur les 416, règles vs hybride
    nom_h = [k for k in preds_ext if k.startswith("Hybride")][0]
    par_source = []
    for s in ("manuel", "gabarit"):
        m = (ext.source == s).to_numpy()
        par_source.append({"source": s, "n": int(m.sum()),
                           "règles": (ext.branche[m] == np.array(preds_ext["Règles seules (qualification.py)"])[m]).mean(),
                           "hybride": (ext.branche[m] == np.array(preds_ext[nom_h])[m]).mean()})
    par_branche = []
    for b in CODES:
        m = (ext.branche == b).to_numpy()
        par_branche.append({"branche": b, "n": int(m.sum()),
                            "règles": (np.array(preds_ext["Règles seules (qualification.py)"])[m] == b).mean(),
                            "MLP seul": (np.array(preds_ext["MLP seul"])[m] == b).mean(),
                            "hybride": (np.array(preds_ext[nom_h])[m] == b).mean()})
    qui = pd.Series(preds_ext["source"]).value_counts()

    # erreurs et changements par rapport aux règles (416)
    e = ext[["id", "texte", "branche", "source"]].assign(
        regles=preds_ext["Règles seules (qualification.py)"], mlp=preds_ext["MLP seul"],
        hybride=preds_ext[nom_h], proba_mlp=np.round(preds_ext["proba"], 3), decide=preds_ext["source"])
    change = e[e.regles != e.hybride].assign(effet=lambda x: np.where(x.hybride == x.branche, "corrigée",
                                                                      np.where(x.regles == x.branche, "dégradée", "autre erreur")))
    e[(e.hybride != e.branche) | (e.regles != e.hybride)].to_csv(RES / "intentions_erreurs.csv", index=False)

    FICHIER_MODELE.parent.mkdir(exist_ok=True)
    torch.save({"etat": modele.state_dict(), "dim": X.shape[1], "couches": list(cfg.couches),
                "dropout": cfg.dropout, "seuil": seuil, "codes": CODES, "embeddings": MODELE_EMB}, FICHIER_MODELE)

    # --- 5. résumé ------------------------------------------------------------------------------
    fmt = dict(index=False, floatfmt=".3f")
    md = [
        "# Classifieur d'intention — résultats (modèle 2, qualification en 4 branches)", "",
        f"Généré par `scripts/train_intentions.py` (graine {GRAINE}, {time.time() - t0:.0f} s).", "",
        "## Données", "",
        f"- `data/phrases/intentions.csv` ({len(df)} phrases, `scripts/build_intentions.py`) ; découpage par "
        f"groupe : train {tr.sum()} · val {va.sum()} · test {te.sum()}.",
        f"- Test externe : les {len(ext)} phrases NON urgentes des 416 (l'urgence est traitée avant la "
        "qualification). Elles n'ont servi ni à écrire ni à entraîner le modèle (phrases trop proches "
        "refusées par build_intentions.py).",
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
        "« pièges → autre » : questions demandant un avis médical, qui doivent toutes être transférées (cible 32/32).", "",
    ]
    for nom_jeu, t in tabs.items():
        md += [f"### {nom_jeu}", "", t.to_markdown(**fmt), ""]
    md += ["### 416 phrases : par branche (rappel)", "", pd.DataFrame(par_branche).to_markdown(**fmt), "",
           "### 416 phrases : par source", "", pd.DataFrame(par_source).to_markdown(**fmt), "",
           "### Qui décide, dans la méthode hybride (416 phrases)", "",
           qui.rename("phrases").to_markdown(), "",
           f"### Phrases dont la décision change par rapport aux règles : {len(change)} "
           f"({(change.effet == 'corrigée').sum()} corrigées, {(change.effet == 'dégradée').sum()} dégradées)", "",
           change[["texte", "branche", "regles", "hybride", "proba_mlp", "effet"]].to_markdown(index=False) if len(change) else "aucune.", "",
           "Figures : `intentions_courbes.png`. Erreurs et changements : `intentions_erreurs.csv`."]
    (RES / "intentions_resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for nom_jeu, t in tabs.items():
        print(f"\n{nom_jeu}\n" + t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n" + pd.DataFrame(par_branche).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nChangements vs règles : {len(change)} ({(change.effet == 'corrigée').sum()} corrigées, "
          f"{(change.effet == 'dégradée').sum()} dégradées) ; qui décide : {qui.to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
