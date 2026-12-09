"""Étape 6 — Entraînement et évaluation du détecteur de frustration (modèle 1, WP5).

Suit la section « Modèle 1 » du README :
    1. découpage 70 / 15 / 15 stratifié, par groupe (data/phrases/frustration.csv) ;
    2. embeddings multilingues gelés (paraphrase-multilingual-MiniLM-L12-v2, 384 dim.) ;
    3. recherche en grille (108 configurations) sur la validation, graine 42, early stopping
       (100 époques max, patience 10 sur la perte de validation) → results/grid_frustration.csv ;
    4. seuil de décision 0,30 → 0,70 choisi sur la validation ;
    5. références : règles / lexique, régression logistique sur les mêmes embeddings ;
    6. validation croisée 5 plis (train + val, par groupe) pour la variance du score ;
    7. UN SEUL passage sur le test : interne (15 %) et externe (416 phrases de l'étape 2 :
       20 frustrées, 10 inquiétudes, 25 urgences). ATTENTION (v2) : on a regardé les erreurs
       de la v1 sur ces 416 phrases avant d'ajouter les questions pratiques ; ce jeu n'est
       donc plus complètement inédit. Le vrai test inédit est data/phrases/holdout_securite.csv,
       évalué une seule fois par scripts/eval_routage.py.

Sorties (results/) :
    grid_frustration.csv          tous les essais de la grille
    frustration_courbes.png       pertes et accuracy train vs validation (meilleure config,
                                  et la même sans early stopping)
    frustration_confusion.png     matrices de confusion (test interne, test externe)
    frustration_pr.png            courbes précision-rappel (test interne)
    frustration_erreurs.csv       phrases mal classées (analyse des erreurs)
    frustration_resume.md         tableau des résultats
Modèle : models/frustration_mlp.pt (non versionné).

Usage : python scripts/train_frustration.py [--embeddings NOM_HF] [--version v3]
"""
from __future__ import annotations

import argparse
import importlib.util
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
from sklearn.metrics import confusion_matrix, precision_recall_curve  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.frustration import (FICHIER_MODELE, MODELE_EMB, decouper, encoder,  # noqa: E402
                                  regle_frustration)
from clinibot.training import (Config, choisir_seuil, config_depuis, entrainer,  # noqa: E402
                               n_parametres, predire_proba, recherche_grille, scores)

GRAINE = 42
RES = ROOT / "results"
BLEU, ORANGE = "#2a78d6", "#eb6834"          # palette catégorielle, ordre fixe
ENCRE, ENCRE2, GRILLE_C = "#0b0b0b", "#52514e", "#e4e3df"
CATS_DIFFICILES = ["inquietude_sante", "colere_maladie", "frustration_autre"]

torch.set_num_threads(6)


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
def charger() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge le jeu de frustration découpé (train / val / test) et les 416 phrases annotées comme jeu externe."""
    df = pd.read_csv(ROOT / "data" / "phrases" / "frustration.csv")
    df["jeu"] = decouper(df, GRAINE)

    ext = pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv")
    spec = importlib.util.spec_from_file_location("bp", ROOT / "scripts" / "build_phrases.py")
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)                      # main() n'est pas lancé à l'import
    inquietude = {l.split("|")[0] for l in bp.INQUIETUDE}
    ext["categorie"] = np.where(ext.frustration == 1, "frustration",
                        np.where(ext.texte.isin(inquietude), "inquietude_sante",
                         np.where(ext.urgence == 1, "urgence", "autre")))
    if (ext.categorie == "inquietude_sante").sum() != len(inquietude):
        raise ValueError("phrases d'inquiétude introuvables dans phrases_patient.csv")
    return df, ext


def taux_fausses_alertes(d: pd.DataFrame, pred: np.ndarray, categorie: str) -> tuple[int, int]:
    """(fausses alertes, total) pour les phrases d'une catégorie (ex. inquiétude)."""
    m = (d.categorie == categorie).to_numpy()
    return int(pred[m].sum()), int(m.sum())


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _axes_sobres(ax):
    """Style sobre des graphiques : sans cadre haut / droit, grille claire."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(ENCRE2)
    ax.tick_params(colors=ENCRE2, labelsize=9)
    ax.grid(color=GRILLE_C, linewidth=0.8)
    ax.set_axisbelow(True)


def figure_courbes(h_es: dict, h_sans: dict, nom_cfg: str, chemin: Path):
    """Courbes perte et accuracy (train vs validation), avec et sans early stopping."""
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), sharex="col")
    for col, (h, titre) in enumerate([(h_es, "Meilleure configuration (early stopping)"),
                                      (h_sans, "Même configuration, SANS early stopping")]):
        ep = np.arange(1, len(h["perte_train"]) + 1)
        for lig, (cle, ylab) in enumerate([("perte", "perte (entropie croisée pondérée)"),
                                           ("acc", "accuracy (seuil 0,5)")]):
            ax = axs[lig, col]
            _axes_sobres(ax)
            ax.plot(ep, h[f"{cle}_train"], color=BLEU, lw=2, label="train")
            ax.plot(ep, h[f"{cle}_val"], color=ORANGE, lw=2, label="validation")
            b = h_es["meilleure_epoque"]
            ax.axvline(b, color=ENCRE2, lw=1, ls="--")
            if lig == 0:
                ax.set_title(titre, fontsize=11, color=ENCRE, loc="left")
                ax.annotate(f"meilleure époque : {b}", xy=(b, ax.get_ylim()[1]), xytext=(4, -12),
                            textcoords="offset points", fontsize=8, color=ENCRE2)
            ax.set_ylabel(ylab, fontsize=9, color=ENCRE2)
            if lig == 1:
                ax.set_xlabel("époque", fontsize=9, color=ENCRE2)
            ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Détecteur de frustration — courbes d'apprentissage\n{nom_cfg}",
                 fontsize=12, color=ENCRE, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def figure_confusions(mats: list[tuple[str, np.ndarray]], chemin: Path):
    """Matrices de confusion normalisées par ligne, une par méthode comparée."""
    from matplotlib.colors import LinearSegmentedColormap
    bleus = LinearSegmentedColormap.from_list("bleus", ["#f4f8fe", "#86b6ef", "#2a78d6", "#0d366b"])
    fig, axs = plt.subplots(1, len(mats), figsize=(5.2 * len(mats), 4.4))
    for ax, (titre, m) in zip(np.atleast_1d(axs), mats):
        ax.imshow(m / m.sum(axis=1, keepdims=True), cmap=bleus, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                part = m[i, j] / m[i].sum()
                ax.text(j, i, f"{m[i, j]}\n({part:.0%} de la ligne)", ha="center", va="center",
                        fontsize=10, color="white" if part > 0.55 else ENCRE)
        ax.set_xticks([0, 1], ["prédit 0", "prédit 1"])
        ax.set_yticks([0, 1], ["vrai 0\n(non frustré)", "vrai 1\n(frustré)"])
        ax.tick_params(length=0, labelsize=9, colors=ENCRE2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(titre, fontsize=10, color=ENCRE, loc="left")
    fig.suptitle("Matrices de confusion — MLP au seuil choisi sur la validation",
                 fontsize=12, color=ENCRE, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def figure_pr(courbes: list[tuple[str, np.ndarray, np.ndarray, str]], points, chemin: Path):
    """Courbes précision-rappel et points de fonctionnement des méthodes comparées."""
    fig, ax = plt.subplots(figsize=(6.2, 5))
    _axes_sobres(ax)
    for nom, p, r, c in courbes:
        ax.plot(r, p, color=c, lw=2, label=nom)
    for nom, (r, p), c, mk in points:
        ax.plot([r], [p], marker=mk, ms=9, color=c, ls="none", label=nom,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlabel("rappel", fontsize=9, color=ENCRE2)
    ax.set_ylabel("précision", fontsize=9, color=ENCRE2)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("Courbe précision-rappel — test interne", fontsize=11, color=ENCRE, loc="left")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> int:
    """Grille d'hyperparamètres, choix du seuil, évaluation unique sur le test, figures, sauvegarde du modèle."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default=MODELE_EMB, help="modèle d'embeddings gelé (nom Hugging Face)")
    ap.add_argument("--version", default="v2", help="v2 = production ; toute autre version écrit "
                    "ses fichiers avec le suffixe _<version> (n'écrase jamais le modèle en production)")
    args = ap.parse_args()
    emb = args.embeddings
    suf = "" if args.version == "v2" else f"_{args.version}"
    sortie = lambda nom: RES / nom.replace(".", f"{suf}.")  # noqa: E731
    fichier_modele = FICHIER_MODELE.with_name(f"frustration_mlp{suf}.pt")
    t0 = time.time()
    df, ext = charger()
    tr, va, te = (df.jeu == "train").to_numpy(), (df.jeu == "val").to_numpy(), (df.jeu == "test").to_numpy()
    print(f"Données : {len(df)} phrases → train {tr.sum()} · val {va.sum()} · test {te.sum()} "
          f"(groupes jamais partagés) ; test externe : {len(ext)} phrases")
    repart = pd.crosstab(df.categorie, df.jeu)[["train", "val", "test"]]
    for nom, m in (("train", tr), ("val", va), ("test", te)):
        print(f"  {nom:5s} frustrées {df.frustration[m].mean():.0%}, " + ", ".join(
            f"{c} {repart.loc[c, nom]}" for c in CATS_DIFFICILES))
    pd.DataFrame({"id": df.id, "jeu": df.jeu}).to_csv(RES / "frustration_decoupage.csv", index=False)

    print(f"Embeddings ({emb}, gelés)…")
    X = encoder(df.texte.tolist(), modele=emb)
    Xext = encoder(ext.texte.tolist(), modele=emb)
    y, yext = df.frustration.to_numpy(), ext.frustration.to_numpy()

    # --- 1. Grille -----------------------------------------------------------------------
    print("Recherche en grille (validation)…")
    essais = recherche_grille(X[tr], y[tr], X[va], y[va], graine=GRAINE)
    grille = pd.DataFrame(essais)
    grille.insert(0, "rang", range(1, len(grille) + 1))
    grille.to_csv(sortie("grid_frustration.csv"), index=False)
    meilleur = essais[0]
    cfg = config_depuis(meilleur)
    print(f"Meilleure : {cfg.nom()} → F1 val {meilleur['f1_val']:.3f} au seuil {meilleur['seuil']}")

    # --- 2. Réentraînement de la meilleure configuration (même graine) + courbes ------------
    modele, hist = entrainer(X[tr], y[tr], X[va], y[va], cfg, GRAINE)
    seuil, f1_val = choisir_seuil(y[va], predire_proba(modele, X[va]))
    cfg_sans = Config(**{**cfg.__dict__, "patience": cfg.max_epoques})
    _, hist_sans = entrainer(X[tr], y[tr], X[va], y[va], cfg_sans, GRAINE)
    figure_courbes(hist, hist_sans, cfg.nom(), sortie("frustration_courbes.png"))

    # --- 3. Références (réglées sur la validation, comme le MLP) ---------------------------
    meilleur_lr = None
    for C in (0.01, 0.1, 1.0, 10.0, 100.0):
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X[tr], y[tr])
        s, f = choisir_seuil(y[va], lr.predict_proba(X[va])[:, 1])
        if meilleur_lr is None or f > meilleur_lr[2]:
            meilleur_lr = (C, s, f, lr)
    C_lr, seuil_lr, f1_val_lr, logreg = meilleur_lr
    regles_val = scores(y[va], np.array([regle_frustration(t) for t in df.texte[va]]))["f1"]

    # --- 4. Validation croisée 5 plis (train + val, par groupe) -----------------------------
    # Nombre d'époques fixé à la meilleure époque trouvée (pas d'early stopping sur le pli évalué).
    tv = tr | va
    Xtv, ytv, gtv = X[tv], y[tv], df.groupe[tv].to_numpy()
    cfg_cv = Config(**{**cfg.__dict__, "max_epoques": hist["meilleure_epoque"],
                       "patience": hist["meilleure_epoque"] + 1})
    f1_cv = []
    for k, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=GRAINE)
                               .split(Xtv, ytv, gtv)):
        m, _ = entrainer(Xtv[a], ytv[a], Xtv[b], ytv[b], cfg_cv, GRAINE + k)
        f1_cv.append(scores(ytv[b], (predire_proba(m, Xtv[b]) >= seuil).astype(int))["f1"])
    print(f"Validation croisée 5 plis : F1 = {np.mean(f1_cv):.3f} ± {np.std(f1_cv):.3f}")

    # --- 5. TEST (une seule fois) ----------------------------------------------------------
    p_te, p_ext = predire_proba(modele, X[te]), predire_proba(modele, Xext)
    preds = {
        "Règles / lexique": (np.array([regle_frustration(t) for t in df.texte[te]]),
                             np.array([regle_frustration(t) for t in ext.texte])),
        f"Régression logistique (C={C_lr:g}, seuil {seuil_lr})":
            ((logreg.predict_proba(X[te])[:, 1] >= seuil_lr).astype(int),
             (logreg.predict_proba(Xext)[:, 1] >= seuil_lr).astype(int)),
        f"MLP (seuil {seuil})": ((p_te >= seuil).astype(int), (p_ext >= seuil).astype(int)),
    }
    dte = df[te].reset_index(drop=True)
    lignes = []
    for nom, (pi, pe) in preds.items():
        si, se = scores(y[te], pi), scores(yext, pe)
        ligne = {"Modèle": nom, "P": si["precision"], "R": si["rappel"], "F1": si["f1"],
                 "F1 ext.": se["f1"], "P ext.": se["precision"], "R ext.": se["rappel"]}
        for c in CATS_DIFFICILES:
            ligne[c] = "{}/{}".format(*taux_fausses_alertes(dte, pi, c))
        ligne["inquiétude ext."] = "{}/{}".format(*taux_fausses_alertes(ext, pe, "inquietude_sante"))
        ligne["urgences ext."] = "{}/{}".format(*taux_fausses_alertes(ext, pe, "urgence"))
        ligne["autres ext."] = "{}/{}".format(*taux_fausses_alertes(ext, pe, "autre"))
        lignes.append(ligne)
    tab = pd.DataFrame(lignes)

    pred_mlp_te, pred_mlp_ext = preds[f"MLP (seuil {seuil})"]
    par_source = {s: scores(y[te][dte.source == s], pred_mlp_te[dte.source == s])
                  for s in ("manuel", "gabarit")}
    par_langue = {l: (scores(y[te][dte.langue == l], pred_mlp_te[dte.langue == l]),
                      int((dte.langue == l).sum())) for l in ("fr", "mixte", "darija")}

    figure_confusions([(f"Test interne ({te.sum()} phrases)", confusion_matrix(y[te], pred_mlp_te)),
                       (f"Test externe — étape 2 ({len(ext)} phrases)",
                        confusion_matrix(yext, pred_mlp_ext))], sortie("frustration_confusion.png"))
    pr_mlp = precision_recall_curve(y[te], p_te)
    pr_lr = precision_recall_curve(y[te], logreg.predict_proba(X[te])[:, 1])
    s_reg = scores(y[te], preds["Règles / lexique"][0])
    figure_pr([("MLP", pr_mlp[0], pr_mlp[1], BLEU), ("Régression logistique", pr_lr[0], pr_lr[1], ORANGE)],
              [(f"MLP au seuil {seuil}", (scores(y[te], pred_mlp_te)["rappel"],
                                          scores(y[te], pred_mlp_te)["precision"]), BLEU, "o"),
               ("Règles / lexique", (s_reg["rappel"], s_reg["precision"]), ENCRE2, "s")],
              sortie("frustration_pr.png"))

    err = pd.concat([
        dte.assign(jeu="test", proba=p_te, pred=pred_mlp_te)[["jeu", "texte", "frustration", "categorie", "langue", "source", "proba", "pred"]],
        ext.assign(jeu="externe", proba=p_ext, pred=pred_mlp_ext, source=ext.source)[["jeu", "texte", "frustration", "categorie", "langue", "source", "proba", "pred"]],
    ])
    err = err[err.frustration != err.pred].sort_values(["jeu", "frustration", "proba"])
    err.round({"proba": 3}).to_csv(sortie("frustration_erreurs.csv"), index=False)

    fichier_modele.parent.mkdir(exist_ok=True)
    torch.save({"etat": modele.state_dict(), "dim": X.shape[1], "couches": list(cfg.couches),
                "dropout": cfg.dropout, "seuil": seuil, "embeddings": emb}, fichier_modele)

    # --- 6. Résumé -------------------------------------------------------------------------
    pct = lambda v: f"{v:.2f}"  # noqa: E731
    md = [
        f"# Détecteur de frustration — résultats {args.version} (étape 6 / WP5, modèle 1)", "",
        ("v2 = v1 + 50 questions pratiques et réponses courtes neutres (catégorie `vie_pratique`). "
         if args.version == "v2" else
         f"{args.version} = mêmes données que la v2 (532 phrases), modèle d'embeddings `{emb}` "
         "choisi par `scripts/experience_embeddings.py` (validation croisée uniquement). ") +
        "Résultats des versions précédentes : `frustration_resume_v1.md`, `frustration_resume_v2.md` ; "
        "comparaison : `frustration_historique.md`.", "",
        f"Généré par `scripts/train_frustration.py` (graine {GRAINE}, {time.time() - t0:.0f} s).", "",
        "## Données", "",
        f"- `data/phrases/frustration.csv` : {len(df)} phrases ({int(y.sum())} frustrées), "
        f"découpage par groupe : train {tr.sum()} · val {va.sum()} · test {te.sum()}.",
        f"- Test externe : les {len(ext)} phrases de l'étape 2 (jamais utilisées pour entraîner ni pour choisir le seuil, "
        "mais PLUS inédites depuis la v2 : leurs erreurs ont guidé l'ajout des questions pratiques ; "
        "le vrai test inédit est `holdout_securite.csv`, voir `routage_resume.md` ; {int(yext.sum())} frustrées, "
        f"{(ext.categorie == 'inquietude_sante').sum()} inquiétudes, {(ext.categorie == 'urgence').sum()} urgences).",
        f"- Embeddings gelés : `{emb}` ({X.shape[1]} dim.).", "",
        "Répartition par catégorie (stratifiée, par groupe) :", "",
        repart.to_markdown(), "",
        "## Recherche en grille (108 configurations, sélection sur la validation)", "",
        f"Meilleure : **{cfg.nom()}** — {n_parametres(modele):,} paramètres entraînables.".replace(",", " "),
        f"F1 validation {f1_val:.3f} au seuil {seuil} ; arrêt à l'époque {hist['epoques']}, "
        f"meilleure époque {hist['meilleure_epoque']}.", "",
        "Les 10 meilleures configurations :", "",
        grille.head(10)[["rang", "lr", "batch", "couches", "dropout", "weight_decay", "f1_val",
                         "seuil", "perte_val", "meilleure_epoque"]].to_markdown(index=False), "",
        "Effet de chaque hyperparamètre (F1 de validation moyen / max sur les configurations "
        "qui ont cette valeur) :", "",
    ]
    for hp in ("lr", "batch", "couches", "dropout", "weight_decay"):
        g = grille.groupby(hp).agg(f1_moyen=("f1_val", "mean"), f1_max=("f1_val", "max"),
                                   perte_val=("perte_val", "mean"),
                                   epoque=("meilleure_epoque", "mean")).round(3)
        md += [f"**{hp}**", "", g.to_markdown(), ""]
    md += [
        "## Validation croisée 5 plis (train + val, par groupe)", "",
        f"F1 = **{np.mean(f1_cv):.3f} ± {np.std(f1_cv):.3f}** (plis : "
        + ", ".join(f"{v:.3f}" for v in f1_cv) + ")", "",
        "## Références sur la validation", "",
        f"- Règles / lexique : F1 {regles_val:.3f}",
        f"- Régression logistique (C={C_lr:g}) : F1 {f1_val_lr:.3f} au seuil {seuil_lr}",
        f"- MLP : F1 {f1_val:.3f} au seuil {seuil}", "",
        "## Test (un seul passage)", "",
        "P / R / F1 = test interne ; « ext. » = 416 phrases de l'étape 2. Colonnes de catégories : "
        "fausses alertes / nombre de phrases (toutes étiquetées 0).", "",
        tab.to_markdown(index=False, floatfmt=".2f"), "",
        "MLP par source (test interne) : " + " · ".join(
            f"{s} F1 {v['f1']:.2f}" for s, v in par_source.items()),
        "", "MLP par langue (test interne) : " + " · ".join(
            f"{l} F1 {v['f1']:.2f} (n={n})" for l, (v, n) in par_langue.items()), "",
        f"Figures : `frustration_courbes{suf}.png`, `frustration_confusion{suf}.png`, `frustration_pr{suf}.png`. "
        f"Erreurs : `frustration_erreurs{suf}.csv`.",
    ]
    sortie("frustration_resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(tab.to_string(index=False, float_format=pct))
    print(f"→ {sortie('frustration_resume.md').name} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
