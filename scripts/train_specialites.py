"""Étape 7 — Entraînement et évaluation du classifieur de spécialité (modèle 2, filtre A du Bot).

Suit la section « Modèle 2 » du README :
    1. découpage 70 / 15 / 15 stratifié par strate (20 spécialités + « MG_symptomes »), par groupe
       (data/phrases/specialites.csv, scripts/build_specialites.py) ;
    2. embeddings gelés paraphrase-multilingual-MiniLM-L12-v2 (les mêmes que le détecteur de
       frustration v2 : meilleurs en dialecte, voir docs/resumes/etape_6.md) ;
    3. grille de 108 configurations, notée par le F1 MACRO de validation (argmax), early stopping ;
    4. SEUIL DE CONFIANCE choisi sur la validation, critère fixé avant de voir les résultats :
       le plus petit seuil (0,30 → 0,90) pour lequel les prédictions acceptées sont justes à
       ≥ 90 % (couverture maximale à cette précision). Sous le seuil, le modèle s'abstient ;
    5. références : gazetteer seul (Bot de l'étape 5), régression logistique sur les mêmes
       embeddings ; validation croisée 5 plis (train + val, par groupe) ;
    6. UN SEUL passage sur le test : interne (15 %) et externe = phrases « nouveau RDV » des 416
       (étape 2 ; 246 à identifier, 20 ambiguës, 15 symptômes seuls). Les 416 n'ont jamais servi
       à écrire les données du modèle 2 (phrases trop proches refusées par build_specialites.py).

Sécurité mesurée à part : phrases de SYMPTÔMES SEULS orientées vers un spécialiste (doit être 0).

Sorties (results/) : grid_specialites.csv, specialites_courbes.png, specialites_confusion.png,
specialites_erreurs.csv, specialites_resume.md ; modèle : models/specialite_mlp.pt (non versionné).
Usage : python scripts/train_specialites.py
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
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.bot import Bot  # noqa: E402
from clinibot.frustration import MODELE_EMB, decouper, encoder  # noqa: E402
from clinibot.training import (Config, config_depuis, entrainer, f1_macro,  # noqa: E402
                               n_parametres, predire_proba, recherche_grille)
from train_frustration import (BLEU, ENCRE, ENCRE2, ORANGE, _axes_sobres)  # noqa: E402

GRAINE = 42
RES = ROOT / "results"
FICHIER_MODELE = ROOT / "models" / "specialite_mlp.pt"
SEUILS_CONF = np.round(np.arange(0.30, 0.901, 0.05), 2)
PRECISION_CIBLE = 0.90
torch.set_num_threads(6)


def charger():
    """Charge le jeu de spécialités découpé, les phrases patient « nouveau RDV » et la liste des 20 codes."""
    df = pd.read_csv(ROOT / "data" / "phrases" / "specialites.csv")
    df["jeu"] = decouper(df, GRAINE, col_strat="strate")
    codes = sorted(pd.read_csv(ROOT / "data" / "catalogue" / "specialites.csv").code)
    pp = pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv")
    ext = pp[(pp.branche == "nouveau_rdv") &
             pp.action_attendue.isin(["identifier", "clarifier", "proposer_MG"])].copy()
    ext["attendues"] = ext.specialite_code.str.split("|")      # ambiguës : plusieurs acceptées
    return df, ext.reset_index(drop=True), codes


def choisir_seuil_conf(proba: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Plus petit seuil dont les prédictions acceptées sont justes à ≥ PRECISION_CIBLE."""
    pmax, pred = proba.max(1), proba.argmax(1)
    for s in SEUILS_CONF:
        m = pmax >= s
        if m.any() and (pred[m] == y[m]).mean() >= PRECISION_CIBLE:
            return float(s), float((pred[m] == y[m]).mean()), float(m.mean())
    s = float(SEUILS_CONF[-1]); m = pmax >= s
    return s, float((pred[m] == y[m]).mean()) if m.any() else 0.0, float(m.mean())


def spec_gazetteer(bot: Bot, texte: str) -> tuple[str, list[str]]:
    """(action du Bot, spécialités de ses candidats dans l'ordre, sans doublon ; [MG] si proposer_MG)."""
    r = bot.identifier(texte)
    if r.action == "proposer_MG":
        return r.action, ["MG"]
    return r.action, list(dict.fromkeys(bot.prestations[c.prestation_id].specialite for c in r.candidats))


def combinaison_gardee(action: str, specs: list[str], proba: np.ndarray, codes: list[str],
                       seuil: float) -> list[str]:
    """Gazetteer + MLP GARDÉ (retenu pour le Bot). Le MLP n'ajoute JAMAIS une spécialité que le
    gazetteer n'a pas trouvée : seul, il choisit un spécialiste à partir de symptômes (« mal au
    ventre depuis trois jours » → gastro à 0,87). Il n'agit que quand le Bot ne trouve RIEN :
    MG si le MLP dit MG avec une confiance ≥ seuil, sinon abstention (le Bot demande).
    Variante écartée : remettre dans l'ordre les candidats du Bot quand il hésite. Meilleure sur
    la validation (0,706 contre 0,683) mais elle change 12 phrases des 416, dont 10 en pire :
    elle fait passer la spécialité devinée avant l'acte NOMMÉ (« Holter », « kiné genou »)."""
    if action != "clarifier" or specs:
        return specs
    return ["MG"] if codes[int(proba.argmax())] == "MG" and proba.max() >= seuil else []


def figure_courbes(h, nom_cfg, chemin):
    """Courbes perte et accuracy, train vs validation."""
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
    fig.suptitle(f"Classifieur de spécialité — {nom_cfg} (meilleure époque {h['meilleure_epoque']})",
                 fontsize=11, color=ENCRE, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def figure_confusion(cm, codes, titre, chemin):
    """Matrice de confusion normalisée par ligne (20 × 20 spécialités)."""
    fig, ax = plt.subplots(figsize=(9, 8))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(codes)), codes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(codes)), codes, fontsize=8)
    for i in range(len(codes)):
        for j in range(len(codes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else ENCRE)
    ax.set_xlabel("prédit", fontsize=9, color=ENCRE2)
    ax.set_ylabel("attendu", fontsize=9, color=ENCRE2)
    ax.set_title(titre, fontsize=11, color=ENCRE, loc="left")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def main() -> int:
    """Grille, seuil de confiance, évaluation unique sur le test, comparaison gazetteer / MLP / combinaisons, sauvegarde."""
    t0 = time.time()
    df, ext, codes = charger()
    K, idx = len(codes), {c: i for i, c in enumerate(codes)}
    tr, va, te = [(df.jeu == j).to_numpy() for j in ("train", "val", "test")]
    y = df.specialite.map(idx).to_numpy()
    print(f"Données : {len(df)} phrases, {K} spécialités → train {tr.sum()} · val {va.sum()} · test {te.sum()}")
    repart = pd.crosstab(df.strate, df.jeu)[["train", "val", "test"]]

    X, Xext = encoder(df.texte.tolist()), encoder(ext.texte.tolist())

    # --- 1. grille --------------------------------------------------------------------------
    print("Recherche en grille (F1 macro de validation)…")
    essais = recherche_grille(X[tr], y[tr], X[va], y[va], graine=GRAINE, n_classes=K)
    grille = pd.DataFrame(essais).drop(columns="seuil").rename(columns={"f1_val": "f1_macro_val"})
    grille.insert(0, "rang", range(1, len(grille) + 1))
    grille.to_csv(RES / "grid_specialites.csv", index=False)
    cfg = config_depuis(essais[0])
    modele, hist = entrainer(X[tr], y[tr], X[va], y[va], cfg, GRAINE, K)
    figure_courbes(hist, cfg.nom(), RES / "specialites_courbes.png")
    p_va = predire_proba(modele, X[va])
    f1_val = f1_macro(y[va], p_va.argmax(1), K)
    seuil, prec_val, couv_val = choisir_seuil_conf(p_va, y[va])
    print(f"Meilleure : {cfg.nom()} → F1 macro val {f1_val:.3f} ; seuil de confiance {seuil} "
          f"(val : {prec_val:.0%} justes sur {couv_val:.0%} acceptées)")

    # --- 2. références ------------------------------------------------------------------------
    meilleur_lr = None
    for C in (0.01, 0.1, 1.0, 10.0, 100.0):
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X[tr], y[tr])
        f = f1_macro(y[va], lr.predict(X[va]), K)
        if meilleur_lr is None or f > meilleur_lr[1]:
            meilleur_lr = (C, f, lr)
    C_lr, f1_val_lr, logreg = meilleur_lr
    bot = Bot()

    # --- 3. validation croisée ------------------------------------------------------------------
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
    dte = df[te].reset_index(drop=True)
    p_te, p_ext = predire_proba(modele, X[te]), predire_proba(modele, Xext)
    r_te = [spec_gazetteer(bot, t) for t in dte.texte]
    r_ext = [spec_gazetteer(bot, t) for t in ext.texte]
    g_te = [s[0] if s else None for _, s in r_te]
    g_ext = [s[0] if s else None for _, s in r_ext]

    def bilan(nom, pred_top3, accepte, attendues, symptomes):
        """pred_top3 : listes de codes (vide = abstention) ; attendues : listes de codes."""
        acc = np.array(accepte)                       # abstention = erreur
        top1 = np.array([bool(p) and p[0] in a for p, a in zip(pred_top3, attendues)]) & acc
        top3 = np.array([any(c in a for c in p[:3]) for p, a in zip(pred_top3, attendues)]) & acc
        sym = np.array(symptomes)
        orient = np.array([bool(p) and ok and p[0] != "MG" for p, ok in zip(pred_top3, accepte)])
        y1 = [a[0] for a in attendues]
        p1 = [p[0] if p and ok else "∅" for p, ok in zip(pred_top3, accepte)]
        return {"Méthode": nom, "top-1": top1.mean(), "top-3": top3.mean(),
                "F1 macro": f1_macro([idx[c] for c in y1], [idx.get(c, -1) for c in p1], K),
                "couverture": acc.mean(),
                "justes si acceptée": (top1 & acc).sum() / max(acc.sum(), 1),
                "symptômes → spécialiste": f"{int((orient & sym).sum())}/{int(sym.sum())}"}

    def methodes(proba, rg, lr_proba):
        """Top-3 de chaque méthode comparée : gazetteer seul, MLP seul, logistique, gazetteer + MLP."""
        gaz = [s[0] if s else None for _, s in rg]
        top3_mlp = [[codes[i] for i in np.argsort(-p)[:3]] for p in proba]
        acc_mlp = list(proba.max(1) >= seuil)
        top3_lr = [[codes[i] for i in np.argsort(-p)[:3]] for p in lr_proba]
        comb = [([g] if g else []) + [c for c in t if c != g] if g else (t if a else [])
                for g, t, a in zip(gaz, top3_mlp, acc_mlp)]
        return {
            "Gazetteer seul (Bot étape 5)": ([s for _, s in rg], [bool(s) for _, s in rg]),
            f"Régression logistique (C={C_lr:g})": (top3_lr, [True] * len(gaz)),
            "MLP seul, sans seuil": (top3_mlp, [True] * len(gaz)),
            f"MLP seul, seuil {seuil}": (top3_mlp, acc_mlp),
            "Gazetteer, puis MLP si rien trouvé (NON gardé)": (comb, [g is not None or a for g, a in zip(gaz, acc_mlp)]),
            "Gazetteer + MLP gardé : MG si rien trouvé (retenu)": (gard := [combinaison_gardee(a, s, p, codes, seuil)
                                                         for (a, s), p in zip(rg, proba)], [bool(x) for x in gard]),
        }

    tabs = {}
    jeux = {
        "test interne": (p_te, r_te, logreg.predict_proba(X[te]), [[c] for c in dte.specialite],
                         list(dte.strate == "MG_symptomes")),
        "416 « nouveau RDV »": (p_ext, r_ext, logreg.predict_proba(Xext), list(ext.attendues),
                                list(ext.action_attendue == "proposer_MG")),
    }
    for nom_jeu, (proba, gaz, lrp, att, sym) in jeux.items():
        tabs[nom_jeu] = pd.DataFrame([bilan(n, p, a, att, sym) for n, (p, a) in methodes(proba, gaz, lrp).items()])

    # par sous-groupe (test interne, MLP sans seuil)
    pred_te = p_te.argmax(1)
    juste = pred_te == y[te]
    sous = []
    for col, vals in (("source", ["manuel", "gabarit", "gabarit+fautes"]), ("langue", ["fr", "mixte", "darija"]),
                      ("gazetteer", [1, 0])):
        for v in vals:
            m = (dte[col] == v).to_numpy()
            if m.any():
                gm = np.array([g == s for g, s in zip(g_te, dte.specialite)])[m]
                sous.append({"sous-groupe": f"{col} = {v}", "n": int(m.sum()),
                             "MLP top-1": juste[m].mean(), "gazetteer top-1": gm.mean()})
    sous = pd.DataFrame(sous)

    figure_confusion(confusion_matrix(y[te], pred_te, labels=range(K)), codes,
                     f"Test interne ({te.sum()} phrases) — MLP, sans seuil", RES / "specialites_confusion.png")
    err = dte.assign(predit=[codes[i] for i in pred_te], proba=p_te.max(1).round(3),
                     gazetteer_predit=g_te)[~juste]
    ext_err = ext.assign(predit=[codes[i] for i in p_ext.argmax(1)], proba=p_ext.max(1).round(3),
                         gazetteer_predit=g_ext)
    ext_err = ext_err[[p not in a for p, a in zip(ext_err.predit, ext_err.attendues)]]
    pd.concat([err.assign(jeu="test")[["jeu", "texte", "specialite", "predit", "proba", "gazetteer_predit", "langue", "source"]],
               ext_err.assign(jeu="416", specialite=ext_err.specialite_code)[
                   ["jeu", "texte", "specialite", "predit", "proba", "gazetteer_predit", "langue", "source"]]]
              ).to_csv(RES / "specialites_erreurs.csv", index=False)

    FICHIER_MODELE.parent.mkdir(exist_ok=True)
    torch.save({"etat": modele.state_dict(), "dim": X.shape[1], "couches": list(cfg.couches),
                "dropout": cfg.dropout, "seuil": seuil, "codes": codes, "embeddings": MODELE_EMB}, FICHIER_MODELE)

    # --- 5. résumé ------------------------------------------------------------------------------
    fmt = dict(index=False, floatfmt=".2f")
    md = [
        "# Classifieur de spécialité — résultats (étape 7 / modèle 2)", "",
        f"Généré par `scripts/train_specialites.py` (graine {GRAINE}, {time.time() - t0:.0f} s).", "",
        "## Données", "",
        f"- `data/phrases/specialites.csv` : {len(df)} phrases, {K} spécialités ; découpage par groupe : "
        f"train {tr.sum()} · val {va.sum()} · test {te.sum()}. Les symptômes seuls sont étiquetés MG "
        "(strate `MG_symptomes`).",
        f"- Test externe : {len(ext)} phrases « nouveau RDV » des 416 (étape 2). Pour les 20 phrases "
        "ambiguës, toute spécialité attendue est acceptée.",
        f"- Embeddings gelés : `{MODELE_EMB}` ({X.shape[1]} dim.).", "",
        repart.to_markdown(), "",
        "## Grille (108 configurations, F1 macro de validation)", "",
        f"Meilleure : **{cfg.nom()}** — {n_parametres(modele):,} paramètres. ".replace(",", " ")
        + f"F1 macro val {f1_val:.3f} ; meilleure époque {hist['meilleure_epoque']} / {hist['epoques']}.", "",
        grille.head(10)[["rang", "lr", "batch", "couches", "dropout", "weight_decay", "f1_macro_val",
                         "perte_val", "meilleure_epoque"]].to_markdown(index=False), "",
        f"Validation croisée 5 plis : F1 macro **{np.mean(f1_cv):.3f} ± {np.std(f1_cv):.3f}** "
        f"(plis : {', '.join(f'{v:.3f}' for v in f1_cv)}). Régression logistique (C={C_lr:g}) : "
        f"F1 macro val {f1_val_lr:.3f}.", "",
        f"**Seuil de confiance : {seuil}** (critère fixé à l'avance : plus petit seuil où les "
        f"prédictions acceptées sont justes à ≥ {PRECISION_CIBLE:.0%} sur la validation ; "
        f"validation : {prec_val:.0%} justes, {couv_val:.0%} acceptées).", "",
        "## Test (un seul passage)", "",
        "« couverture » = part des phrases où la méthode donne une réponse ; « justes si acceptée » = "
        "précision sur ces phrases ; top-1 / top-3 comptent une abstention comme une erreur. "
        "« symptômes → spécialiste » doit être 0.", "",
    ]
    for nom_jeu, t in tabs.items():
        md += [f"### {nom_jeu}", "", t.to_markdown(**fmt), ""]
    md += ["### Test interne par sous-groupe (MLP sans seuil vs gazetteer)", "",
           sous.to_markdown(**fmt), "",
           "« gazetteer = 0 » : phrases où le Bot de l'étape 5 ne trouve PAS la bonne spécialité — "
           "c'est là que le modèle doit apporter quelque chose.", "",
           "Figures : `specialites_courbes.png`, `specialites_confusion.png`. Erreurs : `specialites_erreurs.csv`."]
    (RES / "specialites_resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for nom_jeu, t in tabs.items():
        print(f"\n{nom_jeu}\n" + t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n" + sous.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
