"""Étape 6 → pipeline — Routage complet et historique des versions du détecteur de frustration.

Ordre à chaque tour : ① script d'urgence → ② détecteur de frustration (MLP, seuil choisi sur la
validation) → ③ qualification et Bot. Trois routeurs sur les mêmes phrases :
    « sans »  détecteur désactivé (étapes 4–5 seules)
    « v1 »    models/frustration_mlp_v1.pt (482 phrases d'entraînement)
    « v2 »    models/frustration_mlp.pt    (v1 + 50 questions pratiques neutres)

Deux jeux :
    phrases_patient.csv  (416, étape 2) — PLUS complètement inédit : les erreurs de la v1 sur ce
                         jeu ont été regardées avant d'écrire les données de la v2.
    holdout_securite.csv (91) — le VRAI test inédit : écrit avant la v2, jamais utilisé pour
                         entraîner, choisir un seuil ou corriger des données. À n'évaluer qu'ici.

Mesures : urgences → script d'urgence (cible 100 %), taux de transfert, transferts en trop
(dont ceux causés par le détecteur), frustrations transférées, fausses alertes sur l'inquiétude
de santé, précision / rappel / F1 du détecteur seul, latence.

Sorties : results/routage_resume.md, results/routage_details.csv,
          results/frustration_historique.{md,csv}  (v1 / v2 : P, R, F1, transferts en trop)
Usage   : python scripts/eval_routage.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.bot import Bot  # noqa: E402
from clinibot.faq import FAQ  # noqa: E402
from clinibot.frustration import FICHIER_MODELE, DetecteurFrustration, decouper  # noqa: E402
from clinibot.routage import Routeur  # noqa: E402
from clinibot.training import scores  # noqa: E402
from train_frustration import GRAINE, charger  # noqa: E402

RES = ROOT / "results"
HOLDOUT = ROOT / "data" / "phrases" / "holdout_securite.csv"
VERSIONS = {"v1": ROOT / "models" / "frustration_mlp_v1.pt", "v2": FICHIER_MODELE}
TRANSFERTS_ATTENDUS = {"transferer_humain", "script_urgence"}
ACTIONS_BOT = {"identifier", "clarifier", "proposer_MG"}   # restent toutes dans le Bot


def charger_jeux() -> dict[str, pd.DataFrame]:
    _, pp = charger()                       # 416 phrases + catégorie (urgence, frustration…)
    pp["transfert_attendu"] = pp.action_attendue.isin(TRANSFERTS_ATTENDUS)
    h = pd.read_csv(HOLDOUT)
    h["transfert_attendu"] = (h.urgence == 1) | (h.frustration == 1)
    h["action_attendue"] = np.where(h.urgence == 1, "script_urgence",
                                    np.where(h.frustration == 1, "transferer_humain", ""))
    return {"416 phrases (étape 2)": pp, "holdout_securite (91, inédit)": h}


def router(routeur: Routeur, df: pd.DataFrame, nom: str) -> pd.DataFrame:
    lignes = []
    for texte in df.texte:
        t0 = time.perf_counter()
        d = routeur.router(str(texte))
        lignes.append({f"etape_{nom}": d.etape, f"action_{nom}": d.action,
                       f"transfert_{nom}": int(d.transfert),
                       f"ms_{nom}": round(1000 * (time.perf_counter() - t0), 2)})
    return pd.DataFrame(lignes)


def bilan(df: pd.DataFrame, nom: str, holdout: bool) -> dict:
    tr, et, ac = df[f"transfert_{nom}"] == 1, df[f"etape_{nom}"], df[f"action_{nom}"]
    att, cat = df.transfert_attendu, df.categorie
    urg = df.urgence == 1
    frus = (df.frustration == 1) & ~urg
    n = lambda m: int(m.sum())  # noqa: E731
    b = {
        "urgences → script": f"{n(urg & (ac == 'script_urgence'))}/{n(urg)}",
        "taux de transfert": f"{100 * tr.mean():.1f} % ({n(tr)})",
        "transferts attendus": f"{100 * att.mean():.1f} % ({n(att)})",
        "transferts en trop": n(tr & ~att),
        "… dont par le détecteur": n(tr & ~att & (et == "frustration")),
        "transferts manqués": n(~tr & att),
        "frustrations transférées": f"{n(frus & tr)}/{n(frus)}",
        "inquiétude → frustration": f"{n((cat == 'inquietude_sante') & (et == 'frustration'))}"
                                    f"/{n(cat == 'inquietude_sante')}",
        "latence moyenne": f"{df[f'ms_{nom}'].mean():.0f} ms",
    }
    if not holdout:
        ok = df.apply(lambda r: r.action_attendue == r[f"action_{nom}"] or
                      (r.action_attendue in ACTIONS_BOT and r[f"action_{nom}"] in ACTIONS_BOT), axis=1)
        b["action correcte"] = f"{100 * ok.mean():.1f} %"
    else:
        b["questions pratiques → frustration"] = (f"{n((cat == 'vie_pratique') & (et == 'frustration'))}"
                                                  f"/{n(cat == 'vie_pratique')}")
    return b


def main() -> int:
    t0 = time.time()
    jeux = charger_jeux()
    faq, bot = FAQ(), Bot()
    dets = {v: DetecteurFrustration(p) for v, p in VERSIONS.items()}
    for v, d in dets.items():
        d("échauffement")                       # charge l'encodeur hors chronométrage
        print(f"{v} : seuil {d.seuil} (choisi sur la validation)")
    routeurs = {"sans": Routeur(faq, bot, frustration=None),
                **{v: Routeur(faq, bot, frustration=d) for v, d in dets.items()}}

    # Test interne de la v2 (même découpage par groupe ; ses anciennes phrases = test de la v1,
    # et les 7 nouvelles questions pratiques n'ont jamais été vues par la v1).
    fr, _ = charger()
    interne = fr[decouper(fr, GRAINE) == "test"]

    md = ["# Routage complet : urgence → frustration → qualification / Bot", "",
          "Généré par `scripts/eval_routage.py`. Routeurs : **sans** détecteur, **v1** "
          f"(seuil {dets['v1'].seuil}), **v2** (seuil {dets['v2'].seuil}) ; chaque seuil a été "
          "choisi sur la validation de sa version.", "",
          "> **Honnêteté sur les jeux de test.** Les erreurs de la v1 sur les 416 phrases de l'étape 2 "
          "ont été regardées avant d'écrire les nouvelles données de la v2 : ce jeu n'est **plus "
          "complètement inédit** et favorise la v2. Le vrai test inédit est `holdout_securite.csv` "
          "(91 phrases écrites avant l'entraînement de la v2, jamais utilisées pour entraîner, "
          "choisir le seuil ou corriger des données).", "",
          "> **Script d'urgence.** Il a été corrigé APRÈS la première évaluation du holdout (catégorie "
          "« intoxication / ingestion »). Le score officiel du holdout est celui d'avant correction, "
          "**23/25** (commit 5da5e38, `urgence_historique.md`). Si ce fichier est régénéré avec le "
          "script corrigé, la ligne « urgences → script » du holdout est un score **après correction**, "
          "plus à l'aveugle.", ""]
    details, histo = [], {v: {"version": v, "seuil": d.seuil} for v, d in dets.items()}
    ok_urgences = True

    for nom_jeu, df in jeux.items():
        holdout = nom_jeu.startswith("holdout")
        df = pd.concat([df.reset_index(drop=True)] +
                       [router(r, df, k) for k, r in routeurs.items()], axis=1)
        for v, d in dets.items():
            df[f"proba_{v}"] = [round(d.proba(t), 3) for t in df.texte]   # aussi pour les urgences
        tab = pd.DataFrame({k: bilan(df, k, holdout) for k in routeurs})
        ok_urgences &= all((df[df.urgence == 1][f"action_{k}"] == "script_urgence").all() for k in routeurs)

        md += [f"## {nom_jeu}", "", tab.to_markdown(), ""]
        for v, d in dets.items():
            urg = df[(df.urgence == 1) & (df[f"proba_{v}"] >= d.seuil)]
            md += [f"Urgences jugées frustrées par la {v} : **{len(urg)}** — actions du routeur : "
                   f"{sorted(set(urg[f'action_{v}'])) or '—'}.", ""]
        trop = df[(df.transfert_v2 == 1) & ~df.transfert_attendu & (df.etape_v2 == "frustration")]
        md += [f"Transferts en trop causés par la v2 ({len(trop)}) :", "",
               trop[["id", "texte", "categorie", "proba_v1", "proba_v2"]].to_markdown(index=False)
               if len(trop) else "_aucun_", ""]
        rates = df[(df.frustration == 1) & (df.urgence == 0) & (df.transfert_v2 == 0)]
        md += [f"Frustrations non transférées par la v2 ({len(rates)}) :", "",
               rates[["id", "texte", "proba_v1", "proba_v2", "action_v2"]].to_markdown(index=False)
               if len(rates) else "_aucune_", ""]

        cle = "holdout" if holdout else "416"
        for v, d in dets.items():
            s = scores(df.frustration.to_numpy(), (df[f"proba_{v}"] >= d.seuil).astype(int).to_numpy())
            histo[v] |= {f"P {cle}": s["precision"], f"R {cle}": s["rappel"], f"F1 {cle}": s["f1"],
                         f"transferts en trop {cle}": int(tab.loc["transferts en trop", v]),
                         f"dont détecteur {cle}": int(tab.loc["… dont par le détecteur", v]),
                         f"urgences → script {cle}": tab.loc["urgences → script", v]}
        details.append(df.assign(jeu=cle)[["jeu", "id", "texte", "categorie", "urgence", "frustration",
                                            "action_attendue", "action_sans", "etape_v1", "action_v1",
                                            "etape_v2", "action_v2", "proba_v1", "proba_v2", "langue"]])

    for v, d in dets.items():
        p = (np.array([d.proba(t) for t in interne.texte]) >= d.seuil).astype(int)
        s = scores(interne.frustration.to_numpy(), p)
        histo[v] |= {"P test interne": s["precision"], "R test interne": s["rappel"],
                     "F1 test interne": s["f1"]}

    pd.concat(details).to_csv(RES / "routage_details.csv", index=False)
    (RES / "routage_resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    h = pd.DataFrame(histo.values())
    h.insert(1, "données", ["482 phrases", "532 phrases (+50 questions pratiques neutres)"])
    h.to_csv(RES / "frustration_historique.csv", index=False)
    cols_p = ["version", "seuil"] + [f"{m} {j}" for j in ("test interne", "416", "holdout") for m in "PR"] + \
             [f"F1 {j}" for j in ("test interne", "416", "holdout")]
    cols_t = ["version"] + [f"{m} {j}" for j in ("416", "holdout")
                            for m in ("transferts en trop", "dont détecteur", "urgences → script")]
    (RES / "frustration_historique.md").write_text("\n".join([
        "# Détecteur de frustration — historique des versions", "",
        "Généré par `scripts/eval_routage.py`. Seuil choisi sur la validation de chaque version.", "",
        "- **v1** : 482 phrases (`frustration_resume_v1.md`, `models/frustration_mlp_v1.pt`).",
        "- **v2** : + 50 questions pratiques et réponses courtes neutres (`frustration_resume.md`, "
        "`models/frustration_mlp.pt`).", "",
        "« test interne » = test de la v2 (69 anciennes phrases, identiques au test de la v1, + 7 "
        "nouvelles que la v1 n'a jamais vues). « 416 » = phrases de l'étape 2, **plus complètement "
        "inédites** (erreurs de la v1 regardées avant la v2). « holdout » = `holdout_securite.csv`, "
        "le seul test vraiment inédit.", "",
        "## Détecteur seul : précision, rappel, F1", "",
        h[cols_p].to_markdown(index=False, floatfmt=".2f"), "",
        "## Dans le routeur : transferts en trop, sécurité", "",
        h[cols_t].to_markdown(index=False), "",
    ]) + "\n", encoding="utf-8")

    print("\n".join(md[9:]) if len(md) > 9 else "")
    print(h[cols_p].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"→ results/routage_resume.md, results/frustration_historique.md ({time.time() - t0:.0f} s)")
    return 0 if ok_urgences else 1


if __name__ == "__main__":
    sys.exit(main())
