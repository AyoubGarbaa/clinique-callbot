"""Étape 6 → pipeline — Routage complet et historique des versions du détecteur de frustration.

Ordre à chaque tour : ① script d'urgence → ② détecteur de frustration (MLP, seuil choisi sur la
validation) → ③ qualification et Bot. Trois routeurs sur les mêmes phrases :
    « sans »  détecteur désactivé (étapes 4–5 seules)
    « v1 »    models/frustration_mlp_v1.pt (482 phrases d'entraînement)
    « v2 »    models/frustration_mlp.pt    (v1 + 50 questions pratiques neutres) — EN PRODUCTION
    « v3 »    models/frustration_mlp_v3.pt (données de la v2, embeddings multilingual-e5-base) —
              non retenue : moins bonne que la v2 sur holdout_v2 (dialecte)

Deux jeux :
    phrases_patient.csv  (416, étape 2) — PLUS complètement inédit : les erreurs de la v1 sur ce
                         jeu ont été regardées avant d'écrire les données de la v2.
    holdout_securite.csv (91) — le VRAI test inédit : écrit avant la v2, jamais utilisé pour
                         entraîner, choisir un seuil ou corriger des données. À n'évaluer qu'ici.
                         Depuis la v3 il n'est plus tout à fait inédit : ses erreurs en dialecte
                         ont motivé l'essai d'autres modèles d'embeddings (choisis, eux, sans lui).
    holdout_v2.csv       (35, dialecte) — écrit après la v2, jamais regardé avant l'évaluation
                         de la v3 : le test inédit de la v3.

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
HOLDOUT_V2 = ROOT / "data" / "phrases" / "holdout_v2.csv"
VERSIONS = {"v1": ROOT / "models" / "frustration_mlp_v1.pt", "v2": FICHIER_MODELE,
            "v3": ROOT / "models" / "frustration_mlp_v3.pt"}
DONNEES = {"v1": "482 phrases, MiniLM", "v2": "532 phrases (+50 questions pratiques neutres), MiniLM",
           "v3": "532 phrases (comme la v2), multilingual-e5-base"}
PRODUCTION = "v2"           # erreurs détaillées pour la version en production
CLES = {"416 phrases (étape 2)": "416", "holdout_securite (91, inédit)": "holdout",
        "holdout_v2 (35, dialecte, inédit)": "holdout_v2"}
TRANSFERTS_ATTENDUS = {"transferer_humain", "script_urgence"}
ACTIONS_BOT = {"identifier", "clarifier", "proposer_MG"}   # restent toutes dans le Bot


def charger_jeux() -> dict[str, pd.DataFrame]:
    """Charge les 416 phrases et le holdout de sécurité, avec le transfert et l'action attendus."""
    _, pp = charger()                       # 416 phrases + catégorie (urgence, frustration…)
    pp["transfert_attendu"] = pp.action_attendue.isin(TRANSFERTS_ATTENDUS)
    h = pd.read_csv(HOLDOUT)
    h["transfert_attendu"] = (h.urgence == 1) | (h.frustration == 1)
    h["action_attendue"] = np.where(h.urgence == 1, "script_urgence",
                                    np.where(h.frustration == 1, "transferer_humain", ""))
    h2 = pd.read_csv(HOLDOUT_V2)
    h2["id"] = "V" + h2.id.astype(str).str.zfill(3)
    h2["transfert_attendu"] = (h2.urgence == 1) | (h2.frustration == 1)
    h2["action_attendue"] = np.where(h2.urgence == 1, "script_urgence",
                                     np.where(h2.frustration == 1, "transferer_humain", ""))
    return {"416 phrases (étape 2)": pp, "holdout_securite (91, inédit)": h,
            "holdout_v2 (35, dialecte, inédit)": h2}


def router(routeur: Routeur, df: pd.DataFrame, nom: str) -> pd.DataFrame:
    """Route chaque phrase avec `routeur` ; colonnes suffixées par `nom` (étape, action, transfert, proba)."""
    lignes = []
    for texte in df.texte:
        t0 = time.perf_counter()
        d = routeur.router(str(texte))
        lignes.append({f"etape_{nom}": d.etape, f"action_{nom}": d.action,
                       f"transfert_{nom}": int(d.transfert),
                       f"ms_{nom}": round(1000 * (time.perf_counter() - t0), 2)})
    return pd.DataFrame(lignes)


def bilan(df: pd.DataFrame, nom: str, holdout: bool) -> dict:
    """Indicateurs de sécurité d'une version : rappel urgence / frustration, fausses alertes, transferts."""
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
        neutre = cat.isin(["vie_pratique", "neutre"])
        b["questions pratiques → frustration"] = f"{n(neutre & (et == 'frustration'))}/{n(neutre)}"
    return b


def main() -> int:
    """Compare les versions du détecteur de frustration dans le routage complet ; écrit results/routage_*."""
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
          "Généré par `scripts/eval_routage.py`. Routeurs : **sans** détecteur, "
          + ", ".join(f"**{v}** (seuil {d.seuil})" for v, d in dets.items())
          + " ; chaque seuil a été choisi sur la validation de sa version.", "",
          "> **Honnêteté sur les jeux de test.** Les erreurs de la v1 sur les 416 phrases de l'étape 2 "
          "ont été regardées avant d'écrire les nouvelles données de la v2 : ce jeu n'est **plus "
          "complètement inédit** et favorise la v2. Le vrai test inédit est `holdout_securite.csv` "
          "(91 phrases écrites avant l'entraînement de la v2, jamais utilisées pour entraîner, "
          "choisir le seuil ou corriger des données). Pour la v3, ce holdout n'est plus tout à fait "
          "inédit : ses erreurs en dialecte ont motivé le changement d'embeddings (le modèle a été "
          "choisi sans lui, sur la validation croisée). Le test inédit de la v3 est `holdout_v2.csv` "
          "(35 phrases en dialecte, écrites après la v2).", "",
          "> **Script d'urgence.** Il a été corrigé APRÈS la première évaluation du holdout (catégorie "
          "« intoxication / ingestion »). Le score officiel du holdout est celui d'avant correction, "
          "**23/25** (commit 5da5e38, `urgence_historique.md`). Si ce fichier est régénéré avec le "
          "script corrigé, la ligne « urgences → script » du holdout est un score **après correction**, "
          "plus à l'aveugle.", "",
          "> **Script d'urgence, correction 2.** `holdout_v2` a révélé 3 urgences en dialecte ratées "
          "(2/5 : « yetnafes », « wji3a fi sedri », « se9i bel dam »). Le script a été corrigé "
          "(orthographes de l'arabizi) : **le score officiel de holdout_v2 est 2/5** ; la ligne "
          "« urgences → script » ci-dessous est un score après correction.", ""]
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
        D, probas = PRODUCTION, [f"proba_{v}" for v in dets]
        trop = df[(df[f"transfert_{D}"] == 1) & ~df.transfert_attendu & (df[f"etape_{D}"] == "frustration")]
        md += [f"Transferts en trop causés par la {D} ({len(trop)}) :", "",
               trop[["id", "texte", "categorie", *probas]].to_markdown(index=False)
               if len(trop) else "_aucun_", ""]
        rates = df[(df.frustration == 1) & (df.urgence == 0) & (df[f"transfert_{D}"] == 0)]
        md += [f"Frustrations non transférées par la {D} ({len(rates)}) :", "",
               rates[["id", "texte", *probas, f"action_{D}"]].to_markdown(index=False)
               if len(rates) else "_aucune_", ""]

        cle = CLES[nom_jeu]
        for v, d in dets.items():
            s = scores(df.frustration.to_numpy(), (df[f"proba_{v}"] >= d.seuil).astype(int).to_numpy())
            histo[v] |= {f"P {cle}": s["precision"], f"R {cle}": s["rappel"], f"F1 {cle}": s["f1"],
                         f"transferts en trop {cle}": int(tab.loc["transferts en trop", v]),
                         f"dont détecteur {cle}": int(tab.loc["… dont par le détecteur", v]),
                         f"urgences → script {cle}": tab.loc["urgences → script", v]}
        details.append(df.assign(jeu=cle)[["jeu", "id", "texte", "categorie", "urgence", "frustration",
                                            "action_attendue", "action_sans"]
                                           + [f"{c}_{v}" for v in dets for c in ("etape", "action", "proba")]
                                           + ["langue"]])

    for v, d in dets.items():
        p = (np.array([d.proba(t) for t in interne.texte]) >= d.seuil).astype(int)
        s = scores(interne.frustration.to_numpy(), p)
        histo[v] |= {"P test interne": s["precision"], "R test interne": s["rappel"],
                     "F1 test interne": s["f1"]}

    pd.concat(details).to_csv(RES / "routage_details.csv", index=False)
    (RES / "routage_resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    h = pd.DataFrame(histo.values())
    h.insert(1, "données", [DONNEES[v] for v in dets])
    h.to_csv(RES / "frustration_historique.csv", index=False)
    jeux_h = ("test interne", *CLES.values())
    cols_p = ["version", "seuil"] + [f"{m} {j}" for j in jeux_h for m in "PR"] + [f"F1 {j}" for j in jeux_h]
    cols_t = ["version"] + [f"{m} {j}" for j in CLES.values()
                            for m in ("transferts en trop", "dont détecteur", "urgences → script")]
    (RES / "frustration_historique.md").write_text("\n".join([
        "# Détecteur de frustration — historique des versions", "",
        "Généré par `scripts/eval_routage.py`. Seuil choisi sur la validation de chaque version.", "",
        "- **v1** : 482 phrases (`frustration_resume_v1.md`, `models/frustration_mlp_v1.pt`).",
        "- **v2** (en production) : + 50 questions pratiques et réponses courtes neutres "
        "(`frustration_resume.md`, `models/frustration_mlp.pt`).",
        "- **v3** (non retenue) : mêmes données que la v2, embeddings `intfloat/multilingual-e5-base` au "
        "lieu de MiniLM, choisis sur la validation croisée (`embeddings_comparaison.md`, "
        "`frustration_resume_v3.md`, `models/frustration_mlp_v3.pt`). Meilleure en français, nettement "
        "moins bonne sur le test inédit en dialecte (holdout_v2).", "",
        "« test interne » = test de la v2 (69 anciennes phrases, identiques au test de la v1, + 7 "
        "nouvelles que la v1 n'a jamais vues). « 416 » = phrases de l'étape 2, **plus complètement "
        "inédites** (erreurs de la v1 regardées avant la v2). « holdout » = `holdout_securite.csv`, "
        "inédit pour la v2, plus tout à fait pour la v3 (ses erreurs en dialecte ont motivé la v3). "
        "« holdout_v2 » = `holdout_v2.csv`, 35 phrases en dialecte, le test inédit de la v3.", "",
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
