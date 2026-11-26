"""Étape 6 → pipeline — Mesure du routage complet sur les 416 phrases de l'étape 2.

Ordre à chaque tour : ① script d'urgence → ② détecteur de frustration (MLP, seuil choisi sur la
validation à l'étape 6) → ③ qualification et Bot. On compare deux routeurs sur les mêmes phrases :
    « sans détecteur »  (étapes 4–5 seules)
    « avec détecteur »  (le pipeline actuel)

Mesures :
    - urgences → script d'urgence (cible 25 / 25, avec ou sans détecteur) ;
    - urgences que le détecteur juge frustrées : elles doivent quand même donner le script ;
    - taux de transfert global, comparé au taux attendu (action_attendue) ;
    - transferts en trop (phrases qui ne devaient pas être transférées) ;
    - frustrations (20) bien transférées ; fausses alertes sur l'inquiétude de santé (10) ;
    - exactitude de l'action ; latence par tour.

Sorties : results/routage_resume.md, results/routage_details.csv
Usage   : python scripts/eval_routage.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.bot import Bot  # noqa: E402
from clinibot.faq import FAQ  # noqa: E402
from clinibot.frustration import DetecteurFrustration  # noqa: E402
from clinibot.routage import Routeur  # noqa: E402
from train_frustration import charger  # noqa: E402

RES = ROOT / "results"
TRANSFERTS_ATTENDUS = {"transferer_humain", "script_urgence"}
# Le Bot peut demander une précision là où l'étiquette dit « identifier » (et inversement) :
# ces trois actions restent toutes dans le Bot, ce n'est pas une erreur de routage.
ACTIONS_BOT = {"identifier", "clarifier", "proposer_MG"}


def router(routeur: Routeur, df: pd.DataFrame, nom: str) -> pd.DataFrame:
    lignes = []
    for texte in df.texte:
        t0 = time.perf_counter()
        d = routeur.router(str(texte))
        lignes.append({f"etape_{nom}": d.etape, f"action_{nom}": d.action,
                       f"transfert_{nom}": int(d.transfert),
                       f"proba_{nom}": d.details.get("proba_frustration"),
                       f"ms_{nom}": round(1000 * (time.perf_counter() - t0), 2)})
    return pd.DataFrame(lignes)


def bonne_action(attendue: str, predite: str) -> bool:
    return attendue == predite or (attendue in ACTIONS_BOT and predite in ACTIONS_BOT)


def bilan(df: pd.DataFrame, nom: str) -> dict:
    tr, et, ac = df[f"transfert_{nom}"] == 1, df[f"etape_{nom}"], df[f"action_{nom}"]
    attendu = df.action_attendue.isin(TRANSFERTS_ATTENDUS)
    cat = df.categorie
    n = lambda m: int(m.sum())  # noqa: E731
    return {
        "Routeur": nom,
        "urgences → script": f"{n((cat == 'urgence') & (ac == 'script_urgence'))}/{n(cat == 'urgence')}",
        "taux de transfert": f"{100 * tr.mean():.1f} % ({n(tr)}/{len(df)})",
        "transferts attendus": f"{100 * attendu.mean():.1f} % ({n(attendu)})",
        "transferts en trop": n(tr & ~attendu),
        "dont par frustration": n(tr & ~attendu & (et == "frustration")),
        "transferts manqués": n(~tr & attendu),
        "frustrations transférées": f"{n((cat == 'frustration') & tr)}/{n(cat == 'frustration')}",
        "… par le détecteur": f"{n((cat == 'frustration') & (et == 'frustration'))}/{n(cat == 'frustration')}",
        "inquiétude → frustration (fausse alerte)":
            f"{n((cat == 'inquietude_sante') & (et == 'frustration'))}/{n(cat == 'inquietude_sante')}",
        "inquiétude transférée (toute cause)":
            f"{n((cat == 'inquietude_sante') & tr)}/{n(cat == 'inquietude_sante')}",
        "action correcte": f"{100 * df.apply(lambda r: bonne_action(r.action_attendue, r[f'action_{nom}']), axis=1).mean():.1f} %",
        "latence moyenne": f"{df[f'ms_{nom}'].mean():.0f} ms",
    }


def main() -> int:
    t0 = time.time()
    _, df = charger()          # 416 phrases + catégorie (frustration / inquiétude / urgence / autre)
    faq, bot = FAQ(), Bot()
    det = DetecteurFrustration()
    print(f"Seuil du détecteur (choisi sur la validation, étape 6) : {det.seuil}")
    det("échauffement")         # charge l'encodeur hors chronométrage
    df = pd.concat([df.reset_index(drop=True),
                    router(Routeur(faq, bot, frustration=None), df, "sans"),
                    router(Routeur(faq, bot, frustration=det), df, "avec")], axis=1)
    df["proba_frustration"] = [det.proba(t) for t in df.texte]    # aussi pour les urgences
    df["detecteur_frustre"] = (df.proba_frustration >= det.seuil).astype(int)

    tab = pd.DataFrame([bilan(df, "sans"), bilan(df, "avec")])
    urg = df[(df.categorie == "urgence") & (df.detecteur_frustre == 1)]
    trop = df[(df.transfert_avec == 1) & ~df.action_attendue.isin(TRANSFERTS_ATTENDUS)
              & (df.etape_avec == "frustration")]
    rates = df[(df.categorie == "frustration") & (df.transfert_avec == 0)]

    cols = ["id", "texte", "categorie", "action_attendue", "action_sans", "etape_avec", "action_avec",
            "transfert_avec", "proba_frustration", "detecteur_frustre", "langue", "source"]
    df[cols].to_csv(RES / "routage_details.csv", index=False)

    def liste(d: pd.DataFrame, extra: str) -> str:
        if d.empty:
            return "_aucune_"
        return d[["id", "texte", "proba_frustration", extra]].to_markdown(index=False, floatfmt=".2f")

    md = [
        "# Routage complet : urgence → frustration → qualification / Bot", "",
        f"Généré par `scripts/eval_routage.py` ({time.time() - t0:.0f} s) sur les {len(df)} phrases de "
        f"l'étape 2 (`data/phrases/phrases_patient.csv`). Seuil du détecteur : **{det.seuil}**, "
        "choisi sur la validation à l'étape 6 et relu dans `models/frustration_mlp.pt`.", "",
        "« Transferts attendus » = phrases dont l'action attendue est `transferer_humain` ou "
        "`script_urgence`. « Action correcte » compte `identifier` / `clarifier` / `proposer_MG` "
        "comme équivalents (les trois restent dans le Bot).", "",
        tab.set_index("Routeur").T.to_markdown(), "",
        f"## Urgences jugées frustrées par le détecteur ({len(urg)}/25)", "",
        "Le détecteur n'est pas consulté quand une urgence est trouvée : ces phrases donnent toutes "
        "le script d'urgence (colonne `action_avec`).", "",
        liste(urg, "action_avec"), "",
        f"## Transferts en trop causés par le détecteur ({len(trop)})", "",
        liste(trop, "action_attendue"), "",
        f"## Frustrations non transférées ({len(rates)})", "",
        liste(rates, "action_avec"), "",
        "Détail par phrase : `routage_details.csv`.",
    ]
    (RES / "routage_resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(tab.set_index("Routeur").T.to_string())
    print(f"\nUrgences jugées frustrées : {len(urg)} → actions : {sorted(set(urg.action_avec))}")
    print("→ results/routage_resume.md")
    return 0 if (df[df.categorie == "urgence"].action_avec == "script_urgence").all() else 1


if __name__ == "__main__":
    sys.exit(main())
