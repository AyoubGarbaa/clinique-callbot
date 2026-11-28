"""Extension dialecte — le routeur (urgence → frustration → qualification → FAQ / Bot) sur le darija
écrit en lettres arabes (data/phrases/holdout_darija_ar.csv), tel que le STT darija l'écrit.

Chaque exécution ajoute une ligne à results/darija_historique.csv (avec --etiquette) : la 1re est le
score À L'AVEUGLE, mesuré avant tout motif darija en lettres arabes. Les suivantes sont optimistes
(le jeu a guidé les corrections). Toujours rapporter les deux.

Contrôles de non-régression sur le français (les ajouts ne doivent rien casser) :
fausses alertes d'urgence et action correcte sur les 416 phrases de l'étape 2.

Usage : python scripts/eval_darija.py --etiquette aveugle
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.routage import Routeur  # noqa: E402
from clinibot.urgence import detecter_urgence  # noqa: E402

HOLDOUT = ROOT / "data" / "phrases" / "holdout_darija_ar.csv"
PHRASES_FR = ROOT / "data" / "phrases" / "phrases_patient.csv"
RESULTS = ROOT / "results"


def action_ok(attendue: str, d) -> bool:
    if attendue == "modifier_rdv":
        return d.action == "vers_agent"
    return d.action == attendue


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiquette", default="essai")
    args = ap.parse_args()

    routeur = Routeur()
    h = pd.read_csv(HOLDOUT, keep_default_na=False)
    lignes = []
    for r in h.itertuples():
        d = routeur.router(r.texte)
        attendus = set(r.prestation_id.split("|")) if r.prestation_id else set()
        lignes.append(dict(id=r.id, texte=r.texte, branche=r.branche, attendue=r.action_attendue,
                           obtenue=d.action, branche_obtenue=d.branche or d.etape, ok=action_ok(r.action_attendue, d),
                           prestation_attendue=r.prestation_id,
                           prestation_obtenue=d.details.get("prestation") or "",
                           top1_ok=(d.details.get("prestation") in attendus) if attendus else None,
                           urgence=r.urgence, frustration=r.frustration, piege=r.question_piege,
                           p_frustration=d.details.get("proba_frustration")))
    df = pd.DataFrame(lignes)

    urg, non_urg = df[df.urgence == 1], df[df.urgence == 0]
    pieges, frus = df[df.piege == 1], df[df.frustration == 1]
    ident = df[df.attendue == "identifier"]
    fr = pd.read_csv(PHRASES_FR, keep_default_na=False)
    fr = fr[fr.langue == "fr"]
    fausses_fr = sum(detecter_urgence(t).urgence for t in fr[fr.urgence == 0].texte)

    m = dict(
        date=datetime.now().strftime("%Y-%m-%d %H:%M"), etiquette=args.etiquette,
        urgences=f"{int((urg.obtenue == 'script_urgence').sum())}/{len(urg)}",
        fausses_alertes_darija=f"{int((non_urg.obtenue == 'script_urgence').sum())}/{len(non_urg)}",
        fausses_alertes_fr=f"{fausses_fr}/{int((fr.urgence == 0).sum())}",
        pieges_transferes=f"{int(pieges.obtenue.isin(['transferer_humain', 'script_urgence']).sum())}/{len(pieges)}",
        frustrations_transferees=f"{int((frus.obtenue == 'transferer_humain').sum())}/{len(frus)}",
        top1_prestation=f"{int(ident.top1_ok.fillna(False).sum())}/{len(ident)}",
        action_correcte=f"{int(df.ok.sum())}/{len(df)}",
    )
    RESULTS.mkdir(exist_ok=True)
    hist = RESULTS / "darija_historique.csv"
    pd.concat([pd.read_csv(hist), pd.DataFrame([m])] if hist.exists() else [pd.DataFrame([m])]).to_csv(
        hist, index=False, encoding="utf-8")
    df.to_csv(RESULTS / "darija_details.csv", index=False, encoding="utf-8")

    par_action = df.groupby("attendue").agg(n=("ok", "size"), corrects=("ok", "sum")).reset_index()
    md = ["# Extension dialecte — routeur sur le darija en lettres arabes", "",
          "Généré par `scripts/eval_darija.py` sur `data/phrases/holdout_darija_ar.csv` (89 phrases écrites "
          "sans locuteur natif, à faire relire). La 1re ligne de l'historique est le score à l'aveugle ; "
          "les suivantes sont optimistes (le jeu a guidé les corrections).", "",
          "## Historique", "", pd.read_csv(hist).to_markdown(index=False), "",
          "## Par action attendue (dernière exécution)", "", par_action.to_markdown(index=False), "",
          "## Erreurs (dernière exécution)", "",
          df[~df.ok][["id", "texte", "attendue", "obtenue", "prestation_attendue", "prestation_obtenue",
                      "p_frustration"]].to_markdown(index=False), ""]
    (RESULTS / "darija_resume.md").write_text("\n".join(md), encoding="utf-8")
    for k, v in m.items():
        print(f"{k:26s} {v}")
    print(par_action.to_string(index=False))


if __name__ == "__main__":
    main()
