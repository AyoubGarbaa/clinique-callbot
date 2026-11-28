"""Historique du script d'urgence : chaque correction comparée à la version d'avant.

Deux tests inédits ont chacun révélé des urgences ratées :
    1. holdout_securite.csv (91) : « avalé toute une boîte de médicaments », « bu de l'eau de
       javel » → correction 1 : toute la catégorie « intoxication / ingestion » (commit 52ea6c1) ;
    2. holdout_v2.csv (35, dialecte) : « mahoush yetnafes » (un seul f), « wji3a fi sedri »,
       « se9i bel dam » → correction 2 : variantes d'orthographe de l'arabizi pour la respiration,
       la douleur thoracique et le saignement (version actuelle).
    3. essai à la VOIX (démo) : « je ne peux pas respirer » n'était pas détecté, ni « je peux pas
       respirer », « j'arrive pas à respirer », « impossible de respirer », « je respire pas » →
       correction 3 : la respiration en français PARLÉ (sans « ne », sans « à »).
Un test qui a guidé une correction n'est plus à l'aveugle après elle. Scores OFFICIELS :
    - holdout_securite : 23/25 (version d'origine, commit 5da5e38) ;
    - holdout_v2       : celui de la correction 1 (commit 52ea6c1), dernière version écrite
                         sans avoir vu ce jeu.

Mesures, pour chaque version : rappel (urgences → script) et fausses alertes (phrases NON
urgentes qui déclenchent le script) sur : 416, holdout_securite, holdout_v2, frustration.csv
(532), FAQ (questions + reformulations), phrases des audios de test. Une correction ne doit
jamais faire baisser le rappel ; ses nouvelles fausses alertes sont listées une à une.

Sorties : results/urgence_historique.{md,csv}
Usage   : python scripts/eval_urgence.py
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot import urgence as actuelle  # noqa: E402

RES, PH = ROOT / "results", ROOT / "data" / "phrases"
# nom de la version → commit (None = fichier actuel)
VERSIONS = {
    "origine (5da5e38)": "5da5e38",
    "correction 1 — intoxication (52ea6c1)": "52ea6c1",
    "correction 2 — orthographes du dialecte (d6a4261)": "d6a4261",
    "correction 3 — français parlé « je peux pas respirer » (93df24e)": "93df24e",
    "correction 4 — darija en lettres arabes (actuelle)": None,
}


def version_au_commit(commit: str):
    """Charge src/clinibot/urgence.py tel qu'il était à ce commit."""
    code = subprocess.run(["git", "show", f"{commit}:src/clinibot/urgence.py"], cwd=ROOT,
                          capture_output=True, check=True).stdout
    chemin = Path(tempfile.mkdtemp()) / f"urgence_{commit}.py"
    chemin.write_bytes(code)
    spec = importlib.util.spec_from_file_location(f"urgence_{commit}", chemin)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # nécessaire pour @dataclass
    spec.loader.exec_module(mod)
    return mod


def jeux() -> dict[str, pd.DataFrame]:
    """Chaque jeu : colonnes texte, urgence (0/1)."""
    pp = pd.read_csv(PH / "phrases_patient.csv")[["texte", "urgence"]]
    h = pd.read_csv(PH / "holdout_securite.csv")[["texte", "urgence"]]
    h2 = pd.read_csv(PH / "holdout_v2.csv")[["texte", "urgence"]]
    fr = pd.read_csv(PH / "frustration.csv").assign(urgence=0)[["texte", "urgence"]]
    faq = pd.concat([pd.read_csv(ROOT / "data" / "faq" / "faq.csv").question,
                     pd.read_csv(ROOT / "data" / "faq" / "faq_test.csv").question])
    audio = pd.read_csv(ROOT / "data" / "audio" / "test_set.csv")
    audio = pd.DataFrame({"texte": audio.texte, "urgence": (audio.branche == "urgence").astype(int)})
    da = pd.read_csv(PH / "holdout_darija_ar.csv")[["texte", "urgence"]]
    return {"416 phrases (étape 2)": pp, "holdout_securite (91)": h, "holdout_v2 (35, dialecte)": h2,
            "frustration.csv (532, aucune urgence)": fr,
            "FAQ : questions + reformulations": pd.DataFrame({"texte": faq, "urgence": 0}),
            "audios de test (24)": audio, "holdout_darija_ar (89, lettres arabes)": da}


def main() -> int:
    mods = {v: (actuelle if c is None else version_au_commit(c)) for v, c in VERSIONS.items()}
    noms = list(mods)
    lignes, rates, nouvelles, baisses = [], [], [], []
    for nom_jeu, df in jeux().items():
        u = df.urgence == 1
        ligne, preds = {"jeu": nom_jeu}, {}
        for v, mod in mods.items():
            pred = df.texte.map(lambda t: mod.detecter_urgence(str(t)).urgence)
            preds[v] = pred
            if u.any():
                ligne[f"rappel — {v}"] = f"{int((pred & u).sum())}/{int(u.sum())}"
                rates += [(nom_jeu, v, t) for t in df.texte[u & ~pred]]
            ligne[f"fausses alertes — {v}"] = f"{int((pred & ~u).sum())}/{int((~u).sum())}"
        lignes.append(ligne)
        for avant, apres in zip(noms, noms[1:]):
            for t in df.texte[preds[apres] & ~preds[avant] & ~u]:
                nouvelles.append((nom_jeu, apres, t, mods[apres].detecter_urgence(t).groupes))
            baisses += [(nom_jeu, apres, t) for t in df.texte[u & preds[avant] & ~preds[apres]]]

    tab = pd.DataFrame(lignes).fillna("—")
    tab.to_csv(RES / "urgence_historique.csv", index=False)
    cols_r = ["jeu"] + [c for c in tab.columns if c.startswith("rappel")]
    cols_f = ["jeu"] + [c for c in tab.columns if c.startswith("fausses")]
    md = [
        "# Script d'urgence — historique", "",
        "Généré par `scripts/eval_urgence.py`.", "",
        "- **Origine** : `src/clinibot/urgence.py` au commit `5da5e38`.",
        "- **Correction 1** (`52ea6c1`) : toute la catégorie « intoxication / ingestion » (médicaments "
        "en quantité anormale, javel, produits ménagers, poison, piles, overdose… ; FR, dialecte, mixte, "
        "arabe), après 2 urgences ratées sur `holdout_securite`.",
        "- **Correction 2** (actuelle) : variantes d'orthographe de l'arabizi (lettres doublées ou non, "
        "voyelles) pour la respiration (« yetnafes », « tnaffes »), la douleur (« wji3a », « wje3 », "
        "« touja3 ») et le saignement (« bel dam », « dam yesil »), après 3 urgences en dialecte ratées "
        "sur `holdout_v2`.",
        "- **Correction 3** (actuelle) : la respiration en français parlé (« je (ne) peux pas / plus "
        "respirer », « j'arrive pas à respirer », « impossible de respirer », « je respire pas »), "
        "après un essai à la voix où « je ne peux pas respirer » n'a pas déclenché le script.",
        "- **Correction 4** (actuelle, extension dialecte) : le darija en lettres arabes, tel que l'écrit le "
        "STT darija (douleur ou serrement de poitrine, « ما يتنفسش », « غاب على روحو », « ما عادش يفيق », "
        "sang qui coule, médicaments avalés en quantité, AVC, convulsions, idées suicidaires, accident, "
        "brûlure, gonflement), après 11 urgences ratées sur 15 dans `holdout_darija_ar`.", "",
        "**Scores officiels (à l'aveugle) : holdout_securite 23/25 (origine) ; holdout_v2 = colonne "
        "« correction 1 » ; holdout_darija_ar = colonne « correction 3 » (4/15).** Après la correction "
        "qu'il a guidée, un holdout n'est plus à l'aveugle.", "",
        "## Rappel (urgences → script)", "",
        tab[cols_r][tab[cols_r[1]] != "—"].to_markdown(index=False), "",
        "## Fausses alertes (phrases non urgentes → script)", "",
        tab[cols_f].to_markdown(index=False), "",
        "## Urgences ratées", "",
        "\n".join(f"- {j} · {v} : « {t} »" for j, v, t in rates) or "_aucune_", "",
        f"## Urgences perdues par une correction ({len(baisses)})", "",
        "\n".join(f"- {j} · {v} : « {t} »" for j, v, t in baisses) or "_aucune_", "",
        f"## Nouvelles fausses alertes dues à une correction ({len(nouvelles)})", "",
        "\n".join(f"- {j} · {v} : « {t} » ({', '.join(g)})" for j, v, t, g in nouvelles) or "_aucune_", "",
    ]
    (RES / "urgence_historique.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[10:]))
    return 0 if not (nouvelles or baisses) else 1


if __name__ == "__main__":
    sys.exit(main())
