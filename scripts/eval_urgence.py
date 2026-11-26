"""Historique du script d'urgence : version OFFICIELLE (avant correction) vs après correction.

Le holdout (data/phrases/holdout_securite.csv) a révélé 2 urgences ratées (médicaments avalés,
eau de javel bue). On a ajouté toute la catégorie « intoxication / ingestion ». Le holdout ayant
guidé cette correction, son score APRÈS correction n'est plus un score à l'aveugle :
    - score OFFICIEL   = version du commit 5da5e38 (avant correction) : 23/25 sur le holdout ;
    - « après correction » = version actuelle de src/clinibot/urgence.py.

Mesures, pour chaque version :
    - rappel (urgences → script) sur les 416 phrases et sur le holdout ;
    - fausses alertes (phrases NON urgentes qui déclenchent le script) sur tous les jeux sans
      urgence étiquetée : 416, holdout, frustration.csv (532), FAQ (questions + reformulations),
      phrases des audios de test.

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

from clinibot import urgence as apres  # noqa: E402

COMMIT_OFFICIEL = "5da5e38"   # dernier commit AVANT la correction « intoxication / ingestion »
RES, PH = ROOT / "results", ROOT / "data" / "phrases"


def version_officielle():
    """Charge src/clinibot/urgence.py tel qu'il était au commit officiel."""
    code = subprocess.run(["git", "show", f"{COMMIT_OFFICIEL}:src/clinibot/urgence.py"], cwd=ROOT,
                          capture_output=True, check=True).stdout
    chemin = Path(tempfile.mkdtemp()) / "urgence_officielle.py"
    chemin.write_bytes(code)
    spec = importlib.util.spec_from_file_location("urgence_officielle", chemin)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # nécessaire pour @dataclass
    spec.loader.exec_module(mod)
    return mod


def jeux() -> dict[str, pd.DataFrame]:
    """Chaque jeu : colonnes texte, urgence (0/1)."""
    pp = pd.read_csv(PH / "phrases_patient.csv")[["texte", "urgence"]]
    h = pd.read_csv(PH / "holdout_securite.csv")[["texte", "urgence"]]
    fr = pd.read_csv(PH / "frustration.csv").assign(urgence=0)[["texte", "urgence"]]
    faq = pd.concat([pd.read_csv(ROOT / "data" / "faq" / "faq.csv").question,
                     pd.read_csv(ROOT / "data" / "faq" / "faq_test.csv").question])
    audio = pd.read_csv(ROOT / "data" / "audio" / "test_set.csv")
    audio = pd.DataFrame({"texte": audio.texte, "urgence": (audio.branche == "urgence").astype(int)})
    return {"416 phrases (étape 2)": pp, "holdout_securite (91)": h,
            "frustration.csv (532, aucune urgence)": fr,
            "FAQ : questions + reformulations": pd.DataFrame({"texte": faq, "urgence": 0}),
            "audios de test (24)": audio}


def main() -> int:
    versions = {"officielle (avant correction)": version_officielle(), "après correction": apres}
    lignes, nouvelles_alertes, md_rates = [], [], []
    for nom_jeu, df in jeux().items():
        ligne = {"jeu": nom_jeu}
        alertes = {}
        for v, mod in versions.items():
            pred = df.texte.map(lambda t: mod.detecter_urgence(str(t)).urgence)
            u = df.urgence == 1
            if u.any():
                ligne[f"rappel — {v}"] = f"{int((pred & u).sum())}/{int(u.sum())}"
                for t in df.texte[u & ~pred]:
                    md_rates.append((nom_jeu, v, t))
            ligne[f"fausses alertes — {v}"] = f"{int((pred & ~u).sum())}/{int((~u).sum())}"
            alertes[v] = set(df.texte[pred & ~u])
        lignes.append(ligne)
        for t in sorted(alertes["après correction"] - alertes["officielle (avant correction)"]):
            nouvelles_alertes.append((nom_jeu, t, apres.detecter_urgence(t).groupes))

    tab = pd.DataFrame(lignes).fillna("—")
    tab.to_csv(RES / "urgence_historique.csv", index=False)
    md = [
        "# Script d'urgence — historique", "",
        "Généré par `scripts/eval_urgence.py`.", "",
        f"- **Officielle (avant correction)** : `src/clinibot/urgence.py` au commit `{COMMIT_OFFICIEL}`. "
        "**Le score officiel sur le holdout est celui-ci : 23/25.**",
        "- **Après correction** : ajout de toute la catégorie « intoxication / ingestion » (médicaments "
        "en quantité anormale, javel, produits ménagers, poison, piles, overdose… ; FR, dialecte, mixte, "
        "arabe). Le holdout ayant révélé le problème, son score après correction **n'est plus un score "
        "à l'aveugle**.", "",
        tab.to_markdown(index=False), "",
        "## Urgences ratées", "",
        "\n".join(f"- {j} · {v} : « {t} »" for j, v, t in md_rates) or "_aucune_", "",
        f"## Nouvelles fausses alertes dues à la correction ({len(nouvelles_alertes)})", "",
        "\n".join(f"- {j} : « {t} » ({', '.join(g)})" for j, t, g in nouvelles_alertes) or "_aucune_", "",
    ]
    (RES / "urgence_historique.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[6:]))
    return 0 if not nouvelles_alertes else 1


if __name__ == "__main__":
    sys.exit(main())
