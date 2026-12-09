"""Étape 3 — Évaluation comparative du STT (WER, confiance, latence, contrôle qualité).

Variantes comparées (cahier des charges : « à comparer, 2 moteurs ») :
    whisper-base            petit modèle (74 M paramètres), rapide
    whisper-small           modèle moyen (244 M), plus précis
    whisper-small sans prompt   pour mesurer l'apport du vocabulaire du catalogue

Conditions : audio propre, puis bruit blanc ajouté à SNR 20 / 10 / 5 / 0 dB.

Sorties :
    results/stt_details.csv   une ligne par (variante, condition, audio)
    results/stt_resume.md     tableaux à copier dans le rapport

Usage :
    python scripts/eval_stt.py                 # tout (~10 min sur CPU)
    python scripts/eval_stt.py --quick         # whisper-base, propre + SNR 10
"""
from __future__ import annotations

import argparse
import csv
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)

from clinibot.audio_quality import add_noise, assess, load_audio, preprocess  # noqa: E402
from clinibot.stt import WhisperSTT  # noqa: E402
from clinibot.wer import corpus_wer, normalize, wer_detail  # noqa: E402

TEST_SET = ROOT / "data" / "audio" / "test_set.csv"
AUDIO_DIRS = {"tts": ROOT / "data" / "audio" / "input" / "tts",
              "voix": ROOT / "data" / "audio" / "input" / "voix"}
RESULTS = ROOT / "results"

VARIANTS = {
    "whisper-base+prompt": dict(model_size="base", use_domain_prompt=True),
    "whisper-small+prompt": dict(model_size="small", use_domain_prompt=True),
    "whisper-small": dict(model_size="small", use_domain_prompt=False),
}
CONDITIONS = {"propre": None, "snr20": 20, "snr10": 10, "snr5": 5, "snr0": 0}


def hard_words_hit(hard: str, hyp: str) -> tuple[int, int]:
    """Combien de mots « difficiles » (noms d'actes / spécialités) sont bien transcrits."""
    words = normalize(hard)
    hyp_words = set(normalize(hyp))
    return sum(w in hyp_words for w in words), len(words)


def main() -> None:
    """Transcrit chaque audio de test dans chaque condition de bruit avec chaque variante de Whisper ; mesure WER et latence."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    variants = {"whisper-base+prompt": VARIANTS["whisper-base+prompt"]} if args.quick else VARIANTS
    conditions = {k: CONDITIONS[k] for k in ("propre", "snr10")} if args.quick else CONDITIONS

    refs = {r["id"]: r for r in csv.DictReader(open(TEST_SET, encoding="utf-8"))}
    audios = [(src, p.stem, p) for src, d in AUDIO_DIRS.items() if d.exists()
              for p in sorted(d.glob("*.wav")) if p.stem in refs]
    if not audios:
        sys.exit("Aucun audio : lancer d'abord scripts/make_test_audios.py")

    rows = []
    for vname, kw in variants.items():
        print(f"\n=== {vname} ===")
        stt = WhisperSTT(**kw)
        for src, aid, path in audios:
            clean = load_audio(path)
            for cname, snr in conditions.items():
                y = clean if snr is None else add_noise(clean, snr, seed=zlib.crc32(aid.encode()))
                q = assess(y)
                tr = stt.transcribe(preprocess(y), already_preprocessed=True)
                d = wer_detail(refs[aid]["texte"], tr.text)
                ok, tot = hard_words_hit(refs[aid]["mots_difficiles"], tr.text)
                rows.append(dict(variante=vname, source=src, condition=cname, id=aid,
                                 reference=refs[aid]["texte"], hypothese=tr.text,
                                 wer=round(d.wer, 3), erreurs=d.substitutions + d.deletions + d.insertions,
                                 n_mots=d.n_ref, mots_diff_ok=ok, mots_diff_tot=tot,
                                 confiance=tr.confidence, snr_estime=q.snr_db,
                                 verdict_qualite=q.verdict, latence_s=tr.latency_s,
                                 duree_audio_s=tr.audio_duration_s))
                print(f"{aid} {cname:7s} WER={d.wer:.2f} conf={tr.confidence:.2f} "
                      f"SNR≈{q.snr_db:5.1f} [{q.verdict}]  {tr.text}")

    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "stt_details.csv", index=False, encoding="utf-8")
    write_summary(df, conditions)


def write_summary(df: pd.DataFrame, conditions: dict) -> None:
    """Écrit results/stt_resume.md : WER par variante et par bruit, confiance, latence, contrôle qualité."""
    lines = ["# Résultats STT (étape 3 / WP2)", "",
             f"{df['id'].nunique()} audios de test × {df['condition'].nunique()} conditions "
             f"× {df['variante'].nunique()} variantes. WER global = Σ erreurs / Σ mots.", ""]

    # 1) WER par variante et condition
    lines += ["## WER global (%) par variante et niveau de bruit", ""]
    piv = {}
    for (v, c), g in df.groupby(["variante", "condition"]):
        piv.setdefault(v, {})[c] = 100 * corpus_wer(list(zip(g["reference"], g["hypothese"])))
    cols = [c for c in conditions if c in df["condition"].unique()]
    lines.append("| Variante | " + " | ".join(cols) + " |")
    lines.append("|---|" + "---|" * len(cols))
    for v, d in piv.items():
        lines.append(f"| {v} | " + " | ".join(f"{d.get(c, float('nan')):.1f}" for c in cols) + " |")

    # 2) mots difficiles, latence, confiance (audio propre)
    lines += ["", "## Audio propre : mots du domaine, confiance, latence", "",
              "| Variante | Mots difficiles corrects | Confiance moyenne | Latence moyenne (s) | Temps réel (latence / durée) |",
              "|---|---|---|---|---|"]
    for v, g in df[df["condition"] == "propre"].groupby("variante"):
        hit = g["mots_diff_ok"].sum() / max(g["mots_diff_tot"].sum(), 1)
        rtf = (g["latence_s"] / g["duree_audio_s"]).mean()
        lines.append(f"| {v} | {100 * hit:.0f} % | {g['confiance'].mean():.2f} | "
                     f"{g['latence_s'].mean():.2f} | {rtf:.2f} |")

    # 3) la confiance prédit-elle les erreurs ?
    lines += ["", "## La confiance prédit-elle les erreurs ?", "",
              "Corrélation de Spearman entre confiance et WER (attendu : négative).", "",
              "| Variante | Spearman ρ(confiance, WER) |", "|---|---|"]
    for v, g in df.groupby("variante"):
        rho = g["confiance"].corr(g["wer"], method="spearman")
        lines.append(f"| {v} | {rho:.2f} |")

    # 4) contrôle qualité
    lines += ["", "## Contrôle qualité audio (avant STT)", "",
              "| Condition | SNR estimé moyen (dB) | ok | dégradé | inexploitable | WER moyen (%) |",
              "|---|---|---|---|---|---|"]
    first = df["variante"].iloc[0]
    for c in cols:
        g = df[(df["condition"] == c) & (df["variante"] == first)]
        vc = g["verdict_qualite"].value_counts()
        lines.append(f"| {c} | {g['snr_estime'].mean():.1f} | {vc.get('ok', 0)} | "
                     f"{vc.get('degrade', 0)} | {vc.get('inexploitable', 0)} | {100 * g['wer'].mean():.1f} |")

    # 5) pires erreurs
    lines += ["", "## Exemples d'erreurs (audio propre)", ""]
    worst = df[(df["condition"] == "propre") & (df["wer"] > 0)].sort_values("wer", ascending=False).head(8)
    for _, r in worst.iterrows():
        lines.append(f"- **{r['variante']} / {r['id']}** (WER {r['wer']:.2f}) — réf. : « {r['reference']} » → "
                     f"« {r['hypothese']} »")
    if worst.empty:
        lines.append("- aucune erreur sur audio propre")

    (RESULTS / "stt_resume.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
