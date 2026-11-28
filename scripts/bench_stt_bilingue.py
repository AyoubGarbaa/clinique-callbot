"""Extension dialecte — coût d'un tour avec le STT bilingue (CPU, référence du rapport).

Compare, tour par tour, le STT de production (Whisper small, français) et STTBilingue
(détection de langue + Whisper de production OU Whisper darija), sur :
    fr      nos 24 audios de test (data/audio/input/tts) ;
    darija  clips LinTO test (data/externe/linto_test, CC BY 4.0) de 2 à 10 s (longueur d'un tour).
Mesure aussi la décision de la porte audio (speech_gate.after_stt : continuer / faire confirmer /
redemander), car la confiance du modèle darija n'a pas la même échelle que celle du modèle français.
Les tours sont groupés en appels de TOURS_PAR_APPEL tours (STTBilingue.nouvel_appel) : à partir du
3e tour français d'un appel, le verrou français saute la détection de langue.

Sorties : results/stt_bilingue_bench.csv, results/stt_bilingue_bench.md
Usage : python scripts/bench_stt_bilingue.py [--par-source 8]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from eval_stt_darija import TARGET_SR, charger_fr, charger_linto  # noqa: E402

from clinibot.audio_quality import assess, preprocess  # noqa: E402
from clinibot.speech_gate import SpeechGate  # noqa: E402
from clinibot.stt import STTBilingue, WhisperSTT  # noqa: E402

RESULTS = ROOT / "results"
TOURS_PAR_APPEL = 6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--par-source", type=int, default=8)
    args = ap.parse_args()

    darija = [c for c in charger_linto(200) if 2.0 <= c["y"].size / TARGET_SR <= 10.0]
    par_source: dict[str, list] = {}
    for c in darija:
        par_source.setdefault(c["source"], []).append(c)
    darija = [c for v in par_source.values() for c in v[: args.par_source]]
    clips = [dict(c, jeu="fr") for c in charger_fr()] + [dict(c, jeu="darija") for c in darija]
    print(f"{len(clips)} tours : {sum(c['jeu'] == 'fr' for c in clips)} fr, {len(darija)} darija")

    prod = WhisperSTT("small", language="fr", use_domain_prompt=True)
    bi = STTBilingue(fr=prod)
    silence = np.zeros(TARGET_SR, dtype="float32")
    prod.transcribe(silence, already_preprocessed=True)
    bi.derja.transcribe(silence, already_preprocessed=True)            # préchauffe

    lignes = []
    for i, c in enumerate(clips):
        if i == 0 or c["jeu"] != clips[i - 1]["jeu"] or sum(x["jeu"] == c["jeu"] for x in clips[:i]) % TOURS_PAR_APPEL == 0:
            bi.nouvel_appel()
        y = preprocess(c["y"])
        q = assess(c["y"])
        d = {"jeu": c["jeu"], "source": c["source"], "id": c["id"], "duree_s": round(y.size / TARGET_SR, 1)}
        for nom, stt in (("prod", prod), ("bilingue", bi)):
            t0 = time.perf_counter()
            tr = stt.transcribe(y, already_preprocessed=True)
            d[f"{nom}_s"] = round(time.perf_counter() - t0, 2)
            d[f"{nom}_conf"] = round(tr.confidence, 2)
            d[f"{nom}_porte"] = SpeechGate().after_stt(q, tr).action.name
            if nom == "bilingue":
                d["verrou"] = "verrou" in tr.engine
                d["langue"], d["p_langue"] = tr.language, tr.language_prob
                d["modele"] = "darija" if "derja" in tr.engine else "prod"
                d["texte"] = tr.text
        lignes.append(d)
        print(f"{d['jeu']:6} {d['duree_s']:4} s  prod {d['prod_s']:5} s  bi {d['bilingue_s']:5} s  "
              f"{d['langue']}→{d['modele']:6} conf {d['bilingue_conf']}  {d['bilingue_porte']}")

    df = pd.DataFrame(lignes)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "stt_bilingue_bench.csv", index=False, encoding="utf-8")

    out = ["# STT bilingue — coût d'un tour (CPU)", "",
           f"{len(df)} tours en appels de {TOURS_PAR_APPEL} ; CPU, int8, `cpu_threads=0` ; durée = transcription seule (sans agent ni TTS).", "",
           "| jeu | n | durée audio méd. | prod méd. (s) | bilingue méd. (s) | bilingue p90 (s) | routé darija | "
           "porte bilingue : CONTINUE / CONFIRM / REPEAT | tours verrouillés fr |",
           "|---|---|---|---|---|---|---|---|---|"]
    for jeu, g in df.groupby("jeu", sort=False):
        portes = g["bilingue_porte"].value_counts()
        out.append(f"| {jeu} | {len(g)} | {g.duree_s.median():.1f} s | {g.prod_s.median():.2f} | "
                   f"{g.bilingue_s.median():.2f} | {g.bilingue_s.quantile(.9):.2f} | "
                   f"{(g.modele == 'darija').sum()}/{len(g)} | "
                   + " / ".join(str(portes.get(k, 0)) for k in ("CONTINUE", "CONFIRM", "REPEAT"))
                   + f" | {g.verrou.sum()}/{len(g)} |")
    fr = df[df.jeu == "fr"]
    out += ["", f"Français, tours verrouillés : médiane {fr[fr.verrou].bilingue_s.median():.2f} s "
            f"(production {fr[fr.verrou].prod_s.median():.2f} s) ; tours avec détection : "
            f"{fr[~fr.verrou].bilingue_s.median():.2f} s (production {fr[~fr.verrou].prod_s.median():.2f} s)."]
    out += ["", "Confiance médiane du modèle darija sur le darija : "
            f"{df[df.jeu == 'darija'].bilingue_conf.median():.2f} "
            f"(production sur le français : {df[df.jeu == 'fr'].prod_conf.median():.2f})."]
    (RESULTS / "stt_bilingue_bench.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
