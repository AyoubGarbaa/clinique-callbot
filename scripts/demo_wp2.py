"""Étape 3 — Démo d'un tour audio → audio (partie parole seulement).

    python scripts/demo_wp2.py data/audio/input/tts/A02.wav
    python scripts/demo_wp2.py data/audio/input/tts/A02.wav --bruit 5
    python scripts/demo_wp2.py data/audio/input/pieges/silence.wav

Affiche : mesures de qualité → transcription + confiance → décision, puis
synthétise la réponse de l'agent. Tant que le Bot (WP4) et l'agent (WP6)
n'existent pas, la réponse à un tour correct est un simple écho.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)

from clinibot.audio_quality import add_noise, load_audio  # noqa: E402
from clinibot.speech import process_turn  # noqa: E402
from clinibot.speech_gate import SpeechGate  # noqa: E402
from clinibot.stt import WhisperSTT  # noqa: E402
from clinibot.tts import synthesize  # noqa: E402


def main() -> None:
    """Joue un ou plusieurs fichiers audio comme tours successifs (qualité → Whisper → porte) et affiche les décisions."""
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="+", help="un ou plusieurs fichiers = tours successifs")
    ap.add_argument("--bruit", type=float, help="ajoute du bruit blanc à ce SNR (dB)")
    ap.add_argument("--modele", default="small")
    args = ap.parse_args()

    stt = WhisperSTT(args.modele)
    gate = SpeechGate()  # un seul objet pour tout l'appel : il compte les échecs
    for i, path in enumerate(args.audio, 1):
        t0 = time.perf_counter()
        y = load_audio(path)
        if args.bruit is not None:
            y = add_noise(y, args.bruit)
        turn = process_turn(y, stt, gate)
        q, tr, d = turn.quality, turn.transcription, turn.decision
        print(f"\n── Tour {i} : {path}")
        print(f"   Qualité   : {q.verdict.upper()}  SNR≈{q.snr_db} dB, {q.rms_dbfs} dBFS, "
              f"{q.duration_s} s  {q.reasons or ''}")
        if tr:
            print(f"   Whisper   : « {tr.text} »")
            print(f"   Confiance : {tr.confidence:.2f}  (mots incertains : {tr.low_conf_words or 'aucun'})"
                  f"  latence {tr.latency_s} s")
        else:
            print("   Whisper   : non appelé (audio inexploitable)")
        reply = d.message or f"Vous avez demandé : {tr.text}"
        res = synthesize(reply)
        print(f"   Décision  : {d.action.value.upper()}  (échecs consécutifs : {d.failures})")
        print(f"   Agent     : « {reply} »")
        print(f"   Audio     : {res.path.relative_to(ROOT)}  [{res.engine}]")
        print(f"   Latence tour (qualité + STT + TTS) : {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
