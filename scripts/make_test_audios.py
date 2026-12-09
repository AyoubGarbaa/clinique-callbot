"""Étape 3 — Génère les audios de test (≥ 20) à partir de data/audio/test_set.csv.

Pour chaque phrase de référence :
    data/audio/input/tts/<id>.wav   voix de synthèse (gTTS), 16 kHz mono

Deux accents gTTS sont alternés (fr-FR, fr-CA) pour varier un peu les voix.
Les versions bruitées (SNR 20 / 10 / 5 / 0 dB) ne sont PAS stockées : elles sont
recréées à l'identique (graine fixe) par scripts/eval_stt.py.

On ajoute 2 fichiers « pièges » pour tester le contrôle qualité :
    data/audio/input/pieges/silence.wav      2 s de souffle quasi muet
    data/audio/input/pieges/trop_court.wav   0,2 s de parole

Voix humaines : déposer des enregistrements dans data/audio/input/voix/<id>.wav
(même id que test_set.csv) ; eval_stt.py les évaluera aussi.

Usage : python scripts/make_test_audios.py
"""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)

from clinibot.audio_quality import TARGET_SR, load_audio  # noqa: E402

TEST_SET = ROOT / "data" / "audio" / "test_set.csv"
OUT_TTS = ROOT / "data" / "audio" / "input" / "tts"
OUT_TRAPS = ROOT / "data" / "audio" / "input" / "pieges"


def main() -> None:
    """Synthétise les phrases de test_set.csv (gTTS → WAV 16 kHz) et crée les deux audios pièges (silence, trop court)."""
    from gtts import gTTS

    OUT_TTS.mkdir(parents=True, exist_ok=True)
    OUT_TRAPS.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(TEST_SET, encoding="utf-8")))
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in enumerate(rows):
            dst = OUT_TTS / f"{r['id']}.wav"
            if dst.exists():
                continue
            mp3 = Path(tmp) / f"{r['id']}.mp3"
            gTTS(r["texte"], lang="fr", tld="fr" if i % 2 == 0 else "ca").save(str(mp3))
            sf.write(dst, load_audio(mp3), TARGET_SR, subtype="PCM_16")
            print("✓", dst.relative_to(ROOT))

    rng = np.random.default_rng(42)
    sf.write(OUT_TRAPS / "silence.wav",
             rng.normal(0, 1e-4, 2 * TARGET_SR).astype(np.float32), TARGET_SR, subtype="PCM_16")
    y = load_audio(OUT_TTS / f"{rows[0]['id']}.wav")
    start = int(np.argmax(np.abs(y) > 0.05))
    sf.write(OUT_TRAPS / "trop_court.wav", y[start:start + int(0.2 * TARGET_SR)],
             TARGET_SR, subtype="PCM_16")
    print(f"{len(rows)} audios de test + 2 pièges prêts.")


if __name__ == "__main__":
    main()
