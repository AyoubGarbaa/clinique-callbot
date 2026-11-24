"""WP2 — Entrée vocale d'un tour de dialogue : audio → (qualité, transcription, décision).

C'est la fonction que le pipeline complet (étapes suivantes) appellera à chaque tour :

    audio brut ──► filtrage ──► mesure qualité ──┬─ inexploitable ──► REDEMANDER / TRANSFÉRER
                                                 └─ ok / dégradé ──► Whisper ──► confiance ──► décision
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clinibot.audio_quality import QualityReport, assess, load_audio, preprocess
from clinibot.speech_gate import Action, GateDecision, SpeechGate
from clinibot.stt import Transcription, WhisperSTT


@dataclass
class TurnInput:
    quality: QualityReport
    transcription: Transcription | None   # None si l'audio n'a pas été transcrit
    decision: GateDecision

    @property
    def text(self) -> str | None:
        """Texte exploitable par la suite du pipeline (sinon None)."""
        if self.decision.action == Action.CONTINUE and self.transcription:
            return self.transcription.text
        return None


def process_turn(audio: str | Path | np.ndarray, stt: WhisperSTT, gate: SpeechGate) -> TurnInput:
    y_raw = audio if isinstance(audio, np.ndarray) else load_audio(audio)
    quality = assess(y_raw)
    early = gate.before_stt(quality)
    if early is not None:  # inutile de payer la latence de Whisper
        return TurnInput(quality, None, early)
    tr = stt.transcribe(preprocess(y_raw), already_preprocessed=True)
    return TurnInput(quality, tr, gate.after_stt(quality, tr))
