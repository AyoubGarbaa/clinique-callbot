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
    """Tout ce que l'on sait d'un tour de parole du patient.

    quality       : rapport de qualité audio (SNR, durée, saturation…)
    transcription : texte reconnu par Whisper et sa confiance
    decision      : ce que la « porte » (SpeechGate) décide de faire du tour
    """
    quality: QualityReport
    transcription: Transcription | None   # None si l'audio n'a pas été transcrit
    decision: GateDecision

    @property
    def text(self) -> str | None:
        """Texte exploitable par la suite du pipeline (sinon None)."""
        # On ne transmet le texte que si la porte a dit CONTINUER : un texte douteux
        # (à confirmer ou à redemander) ne doit pas partir vers la qualification.
        if self.decision.action == Action.CONTINUE and self.transcription:
            return self.transcription.text
        return None


def process_turn(audio: str | Path | np.ndarray, stt: WhisperSTT, gate: SpeechGate) -> TurnInput:
    """Traite un tour audio complet : chargement → qualité → (Whisper) → décision.

    `audio` peut être un chemin de fichier ou un signal déjà chargé (tableau numpy).
    """
    # Si l'on reçoit déjà un tableau numpy, on l'utilise tel quel ; sinon on lit le fichier.
    y_raw = audio if isinstance(audio, np.ndarray) else load_audio(audio)
    quality = assess(y_raw)              # mesure SNR, durée de parole, saturation…
    early = gate.before_stt(quality)     # audio inexploitable ? → décision immédiate
    if early is not None:  # inutile de payer la latence de Whisper
        return TurnInput(quality, None, early)
    # preprocess = filtre passe-haut + normalisation ; already_preprocessed évite de le refaire.
    tr = stt.transcribe(preprocess(y_raw), already_preprocessed=True)
    return TurnInput(quality, tr, gate.after_stt(quality, tr))
