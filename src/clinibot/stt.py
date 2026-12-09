"""WP2 — Transcription (STT) avec Whisper + score de confiance.

Moteur : faster-whisper (réimplémentation de Whisper d'OpenAI sur CTranslate2,
~4× plus rapide sur CPU, quantification int8, mêmes poids).

Score de confiance (entre 0 et 1), calculé à partir de ce que Whisper renvoie :
    - pour chaque mot, sa probabilité p(mot) (décodage avec word_timestamps) ;
    - pour chaque segment, no_speech_prob = probabilité qu'il n'y ait PAS de parole.
    confiance = moyenne des p(mot) × (1 − no_speech_prob moyen)

Les mots à p < 0.5 sont listés à part : si l'un d'eux est un nom de
spécialité ou d'acte, l'agent peut le faire confirmer.

Biais de domaine (« initial_prompt ») : on donne à Whisper un court texte
contenant le vocabulaire du catalogue (spécialités, actes). Whisper s'en sert
comme contexte précédent, ce qui l'aide à écrire « échographie », « ORL »,
« électrocardiogramme » plutôt que des homophones. L'effet est mesuré dans
scripts/eval_stt.py (avec / sans prompt).
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from clinibot.audio_quality import TARGET_SR, load_audio, preprocess

ROOT = Path(__file__).resolve().parents[2]
CATALOGUE_DIR = ROOT / "data" / "catalogue"
LOW_WORD_PROB = 0.5   # un mot reconnu avec une probabilité < 0,5 est « incertain »


def build_domain_prompt(catalogue_dir: Path = CATALOGUE_DIR, max_chars: int = 600) -> str:
    """Construit le prompt de vocabulaire à partir des spécialités du catalogue.

    Whisper limite le prompt à ~224 jetons : on reste court et on met en
    priorité les noms de spécialités, puis les actes techniques les plus
    « difficiles » à l'oral.
    """
    words: list[str] = []
    with open(catalogue_dir / "specialites.csv", encoding="utf-8") as f:
        # DictReader lit chaque ligne du CSV comme un dict {nom_de_colonne: valeur}.
        words += [r["specialite"] for r in csv.DictReader(f)]
    words += ["électrocardiogramme", "échographie cardiaque", "ECG", "IRM", "scanner",
              "mammographie", "bilan sanguin à jeun", "frottis", "audiogramme",
              "fond d'œil", "kinésithérapeute", "CNAM", "ordonnance"]
    prompt = "Appel à la clinique pour un rendez-vous : " + ", ".join(words) + "."
    return prompt[:max_chars]   # coupe à 600 caractères au plus


@dataclass
class Transcription:
    """Résultat de Whisper pour un tour : texte, confiance et détails mot par mot."""
    text: str
    confidence: float
    language: str
    language_prob: float
    no_speech_prob: float
    low_conf_words: list[str] = field(default_factory=list)
    words: list[tuple[str, float]] = field(default_factory=list)
    audio_duration_s: float = 0.0
    latency_s: float = 0.0
    engine: str = ""

    def to_dict(self) -> dict:
        """Version dictionnaire (pour écrire les résultats en CSV / JSON)."""
        return asdict(self)


class WhisperSTT:
    """Transcripteur Whisper (faster-whisper). Le modèle est chargé une seule fois."""

    def __init__(self, model_size: str = "small", language: str | None = "fr",
                 use_domain_prompt: bool = True, device: str = "cpu",
                 compute_type: str = "int8", beam_size: int = 5, cpu_threads: int = 0):
        """Charge le modèle Whisper (taille « small » par défaut, quantifié en int8 sur CPU)."""
        from faster_whisper import WhisperModel  # import tardif : lourd

        self.model_size = model_size
        self.language = language            # "fr" force le français (pas de détection de langue)
        self.beam_size = beam_size          # recherche en faisceau : 5 hypothèses gardées à chaque pas
        self.prompt = build_domain_prompt() if use_domain_prompt else None
        self.engine = f"faster-whisper-{model_size}" + ("+prompt" if use_domain_prompt else "")
        # cpu_threads = 0 : valeur par défaut de CTranslate2 (4 fils d'exécution)
        # int8 : poids stockés sur 8 bits au lieu de 32 → modèle 4× plus petit et plus rapide sur CPU.
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type,
                                  cpu_threads=cpu_threads,
                                  download_root=str(ROOT / "models" / "whisper"))

    def transcribe(self, audio: str | Path | np.ndarray, already_preprocessed: bool = False
                   ) -> Transcription:
        """Transcrit un audio (chemin ou signal 16 kHz) et calcule le score de confiance."""
        y = audio if isinstance(audio, np.ndarray) else load_audio(audio)
        if not already_preprocessed:
            y = preprocess(y)
        t0 = time.perf_counter()
        segments, info = self.model.transcribe(
            y, language=self.language, beam_size=self.beam_size,
            initial_prompt=self.prompt, word_timestamps=True,   # word_timestamps → probabilité par mot
            vad_filter=True,               # coupe les silences (moins d'hallucinations)
            # Ne pas réutiliser le texte du segment précédent comme contexte : évite qu'une
            # erreur se répète en boucle d'un segment à l'autre.
            condition_on_previous_text=False,
        )
        segments = list(segments)  # le décodage est paresseux : on le force ici
        latency = time.perf_counter() - t0

        # Liste (mot, probabilité) de tous les segments ; les mots vides sont ignorés.
        # Double boucle dans la compréhension : pour chaque segment s, pour chaque mot w de s.
        words = [(w.word.strip(), float(w.probability))
                 for s in segments for w in (s.words or []) if w.word.strip()]
        text = " ".join(s.text.strip() for s in segments).strip()
        # Sans segment (silence), on considère qu'il n'y a pas de parole : nsp = 1, donc confiance = 0.
        nsp = float(np.mean([s.no_speech_prob for s in segments])) if segments else 1.0
        mean_p = float(np.mean([p for _, p in words])) if words else 0.0
        confidence = mean_p * (1.0 - nsp)   # formule expliquée en tête de fichier

        return Transcription(
            text=text,
            confidence=round(confidence, 3),
            language=info.language,
            language_prob=round(float(info.language_probability), 3),
            no_speech_prob=round(nsp, 3),
            low_conf_words=[w for w, p in words if p < LOW_WORD_PROB],
            words=[(w, round(p, 3)) for w, p in words],
            audio_duration_s=round(y.size / TARGET_SR, 2),   # nb d'échantillons / 16 000 = secondes
            latency_s=round(latency, 2),
            engine=self.engine,
        )
