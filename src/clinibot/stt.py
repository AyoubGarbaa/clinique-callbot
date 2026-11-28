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
LOW_WORD_PROB = 0.5


def build_domain_prompt(catalogue_dir: Path = CATALOGUE_DIR, max_chars: int = 600) -> str:
    """Construit le prompt de vocabulaire à partir des spécialités du catalogue.

    Whisper limite le prompt à ~224 jetons : on reste court et on met en
    priorité les noms de spécialités, puis les actes techniques les plus
    « difficiles » à l'oral.
    """
    words: list[str] = []
    with open(catalogue_dir / "specialites.csv", encoding="utf-8") as f:
        words += [r["specialite"] for r in csv.DictReader(f)]
    words += ["électrocardiogramme", "échographie cardiaque", "ECG", "IRM", "scanner",
              "mammographie", "bilan sanguin à jeun", "frottis", "audiogramme",
              "fond d'œil", "kinésithérapeute", "CNAM", "ordonnance"]
    prompt = "Appel à la clinique pour un rendez-vous : " + ", ".join(words) + "."
    return prompt[:max_chars]


def max_jetons(duree_s: float) -> int:
    """Borne de jetons pour un audio : 15 jetons / s (≈ 3 fois un débit de parole rapide en
    arabe, où un mot prend 2 à 3 jetons) + 20, dans la limite de Whisper (448 moins le prompt)."""
    return int(min(220, 20 + 15 * max(duree_s, 1.0)))


def couper_boucles(texte: str, min_rep: int = 3, n_max: int = 6) -> str:
    """Retire les boucles de décodage : une suite de 1 à n_max mots répétée au moins min_rep fois
    de suite est ramenée à UNE occurrence (« و تنجم نشوفك و تنجم نشوفك و تنجم نشوفك » →
    « و تنجم نشوفك »). Une répétition double, fréquente à l'oral (« nbe3ed nbe3ed »), est gardée."""
    mots = texte.split()
    i, sortie = 0, []
    while i < len(mots):
        coupe = False
        for n in range(1, n_max + 1):
            bloc = mots[i:i + n]
            if len(bloc) < n:
                break
            k = 1
            while mots[i + k * n:i + (k + 1) * n] == bloc:
                k += 1
            if k >= min_rep:
                sortie += bloc
                i += k * n
                coupe = True
                break
        if not coupe:
            sortie.append(mots[i])
            i += 1
    return " ".join(sortie)


def ajouter_dll_cuda() -> bool:
    """Windows : rend visibles les DLL CUDA installées par pip (nvidia-cublas-cu12,
    nvidia-cudnn-cu12). Sans elles, CTranslate2 ne peut pas utiliser le GPU."""
    import os
    try:
        import nvidia  # paquet d'espace de noms installé par les roues nvidia-*
    except ImportError:
        return False
    trouve = False
    for base in nvidia.__path__:
        for d in Path(base).glob("*/bin"):
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
            trouve = True
    return trouve


@dataclass
class Transcription:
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
        return asdict(self)


class WhisperSTT:
    """Transcripteur Whisper (faster-whisper). Le modèle est chargé une seule fois."""

    def __init__(self, model_size: str = "small", language: str | None = "fr",
                 use_domain_prompt: bool = True, device: str = "cpu",
                 compute_type: str = "int8", beam_size: int = 5, cpu_threads: int = 0,
                 no_repeat_ngram_size: int = 0, vad: bool = True,
                 temperature: float | tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)):
        if device == "cuda":
            ajouter_dll_cuda()
        from faster_whisper import WhisperModel  # import tardif : lourd

        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.vad = vad
        self.temperature = temperature      # défaut : repli de température de Whisper
        self.model_size = model_size
        self.language = language
        self.beam_size = beam_size
        self.prompt = build_domain_prompt() if use_domain_prompt else None
        self.engine = f"faster-whisper-{model_size}" + ("+prompt" if use_domain_prompt else "")
        # cpu_threads = 0 : valeur par défaut de CTranslate2 (4 fils d'exécution)
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type,
                                  cpu_threads=cpu_threads,
                                  download_root=str(ROOT / "models" / "whisper"))

    def transcribe(self, audio: str | Path | np.ndarray, already_preprocessed: bool = False
                   ) -> Transcription:
        y = audio if isinstance(audio, np.ndarray) else load_audio(audio)
        if not already_preprocessed:
            y = preprocess(y)
        t0 = time.perf_counter()
        duree = y.size / TARGET_SR
        segments, info = self.model.transcribe(
            y, language=self.language, beam_size=self.beam_size,
            initial_prompt=self.prompt, word_timestamps=True,
            vad_filter=self.vad,              # coupe les silences (moins d'hallucinations)
            condition_on_previous_text=False,
            # Anti-boucle (extension dialecte) : Whisper se met parfois à répéter la même suite
            # jusqu'à 448 jetons, puis redécode à plus haute température : 30 à 300 s pour un
            # tour de 3 s. On borne la sortie à ce qu'un humain peut dire dans cette durée.
            max_new_tokens=max_jetons(duree),
            no_repeat_ngram_size=self.no_repeat_ngram_size,
            temperature=self.temperature,
        )
        segments = list(segments)  # le décodage est paresseux : on le force ici
        latency = time.perf_counter() - t0

        words = [(w.word.strip(), float(w.probability))
                 for s in segments for w in (s.words or []) if w.word.strip()]
        text = couper_boucles(" ".join(s.text.strip() for s in segments).strip())
        nsp = float(np.mean([s.no_speech_prob for s in segments])) if segments else 1.0
        mean_p = float(np.mean([p for _, p in words])) if words else 0.0
        confidence = mean_p * (1.0 - nsp)

        return Transcription(
            text=text,
            confidence=round(confidence, 3),
            language=info.language,
            language_prob=round(float(info.language_probability), 3),
            no_speech_prob=round(nsp, 3),
            low_conf_words=[w for w, p in words if p < LOW_WORD_PROB],
            words=[(w, round(p, 3)) for w, p in words],
            audio_duration_s=round(y.size / TARGET_SR, 2),
            latency_s=round(latency, 2),
            engine=self.engine,
        )


DERJA_MODELE = ROOT / "models" / "whisper-small-tunisian-derja-ct2"


class STTBilingue:
    """Extension dialecte : français → Whisper de production ; darija → Whisper affiné darija.

    Un seul modèle ne suffit pas (mesuré par scripts/eval_stt_darija.py) : le Whisper de
    production forcé en français invente des phrases françaises sur du darija, et le modèle
    darija est nettement moins bon sur le français. On identifie donc la langue avec le modèle
    de production (une passe d'encodeur, `detect_language`), puis on transcrit avec le bon modèle.
    Règle : « fr » avec une probabilité ≥ SEUIL_FR → production ; sinon (ar, mais aussi fa, ur,
    en… que Whisper donne parfois pour le darija, ou « fr » peu sûr, typique du darija mêlé de
    français) → modèle darija, langue « ar ». SEUIL_FR = 0,90 : nos 24 audios français sont
    tous détectés « fr » à ≥ 0,98 ; le seuil laisse une marge. Il a été fixé à partir du
    français, pas réglé sur le darija.

    Modèle darija : TheBiggyBang/whisper-small-tunisian-derja-ct2 (Apache 2.0), affiné sur
    LinTO (CC BY 4.0). Il écrit le darija en lettres arabes, et garde les mots français en
    lettres latines (« bon la maturité بعيدة ... »). Décodage à température 0 seulement : le repli
    de température de Whisper (redécoder à 0,2 … 1,0 quand la sortie boucle) coûtait deux fois plus
    de temps pour un WER moins bon (LinTO test : 49,2 → 40,8 %, choisi sur ce même test parmi
    5 réglages, scripts/bench_stt_bilingue.py).

    Verrou français (latence) : la détection de langue coûte une passe d'encodeur (~2 s sur CPU,
    autant que la moitié du tour). Après VERROU_FR tours consécutifs détectés français, l'appel
    est « verrouillé » : on transcrit directement avec le modèle de production. Si la confiance
    tombe sous CONF_REVERIF, on refait la détection (et, si ce n'est plus du français, la
    transcription darija) : le modèle de production transcrit le darija avec une confiance
    médiane de 0,38 et ne dépasse 0,85 que sur 2 clips LinTO sur 160. Le darija n'est jamais
    verrouillé (il est déjà le cas lent). L'état est par appel : appeler nouvel_appel().
    """

    SEUIL_FR = 0.90
    VERROU_FR = 2
    CONF_REVERIF = 0.85

    def __init__(self, fr: WhisperSTT | None = None, derja: WhisperSTT | None = None,
                 device: str = "cpu", compute_type: str = "int8", cpu_threads: int = 0):
        kw = dict(device=device, compute_type=compute_type, cpu_threads=cpu_threads)
        self.fr = fr or WhisperSTT("small", language="fr", use_domain_prompt=True, **kw)
        self.derja = derja or WhisperSTT(str(DERJA_MODELE), language="ar",
                                         use_domain_prompt=False, temperature=0.0, **kw)
        self.engine = "bilingue(" + self.fr.engine + " | whisper-small-tunisian-derja)"
        self.nouvel_appel()

    def nouvel_appel(self) -> None:
        self.tours_fr = 0          # tours consécutifs détectés français

    @property
    def verrouille_fr(self) -> bool:
        return self.tours_fr >= self.VERROU_FR

    def langue(self, y: np.ndarray) -> tuple[str, float]:
        lang, p, _ = self.fr.model.detect_language(y)
        return lang, float(p)

    def transcribe(self, audio: str | Path | np.ndarray, already_preprocessed: bool = False
                   ) -> Transcription:
        y = audio if isinstance(audio, np.ndarray) else load_audio(audio)
        if not already_preprocessed:
            y = preprocess(y)
        t0 = time.perf_counter()
        if self.verrouille_fr:
            tr = self.fr.transcribe(y, already_preprocessed=True)
            if tr.confidence >= self.CONF_REVERIF:
                tr.language, tr.language_prob, tr.engine = "fr", 1.0, self.fr.engine + " (verrou fr)"
                return tr
        lang, p = self.langue(y)
        francais = lang == "fr" and p >= self.SEUIL_FR
        self.tours_fr = self.tours_fr + 1 if francais else 0
        if not (francais and self.verrouille_fr and self.tours_fr > self.VERROU_FR):
            stt = self.fr if francais else self.derja
            tr = stt.transcribe(y, already_preprocessed=True)   # sinon : déjà transcrit en français
        else:
            stt = self.fr
        tr.language, tr.language_prob = lang, round(p, 3)
        tr.latency_s = round(time.perf_counter() - t0, 2)
        tr.engine = stt.engine
        return tr
