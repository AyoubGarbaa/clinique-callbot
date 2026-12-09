"""WP2 — Filtrage et mesure de la qualité audio AVANT transcription.

Idée : on ne lance pas Whisper sur un audio inexploitable. On mesure d'abord
quelques indicateurs simples et explicables, puis on rend un verdict :

    ok            → on transcrit normalement
    degrade       → on transcrit, mais on fera CONFIRMER le patient
    inexploitable → on ne transcrit pas, on demande de RÉPÉTER

Indicateurs :
    - durée (s)
    - niveau RMS (dBFS)          : audio trop faible ?
    - taux d'écrêtage            : micro saturé ?
    - taux de parole             : part des trames actives (sinon : silence)
    - SNR estimé (dB)            : rapport signal / bruit

Estimation du SNR sans référence propre (on n'a que l'enregistrement) :
on découpe en trames de 25 ms, on calcule l'énergie de chaque trame,
on prend le 10e centile comme « bruit de fond » (moments sans parole) et
le 90e centile comme « parole + bruit ». SNR = 10·log10((P_parole − P_bruit) / P_bruit).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

TARGET_SR = 16_000  # Whisper travaille en 16 kHz mono

# Seuils (réglés à partir de la courbe WER = f(SNR), cf. scripts/eval_stt.py)
SNR_DEGRADE_DB = 15.0       # en dessous : audio dégradé → confirmation
SNR_INEXPLOITABLE_DB = 8.0  # en dessous : inexploitable → redemander
# (8 dB : à SNR estimé ≈ 6,6 dB le WER dépasse 45 % pour tous les modèles,
#  à ≈ 11,6 dB whisper-small+prompt reste à 19,5 % → results/stt_resume.md)
MIN_DURATION_S = 0.4        # moins de 0,4 s : trop court pour contenir une demande
MIN_SPEECH_RATIO = 0.05     # moins de 5 % de trames actives : silence
MIN_RMS_DBFS = -50.0        # niveau moyen sous −50 dBFS : quasi inaudible
MAX_CLIPPING_RATIO = 0.01   # plus de 1 % d'échantillons saturés : micro trop fort
SNR_CAP_DB = 60.0           # audio de synthèse « parfait » : on plafonne

try:  # librosa est l'outil suggéré par le cahier des charges ; repli numpy sinon
    import librosa  # noqa: F401
    _HAS_LIBROSA = True
except Exception:  # pragma: no cover - dépend de l'environnement
    _HAS_LIBROSA = False


# --------------------------------------------------------------------------- #
# Chargement + filtrage
# --------------------------------------------------------------------------- #
def load_audio(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """Lit un fichier (wav, flac, mp3, ogg), le passe en mono float32 à `sr` Hz."""
    # always_2d=True : forme (échantillons, canaux) même pour un fichier mono.
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)  # stéréo → mono
    if file_sr != sr:
        # Rééchantillonnage par un rapport entier : 44 100 → 16 000 Hz donne up/down = 160/441
        # après division par le PGCD (gcd). resample_poly filtre aussi pour éviter le repliement.
        g = np.gcd(int(file_sr), int(sr))
        y = resample_poly(y, sr // g, file_sr // g).astype(np.float32)
    return y


def preprocess(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Filtrage léger appliqué avant la mesure et la transcription.

    1. suppression de la composante continue (DC offset) ;
    2. passe-haut Butterworth 80 Hz (ronflement secteur, souffle, chocs micro) —
       la voix humaine utile commence vers 100 Hz ;
    3. normalisation du pic à −1 dBFS (volume homogène pour Whisper).
    """
    if y.size == 0:
        return y
    y = y - np.mean(y)   # 1. on centre le signal autour de 0
    if y.size > 30:  # sosfiltfilt exige un minimum d'échantillons
        # Filtre d'ordre 4 sous forme « sos » (sections du 2e ordre, numériquement stable).
        sos = butter(4, 80, btype="highpass", fs=sr, output="sos")
        # filtfilt filtre dans les deux sens : aucun décalage temporel de la voix.
        y = sosfiltfilt(sos, y)
    peak = np.max(np.abs(y))
    if peak > 1e-6:   # évite une division par ~0 sur un silence total
        # 10 ** (-1/20) ≈ 0,891 : l'amplitude qui correspond à −1 dBFS.
        y = y * (10 ** (-1 / 20) / peak)
    return y.astype(np.float32)


# --------------------------------------------------------------------------- #
# Indicateurs
# --------------------------------------------------------------------------- #
def frame_power(y: np.ndarray, sr: int = TARGET_SR,
                frame_ms: float = 25, hop_ms: float = 10) -> np.ndarray:
    """Puissance moyenne (RMS²) de chaque trame."""
    # n = taille d'une trame en échantillons (25 ms → 400), hop = pas entre deux trames (10 ms → 160).
    n, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if y.size < n:
        # Signal plus court qu'une trame : une seule « trame » = tout le signal.
        return np.array([np.mean(y ** 2)]) if y.size else np.zeros(1)
    if _HAS_LIBROSA:
        import librosa
        rms = librosa.feature.rms(y=y, frame_length=n, hop_length=hop, center=False)[0]
        return rms.astype(np.float64) ** 2
    # Repli numpy : sliding_window_view crée toutes les fenêtres de n échantillons SANS copie,
    # [::hop] n'en garde qu'une tous les `hop` échantillons.
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::hop]
    return np.mean(frames.astype(np.float64) ** 2, axis=1)


def estimate_snr(y: np.ndarray, sr: int = TARGET_SR) -> float:
    """SNR estimé en dB (méthode des centiles, voir docstring du module)."""
    p = frame_power(y, sr)
    noise = np.percentile(p, 10)    # trames les plus calmes ≈ bruit de fond
    speech = np.percentile(p, 90)   # trames les plus fortes ≈ parole + bruit
    eps = 1e-12                     # évite log(0) et la division par zéro
    snr = 10 * np.log10(max(speech - noise, eps) / max(noise, eps))
    # np.clip borne le résultat dans [−20, 60] dB.
    return float(np.clip(snr, -20.0, SNR_CAP_DB))


def speech_ratio(y: np.ndarray, sr: int = TARGET_SR, rel_db: float = -35.0) -> float:
    """Part des trames dont l'énergie est à moins de |rel_db| dB du maximum."""
    p = frame_power(y, sr)
    if p.max() <= 0:
        return 0.0
    # Énergie de chaque trame relative à la plus forte, en dB (0 dB = la trame la plus forte).
    db = 10 * np.log10(p / p.max() + 1e-12)
    # (db > rel_db) est un tableau de booléens ; sa moyenne = proportion de True.
    return float(np.mean(db > rel_db))


@dataclass
class QualityReport:
    """Indicateurs mesurés sur un audio et verdict final."""
    duration_s: float
    rms_dbfs: float
    clipping_ratio: float
    speech_ratio: float
    snr_db: float
    verdict: str                      # "ok" | "degrade" | "inexploitable"
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Version dictionnaire (pour les CSV de résultats)."""
        return asdict(self)


def assess(y_raw: np.ndarray, sr: int = TARGET_SR) -> QualityReport:
    """Mesure la qualité d'un signal BRUT (avant normalisation, pour voir le vrai niveau)."""
    duration = y_raw.size / sr
    # RMS = racine de la moyenne des carrés (niveau moyen) ; 20·log10 le convertit en dBFS.
    rms = float(np.sqrt(np.mean(y_raw ** 2))) if y_raw.size else 0.0
    rms_dbfs = float(20 * np.log10(rms + 1e-12))
    # Écrêtage : proportion d'échantillons collés au maximum (|y| ≈ 1).
    clipping = float(np.mean(np.abs(y_raw) >= 0.999)) if y_raw.size else 0.0
    # le filtrage passe-haut retire le bourdonnement avant estimation du SNR
    y_f = preprocess(y_raw, sr) if y_raw.size else y_raw
    ratio = speech_ratio(y_f, sr) if y_raw.size else 0.0
    snr = estimate_snr(y_f, sr) if y_raw.size else -20.0

    # hard = problèmes bloquants (→ inexploitable), soft = problèmes gênants (→ dégradé).
    hard, soft = [], []
    if duration < MIN_DURATION_S:
        hard.append(f"trop court ({duration:.2f} s)")
    if rms_dbfs < MIN_RMS_DBFS:
        hard.append(f"niveau trop faible ({rms_dbfs:.0f} dBFS)")
    if ratio < MIN_SPEECH_RATIO:
        hard.append("pas de parole détectée")
    if snr < SNR_INEXPLOITABLE_DB:
        hard.append(f"bruit trop fort (SNR {snr:.1f} dB)")
    elif snr < SNR_DEGRADE_DB:
        soft.append(f"bruit de fond (SNR {snr:.1f} dB)")
    if clipping > MAX_CLIPPING_RATIO:
        soft.append(f"saturation ({clipping:.1%} d'échantillons écrêtés)")

    # Un seul problème bloquant suffit pour « inexploitable ».
    verdict = "inexploitable" if hard else ("degrade" if soft else "ok")
    return QualityReport(round(duration, 2), round(rms_dbfs, 1), round(clipping, 4),
                         round(ratio, 3), round(snr, 1), verdict, hard + soft)


def add_noise(y: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Ajoute un bruit blanc gaussien pour obtenir un SNR cible (mesuré sur la parole).

    Sert à fabriquer des audios de test dégradés de manière contrôlée.
    """
    rng = np.random.default_rng(seed)   # graine fixe : le même bruit à chaque exécution
    p = frame_power(y)
    # On ne garde que les trames « actives » (> 10 % du maximum) pour mesurer la puissance de la PAROLE.
    active = p[p > 0.1 * p.max()] if p.max() > 0 else p
    p_speech = float(np.mean(active))
    # SNR = 10·log10(Ps/Pn)  ⇒  Pn = Ps / 10^(SNR/10)
    p_noise = p_speech / (10 ** (snr_db / 10))
    # Bruit gaussien d'écart-type √Pn (la variance d'un bruit blanc centré = sa puissance).
    noisy = y + rng.normal(0, np.sqrt(p_noise), y.shape)
    return np.clip(noisy, -1.0, 1.0).astype(np.float32)
