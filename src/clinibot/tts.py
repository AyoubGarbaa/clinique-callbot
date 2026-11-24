"""WP2 — Synthèse vocale (TTS) : la réponse texte de l'agent → fichier audio.

Deux moteurs, interchangeables :
    - gTTS    : voix Google, naturelle, français et arabe ; nécessite Internet.
    - pyttsx3 : voix système (SAPI5 sous Windows, espeak sous Linux), hors ligne,
                moins naturelle — sert de secours si le réseau tombe.

Cache : les réponses fixes de l'agent (« Pouvez-vous répéter ? », script
d'urgence…) reviennent très souvent. On nomme le fichier par un hachage
(moteur + langue + texte) : la 2e fois, aucune synthèse, latence ≈ 0.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "audio" / "output"


@dataclass
class TTSResult:
    path: Path
    engine: str
    cached: bool
    latency_s: float


def _cache_path(text: str, engine: str, lang: str, ext: str, out_dir: Path) -> Path:
    h = hashlib.sha1(f"{engine}|{lang}|{text}".encode("utf-8")).hexdigest()[:12]
    return out_dir / f"{engine}_{lang}_{h}.{ext}"


def _gtts(text: str, lang: str, path: Path) -> None:
    from gtts import gTTS
    gTTS(text=text, lang=lang, tld="fr" if lang == "fr" else "com").save(str(path))


def _pyttsx3(text: str, lang: str, path: Path) -> None:
    import pyttsx3
    eng = pyttsx3.init()
    # chercher une voix de la langue demandée (ex. « Microsoft Hortense » en fr)
    names = {"fr": ("french", "français"), "ar": ("arabic",)}.get(lang, ())
    for v in eng.getProperty("voices"):
        codes = [str(c).lower() for c in (v.languages or [])]
        if any(c.startswith(lang) for c in codes) or any(n in v.name.lower() for n in names):
            eng.setProperty("voice", v.id)
            break
    else:  # sans voix adaptée, la voix par défaut lirait n'importe quoi
        raise RuntimeError(f"aucune voix système pour la langue « {lang} »")
    eng.setProperty("rate", 170)
    eng.save_to_file(text, str(path))
    eng.runAndWait()


_ENGINES = {"gtts": (_gtts, "mp3"), "pyttsx3": (_pyttsx3, "wav")}


def synthesize(text: str, engine: str = "gtts", lang: str = "fr",
               out_dir: Path = OUTPUT_DIR, fallback: bool = True,
               use_cache: bool = True) -> TTSResult:
    """Synthétise `text` et renvoie le chemin du fichier audio.

    Si `fallback` est vrai et que le moteur échoue (ex. pas de réseau pour gTTS),
    on bascule sur l'autre moteur plutôt que de laisser le patient sans réponse.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    order = [engine] + ([e for e in _ENGINES if e != engine] if fallback else [])
    last_err: Exception | None = None
    for name in order:
        fn, ext = _ENGINES[name]
        path = _cache_path(text, name, lang, ext, out_dir)
        if use_cache and path.exists() and path.stat().st_size > 0:
            return TTSResult(path, name, True, 0.0)
        t0 = time.perf_counter()
        try:
            fn(text, lang, path)
            if path.exists() and path.stat().st_size > 0:
                return TTSResult(path, name, False, round(time.perf_counter() - t0, 2))
        except Exception as e:  # réseau, voix absente, etc.
            last_err = e
            path.unlink(missing_ok=True)
    raise RuntimeError(f"Aucun moteur TTS n'a fonctionné : {last_err}")
