"""Étape 3 (complément) — Banc de latence : Whisper original vs faster-whisper, base vs small.

À lancer sur une machine LIBRE (aucun autre calcul en cours) : la latence dépend du processeur.

Moteurs comparés (mêmes 24 audios, même prompt du domaine, français forcé, beam_size = 5) :
    openai-whisper  base / small   implémentation d'origine (PyTorch, float32)
    faster-whisper  base / small   même modèle, moteur CTranslate2, quantifié en int8
    faster-whisper  small float32  pour isoler l'effet de la quantification int8

Mesures :
    - WER sur audio propre et à SNR 10 dB (bruit blanc, graine fixe) ;
    - latence STT par phrase (moyenne, 90e centile, max) ; 1 transcription d'échauffement exclue ;
    - temps de chargement du modèle (payé une fois au démarrage, pas à chaque tour) ;
    - latence d'un TOUR complet audio → audio = qualité + STT + routage/Bot + TTS,
      additionnée à partir des mesures faites sur les mêmes tours (le pipeline est séquentiel).
      TTS mesuré sans cache (gTTS, en ligne ; pyttsx3, hors ligne) et avec cache.

Dépendances du banc uniquement (pas dans requirements.txt) : pip install torch openai-whisper
Sortie : results/latence_resume.md, results/latence_details.csv
Usage  : python scripts/bench_latence.py
"""
from __future__ import annotations

import csv
import gc
import os
import platform
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)

from clinibot.audio_quality import add_noise, assess, load_audio, preprocess  # noqa: E402
from clinibot.routage import Routeur  # noqa: E402
from clinibot.stt import WhisperSTT, build_domain_prompt  # noqa: E402
from clinibot.tts import synthesize  # noqa: E402
from clinibot.wer import corpus_wer  # noqa: E402

TEST_SET = ROOT / "data" / "audio" / "test_set.csv"
AUDIO = ROOT / "data" / "audio" / "input" / "tts"
RESULTS = ROOT / "results"
TMP_TTS = ROOT / "data" / "audio" / "output" / "bench_tts"   # non versionné
MSG_PAR_DEFAUT = "Très bien, je regarde vos rendez-vous."    # tours sans message (vers_agent)


FILS = 6  # même nombre de fils d'exécution pour les deux moteurs (= cœurs physiques ici)


class OpenAIWhisper:
    """Adaptateur minimal pour l'implémentation d'origine (même interface que WhisperSTT)."""

    def __init__(self, taille: str):
        """Charge Whisper ORIGINAL (openai-whisper, PyTorch) sur CPU, avec le prompt de vocabulaire."""
        import torch
        import whisper
        torch.set_num_threads(FILS)
        self.model = whisper.load_model(taille, device="cpu",
                                        download_root=str(ROOT / "models" / "whisper_openai"))
        self.prompt = build_domain_prompt()

    def texte(self, y: np.ndarray) -> str:
        """Transcrit un signal 16 kHz avec Whisper original (mêmes réglages que faster-whisper)."""
        r = self.model.transcribe(y, language="fr", beam_size=5, initial_prompt=self.prompt,
                                  fp16=False, condition_on_previous_text=False)
        return r["text"].strip()


class FasterWhisper:
    """Adaptateur : faster-whisper (CTranslate2) avec la même interface `texte(y)` que WhisperOriginal."""
    def __init__(self, taille: str, compute_type: str):
        """Charge faster-whisper de taille `taille` avec la quantification `compute_type` (int8…)."""
        self.stt = WhisperSTT(taille, compute_type=compute_type, cpu_threads=FILS)

    def texte(self, y: np.ndarray) -> str:
        """Transcrit un signal déjà prétraité et renvoie seulement le texte."""
        return self.stt.transcribe(y, already_preprocessed=True).text


MOTEURS = [
    ("openai-whisper base (float32)", lambda: OpenAIWhisper("base")),
    ("openai-whisper small (float32)", lambda: OpenAIWhisper("small")),
    ("faster-whisper base (int8)", lambda: FasterWhisper("base", "int8")),
    ("faster-whisper small (int8)", lambda: FasterWhisper("small", "int8")),
    ("faster-whisper small (float32)", lambda: FasterWhisper("small", "float32")),
]


def mesurer_tts(messages: list[str]) -> dict[str, list[float]]:
    """Latence TTS par message, sans cache (chaque moteur), puis avec cache (2e appel)."""
    TMP_TTS.mkdir(parents=True, exist_ok=True)
    out = {"gtts": [], "pyttsx3": [], "cache": []}
    for m in messages:
        for eng in ("gtts", "pyttsx3"):
            t0 = time.perf_counter()
            synthesize(m, engine=eng, out_dir=TMP_TTS, fallback=False, use_cache=False)
            out[eng].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        synthesize(m, engine="gtts", out_dir=TMP_TTS, fallback=False, use_cache=True)
        out["cache"].append(time.perf_counter() - t0)
    return out


def stats(x) -> str:
    """Résumé « moyenne / 90e centile / maximum » d'une liste de latences (secondes)."""
    x = np.asarray(x)
    return f"{x.mean():.2f} / {np.percentile(x, 90):.2f} / {x.max():.2f}"


def main() -> None:
    """Mesure la latence de chaque étape d'un tour (qualité, STT, agent, TTS) pour chaque moteur et écrit results/latence_*."""
    refs = {r["id"]: r["texte"] for r in csv.DictReader(open(TEST_SET, encoding="utf-8"))}
    ids = sorted(p.stem for p in AUDIO.glob("*.wav") if p.stem in refs)
    propres = {i: load_audio(AUDIO / f"{i}.wav") for i in ids}
    bruites = {i: add_noise(y, 10, seed=zlib.crc32(i.encode())) for i, y in propres.items()}
    duree = {i: y.size / 16000 for i, y in propres.items()}

    # Parties du tour qui ne dépendent pas du moteur STT : qualité + routage (sur la référence)
    # Routeur avec le détecteur de frustration (étape 6). Le premier appel charge le modèle
    # d'embeddings (plusieurs secondes, une fois au démarrage) : il est fait AVANT le
    # chronométrage, comme l'échauffement du STT, et son temps est affiché à part.
    t0 = time.perf_counter(); routeur = Routeur(); routeur.router("Bonjour")
    charge_routeur = time.perf_counter() - t0
    print(f"Chargement du routeur (détecteur de frustration compris) : {charge_routeur:.1f} s")
    t_qualite, t_routage, messages = {}, {}, {}
    for i in ids:
        t0 = time.perf_counter(); assess(propres[i]); preprocess(propres[i])
        t_qualite[i] = time.perf_counter() - t0
        t0 = time.perf_counter(); d = routeur.router(refs[i])
        t_routage[i] = time.perf_counter() - t0
        messages[i] = d.message or MSG_PAR_DEFAUT
    print("Mesure du TTS…")
    tts = mesurer_tts([messages[i] for i in ids])
    tts_par_tour = {k: dict(zip(ids, v)) for k, v in tts.items()}

    rows = []
    for nom, fabrique in MOTEURS:
        print(f"\n=== {nom} ===")
        t0 = time.perf_counter(); moteur = fabrique(); charge = time.perf_counter() - t0
        moteur.texte(preprocess(propres[ids[0]]))           # échauffement (exclu)
        for cond, audios in (("propre", propres), ("snr10", bruites)):
            for i in ids:
                y = preprocess(audios[i])
                t0 = time.perf_counter(); hyp = moteur.texte(y); lat = time.perf_counter() - t0
                rows.append(dict(moteur=nom, condition=cond, id=i, reference=refs[i], hypothese=hyp,
                                 latence_stt_s=round(lat, 3), duree_audio_s=round(duree[i], 2),
                                 chargement_s=round(charge, 1)))
                print(f"{cond} {i} {lat:5.2f}s  {hyp}")
        del moteur; gc.collect()

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "latence_details.csv", index=False, encoding="utf-8")

    cpu = platform.processor() or platform.machine()
    L = ["# Banc de latence STT et tour complet audio → audio", "",
         f"Machine : {cpu}, {os.cpu_count()} cœurs logiques, Windows, CPU uniquement, aucun autre calcul en cours ; "
         f"{FILS} fils d'exécution pour chaque moteur.",
         f"{len(ids)} audios de test (durée moyenne {np.mean(list(duree.values())):.1f} s), "
         "prompt du domaine, français forcé, beam_size = 5, 1 transcription d'échauffement exclue.", "",
         "## 1. WER et latence du STT", "",
         "Latences en secondes : moyenne / 90e centile / max. RTF = latence ÷ durée de l'audio.", "",
         "| Moteur | WER propre | WER SNR 10 dB | Latence STT (propre) | RTF moyen | Chargement (1 fois) |",
         "|---|---|---|---|---|---|"]
    for nom, _ in MOTEURS:
        g = df[df["moteur"] == nom]
        p, b = g[g["condition"] == "propre"], g[g["condition"] == "snr10"]
        w_p = 100 * corpus_wer(list(zip(p["reference"], p["hypothese"])))
        w_b = 100 * corpus_wer(list(zip(b["reference"], b["hypothese"])))
        L.append(f"| {nom} | {w_p:.1f} % | {w_b:.1f} % | {stats(p['latence_stt_s'])} | "
                 f"{(p['latence_stt_s'] / p['duree_audio_s']).mean():.2f} | {g['chargement_s'].iloc[0]:.1f} s |")

    L += ["", "## 2. TTS (même réponses que les tours ci-dessous)", "",
          "| TTS | Latence (moyenne / 90e centile / max) |", "|---|---|",
          f"| gTTS sans cache (réseau) | {stats(tts['gtts'])} |",
          f"| pyttsx3 sans cache (hors ligne) | {stats(tts['pyttsx3'])} |",
          f"| cache (phrase déjà synthétisée) | {stats(tts['cache'])} |",
          "", f"Qualité audio + filtrage : {1000 * np.mean(list(t_qualite.values())):.0f} ms ; "
          f"routage + Bot (avec détecteur de frustration) : {1000 * np.mean(list(t_routage.values())):.1f} ms "
          f"par tour ; chargement du routeur, une fois au démarrage et exclu des tours : {charge_routeur:.1f} s.", "",
          "## 3. Tour complet audio → audio (audio propre), objectif < 5 s", "",
          "Tour = qualité + STT + routage/Bot + TTS. Moyenne / 90e centile / max, et % de tours < 5 s.", "",
          "| Moteur STT | avec gTTS (sans cache) | avec pyttsx3 (sans cache) | % < 5 s (gTTS) | % < 5 s (pyttsx3) |",
          "|---|---|---|---|---|"]
    for nom, _ in MOTEURS:
        p = df[(df["moteur"] == nom) & (df["condition"] == "propre")]
        base = np.array([t_qualite[i] + s + t_routage[i] for i, s in zip(p["id"], p["latence_stt_s"])])
        tg = base + np.array([tts_par_tour["gtts"][i] for i in p["id"]])
        tp = base + np.array([tts_par_tour["pyttsx3"][i] for i in p["id"]])
        L.append(f"| {nom} | {stats(tg)} | {stats(tp)} | {100 * (tg < 5).mean():.0f} % | {100 * (tp < 5).mean():.0f} % |")

    (RESULTS / "latence_resume.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
