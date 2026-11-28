"""Extension dialecte — le STT entend-il le darija tunisien ?

Question : notre Whisper (forcé en français) peut-il transcrire un patient qui parle darija ?
Et un Whisper affiné sur le darija garde-t-il un bon WER sur nos 24 audios français ?

Jeux :
    darija   LinTO Tunisian Arabic (linagora/linto-dataset-audio-ar-tn, CC BY 4.0), split TEST
             officiel seulement (6 sources). Le modèle darija testé a été entraîné sur le split
             TRAIN de LinTO ; ses auteurs déclarent ce test disjoint (enregistrements différents).
             Fichiers dans data/externe/linto_test/ (non versionné).
    français nos 24 audios de test (data/audio/input/tts), audio propre.

Variantes :
    prod-fr        whisper small int8, langue forcée fr, prompt du domaine  (production actuelle)
    small-ar       whisper small int8, langue forcée ar, sans prompt
    derja-ar       TheBiggyBang/whisper-small-tunisian-derja-ct2 (Apache 2.0), langue ar
    derja-fr       même modèle, langue forcée fr, prompt du domaine (pour les audios français)
    bilingue       pipeline retenu (clinibot.stt.STTBilingue) : langue détectée par le modèle de
                   production, « fr » → prod-fr, sinon → derja-ar ; latence = détection + transcription

Identification de la langue : whisper small, detect_language, sur les deux jeux
(peut-on choisir le bon modèle automatiquement ?).

Normalisation darija (celle du modèle, appliquée aux références ET aux hypothèses) :
أ/إ/آ→ا, ى→ي, ة→ه, chiffres arabes → chiffres latins, ponctuation retirée, minuscules latines.

Sorties : results/stt_darija_details.csv, results/stt_darija_resume.md
Usage : python scripts/eval_stt_darija.py [--max-par-source 40]
"""
from __future__ import annotations

import argparse
import io
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.audio_quality import TARGET_SR, load_audio, preprocess  # noqa: E402
from clinibot.stt import STTBilingue, WhisperSTT  # noqa: E402
from clinibot.wer import corpus_wer  # noqa: E402

LINTO = ROOT / "data" / "externe" / "linto_test"
DERJA = ROOT / "models" / "whisper-small-tunisian-derja-ct2"
TEST_FR = ROOT / "data" / "audio" / "test_set.csv"
AUDIO_FR = ROOT / "data" / "audio" / "input" / "tts"
RESULTS = ROOT / "results"
MAX_S = 30.0  # une fenêtre Whisper ; un tour de téléphone est bien plus court

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_TASHKIL = re.compile(r"[ً-ْـ]")  # voyelles brèves et tatwil


def normaliser_darija(t: str) -> str:
    t = _TASHKIL.sub("", t or "")
    t = re.sub("[أإآ]", "ا", t).replace("ى", "ي").replace("ة", "ه").translate(_AR_DIGITS)
    t = re.sub(r"[^\w\s]", " ", t.lower())
    return " ".join(t.split())


def cer(pairs: list[tuple[str, str]]) -> float:
    """CER = distance d'édition sur les caractères (sans espaces) / longueur de la référence."""
    import rapidfuzz.distance.Levenshtein as L
    err = sum(L.distance(r.replace(" ", ""), h.replace(" ", "")) for r, h in pairs)
    n = sum(len(r.replace(" ", "")) for r, _ in pairs)
    return err / n if n else 0.0


def charger_linto(max_par_source: int, graine: int = 42) -> list[dict]:
    clips = []
    for f in sorted(LINTO.glob("*.parquet")):
        rows = pq.read_table(f, columns=["audio_id", "audio", "transcript"]).to_pylist()
        rows = [r for r in rows if (r["transcript"] or "").strip()]
        random.Random(graine).shuffle(rows)
        pris = 0
        for r in rows:
            y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if y.size / sr > MAX_S:
                continue
            if sr != TARGET_SR:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
            clips.append(dict(source=f.stem, id=r["audio_id"], ref=r["transcript"], y=y))
            pris += 1
            if pris >= max_par_source:
                break
    return clips


def charger_fr() -> list[dict]:
    df = pd.read_csv(TEST_FR)
    return [dict(source="clinique_fr", id=r.id, ref=r.texte, y=load_audio(AUDIO_FR / f"{r.id}.wav"))
            for r in df.itertuples()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-par-source", type=int, default=40)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    darija, fr = charger_linto(args.max_par_source), charger_fr()
    print(f"darija : {len(darija)} clips ({sum(c['y'].size for c in darija) / TARGET_SR / 60:.1f} min) ; "
          f"français : {len(fr)} audios")

    variantes = {
        "prod-fr": (dict(model_size="small", language="fr", use_domain_prompt=True), ["darija", "fr"]),
        "small-ar": (dict(model_size="small", language="ar", use_domain_prompt=False), ["darija"]),
        "derja-ar": (dict(model_size=str(DERJA), language="ar", use_domain_prompt=False), ["darija", "fr"]),
        "derja-fr": (dict(model_size=str(DERJA), language="fr", use_domain_prompt=True), ["fr"]),
    }
    jeux = {"darija": darija, "fr": fr}
    lignes = []
    for nom, (kw, sur) in variantes.items():
        ct = "int8" if args.device == "cpu" else "int8_float16"
        stt = WhisperSTT(cpu_threads=6, device=args.device, compute_type=ct, **kw)
        stt.transcribe(fr[0]["y"])  # échauffement, non compté
        for jeu in sur:
            t0 = time.perf_counter()
            for c in jeux[jeu]:
                tr = stt.transcribe(c["y"])
                lignes.append(dict(variante=nom, jeu=jeu, source=c["source"], id=c["id"], ref=c["ref"],
                                   hyp=tr.text, confiance=tr.confidence, latence_s=tr.latency_s,
                                   duree_s=tr.audio_duration_s))
            print(f"{nom:9s} {jeu:7s} {time.perf_counter() - t0:6.0f} s")
        if nom == "prod-fr":  # identification de la langue avec le modèle de production
            for jeu, cs in jeux.items():
                for c in cs:
                    lang, p, _ = stt.model.detect_language(preprocess(c["y"]))
                    lignes.append(dict(variante="langid", jeu=jeu, source=c["source"], id=c["id"],
                                       ref=c["ref"], hyp=lang, confiance=round(float(p), 3)))
        del stt

    # pipeline retenu : identification de la langue, puis le bon modèle (latence = les deux)
    ct = "int8" if args.device == "cpu" else "int8_float16"
    bi = STTBilingue(device=args.device, compute_type=ct, cpu_threads=6)
    bi.transcribe(fr[0]["y"])
    for jeu, cs in jeux.items():
        t0 = time.perf_counter()
        for c in cs:
            tr = bi.transcribe(c["y"])
            lignes.append(dict(variante="bilingue", jeu=jeu, source=c["source"], id=c["id"], ref=c["ref"],
                               hyp=tr.text, confiance=tr.confidence, latence_s=tr.latency_s,
                               duree_s=tr.audio_duration_s, langue=tr.language,
                               hyp_moteur="fr" if tr.engine == bi.fr.engine else "darija"))
        print(f"bilingue  {jeu:7s} {time.perf_counter() - t0:6.0f} s")
    del bi

    df = pd.DataFrame(lignes)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "stt_darija_details.csv", index=False, encoding="utf-8")

    rows = []
    for (v, j), g in df[df.variante != "langid"].groupby(["variante", "jeu"], sort=False):
        if j == "darija":
            pairs = [(normaliser_darija(r), normaliser_darija(h)) for r, h in zip(g.ref, g.hyp)]
        else:
            pairs = list(zip(g.ref, g.hyp))
        rtf = g.latence_s.sum() / g.duree_s.sum()
        rows.append(dict(variante=v, jeu=j, n=len(g), WER=round(100 * corpus_wer(pairs), 1),
                         CER=round(100 * cer([(normaliser_darija(r), normaliser_darija(h)) for r, h in pairs]), 1),
                         confiance_moy=round(g.confiance.mean(), 2), latence_moy_s=round(g.latence_s.mean(), 2),
                         RTF=round(rtf, 2)))
    res = pd.DataFrame(rows)

    par_source = []
    for (v, s), g in df[(df.jeu == "darija") & (df.variante != "langid")].groupby(["variante", "source"]):
        pairs = [(normaliser_darija(r), normaliser_darija(h)) for r, h in zip(g.ref, g.hyp)]
        par_source.append(dict(variante=v, source=s, n=len(g), WER=round(100 * corpus_wer(pairs), 1)))
    ps = pd.DataFrame(par_source).pivot(index="source", columns="variante", values="WER")

    lid = df[df.variante == "langid"]
    lid_rows = [dict(jeu=j, n=len(g), **{f"détecté {k}": int(n) for k, n in g.hyp.value_counts().head(4).items()})
                for j, g in lid.groupby("jeu")]

    bi = df[df.variante == "bilingue"]
    aiguillage = pd.DataFrame([dict(jeu=j, n=len(g), **{"→ modèle fr": int((g.hyp_moteur == "fr").sum()),
                                                         "→ modèle darija": int((g.hyp_moteur != "fr").sum())})
                               for j, g in bi.groupby("jeu")])
    md_aiguillage = ["## Aiguillage du pipeline bilingue", "", aiguillage.to_markdown(index=False), ""]

    exemples = df[(df.jeu == "darija") & df.variante.isin(["prod-fr", "derja-ar"])].pivot_table(
        index=["id", "ref"], columns="variante", values="hyp", aggfunc="first").reset_index().head(6)

    md = [
        "# Extension dialecte — STT sur le darija tunisien",
        "",
        "Généré par `scripts/eval_stt_darija.py`. Darija : LinTO (CC BY 4.0), split **test** officiel, "
        f"clips ≤ {MAX_S:.0f} s, au plus {args.max_par_source} par source (graine 42), sur {args.device}. Le modèle darija a été "
        "entraîné sur le split train de LinTO ; ses auteurs déclarent le test disjoint. Sortie bornée (anti-boucle).",
        "WER darija calculé après la normalisation orthographique du modèle (variantes d'écriture qui ne sont "
        "pas des erreurs de reconnaissance).",
        "",
        "## Résultats",
        "",
        res.to_markdown(index=False),
        "",
        "## WER darija par source",
        "",
        ps.to_markdown(),
        "",
        "## Identification de la langue (whisper small, production)",
        "",
        pd.DataFrame(lid_rows).fillna(0).to_markdown(index=False),
        "",
        *md_aiguillage,
        "## Exemples (darija)",
        "",
        exemples.to_markdown(index=False),
        "",
    ]
    (RESULTS / "stt_darija_resume.md").write_text("\n".join(md), encoding="utf-8")
    print(res.to_string(index=False))
    print(ps.to_string())
    print(pd.DataFrame(lid_rows).fillna(0).to_string(index=False))
    print(aiguillage.to_string(index=False))


if __name__ == "__main__":
    main()
