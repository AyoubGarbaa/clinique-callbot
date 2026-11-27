"""Tests WP2 : WER, qualité audio, politique confirmer / redemander / transférer.

Ces tests n'ont pas besoin de Whisper ni d'Internet (signaux synthétiques).
Lancer : python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinibot.audio_quality import TARGET_SR, add_noise, assess, estimate_snr, preprocess  # noqa: E402
from clinibot.speech_gate import Action, SpeechGate  # noqa: E402
from clinibot.stt import Transcription  # noqa: E402
from clinibot.wer import corpus_wer, wer, wer_detail  # noqa: E402


# ----------------------------------------------------------------- WER
def test_wer_identique_et_normalisation():
    assert wer("Bonjour, je veux un ECG.", "bonjour je veux un ecg") == 0.0
    assert wer("prendre rendez-vous", "prendre rendez vous") == 0.0


def test_wer_compte_s_d_i():
    d = wer_detail("je veux une échographie cardiaque", "je veux la échographie")
    assert (d.substitutions, d.deletions, d.insertions) == (1, 1, 0)
    assert d.wer == pytest.approx(2 / 5)
    assert wer("un deux", "un deux trois") == pytest.approx(0.5)


def test_wer_accents_comptent():
    assert wer("écho", "echo") == 1.0


def test_wer_corpus_pondere_par_mots():
    assert corpus_wer([("a b c d", "a b c d"), ("e", "x")]) == pytest.approx(1 / 5)


def test_wer_identique_a_jiwer():
    jiwer = pytest.importorskip("jiwer")
    ref, hyp = "je voudrais un bilan sanguin à jeun", "je voudrai un bilan sanguin a jeun demain"
    assert wer(ref, hyp) == pytest.approx(jiwer.wer(ref, hyp))


# ------------------------------------------------------- qualité audio
def _voix(seconds=2.0):
    """Signal « type parole » : sinusoïdes modulées en syllabes (4 Hz) + pauses."""
    t = np.arange(int(seconds * TARGET_SR)) / TARGET_SR
    env = np.clip(np.sin(2 * np.pi * 2 * t), 0, None) ** 2
    y = env * (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 660 * t))
    y = np.concatenate([np.zeros(TARGET_SR // 2), y, np.zeros(TARGET_SR // 2)])
    return (0.3 * y / np.abs(y).max()).astype(np.float32)


def test_snr_decroit_avec_le_bruit():
    y = _voix()
    snrs = [estimate_snr(preprocess(add_noise(y, s, seed=1))) for s in (30, 15, 5, 0)]
    assert snrs == sorted(snrs, reverse=True)
    assert abs(snrs[1] - 15) < 8  # estimation sans référence : ordre de grandeur correct


def test_verdicts_qualite():
    y = _voix()
    assert assess(add_noise(y, 30, seed=1)).verdict == "ok"
    assert assess(add_noise(y, 10, seed=1)).verdict == "degrade"
    assert assess(add_noise(y, -5, seed=1)).verdict == "inexploitable"
    assert assess(np.zeros(TARGET_SR, dtype=np.float32)).verdict == "inexploitable"
    assert assess(y[:1000]).verdict == "inexploitable"  # trop court


def test_saturation_detectee():
    y = np.clip(_voix() * 10, -1, 1)
    r = assess(y)
    assert r.clipping_ratio > 0.01 and any("saturation" in m for m in r.reasons)


# --------------------------------------------- confirmer / redemander / transférer
def _q(verdict):
    from clinibot.audio_quality import QualityReport
    return QualityReport(2.0, -20.0, 0.0, 0.5, 30.0 if verdict == "ok" else 8.0, verdict,
                         [] if verdict == "ok" else ["bruit"])


def _tr(text="je veux un ECG", conf=0.9, low=()):
    return Transcription(text=text, confidence=conf, language="fr", language_prob=1.0,
                         no_speech_prob=0.0, low_conf_words=list(low))


def test_tour_correct_continue():
    g = SpeechGate()
    assert g.after_stt(_q("ok"), _tr()).action == Action.CONTINUE


def test_echelle_confirmer_redemander_transferer():
    g = SpeechGate()
    d1 = g.after_stt(_q("degrade"), _tr(conf=0.6))
    assert d1.action == Action.CONFIRM and "je veux un ECG" in d1.message
    assert g.reject_confirmation().action == Action.REPEAT
    assert g.after_stt(_q("degrade"), _tr(conf=0.6)).action == Action.TRANSFER


def test_inexploitable_redemande_sans_stt():
    g = SpeechGate()
    assert g.before_stt(_q("inexploitable")).action == Action.REPEAT
    assert g.before_stt(_q("ok")) is None


def test_bon_tour_remet_le_compteur_a_zero():
    g = SpeechGate()
    g.after_stt(_q("ok"), _tr(text="", conf=0.0))
    g.after_stt(_q("ok"), _tr())
    assert g.failures == 0
    assert g.after_stt(_q("degrade"), _tr(conf=0.6)).action == Action.CONFIRM



def test_confiance_basse_mais_texte_lisible_fait_confirmer():
    """0,38 sur une phrase juste (essai à la voix) : on fait confirmer, on ne redemande pas tout."""
    from clinibot.speech_gate import SpeechGate
    from clinibot.stt import Transcription
    g = SpeechGate()
    d = g.after_stt(_q("ok"), Transcription("Je voudrais un détartrage", 0.38, "fr", 1.0, 0.0))
    assert d.action == Action.CONFIRM and "détartrage" in d.message
    g = SpeechGate()
    assert g.after_stt(_q("ok"), Transcription("euh", 0.10, "fr", 1.0, 0.0)).action == Action.REPEAT
    g = SpeechGate()
    assert g.after_stt(_q("ok"), Transcription("", 0.0, "fr", 1.0, 0.0)).action == Action.REPEAT
