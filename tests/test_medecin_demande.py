"""Médecin demandé par son nom, réponse TAPÉE à une confirmation audio, départage exact / flou.

Trouvés en essayant le démonstrateur (2026-11-28) : « Je veux une consultation avec Mme. Emel.
Fictif Benali. » (Whisper, pour « Dr Amel Fictif-Ben Ali ») donnait « Consultation mémoire » avec
la neurologue ; un « oui » tapé à « J'ai compris : 37. Est-ce bien cela ? » faisait redemander l'âge.

Lancer : python -m pytest tests -q        Patients FICTIFS.
"""
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinibot import appel as module_appel  # noqa: E402
from clinibot.agenda import Agenda, creer_base  # noqa: E402
from clinibot.agent import Agent  # noqa: E402
from clinibot.audio_quality import QualityReport  # noqa: E402
from clinibot.bot import Bot  # noqa: E402
from clinibot.llm import LLMRegles  # noqa: E402
from clinibot.medecins import sans_medecin, trouver_medecin  # noqa: E402
from clinibot.stt import Transcription  # noqa: E402


@pytest.mark.parametrize("texte,attendu", [
    ("Je veux une consultation avec Mme. Emel. Fictif Benali.", "M01"),     # Whisper
    ("rendez-vous avec le Dr Amel Fictif-Ben Ali", "M01"),
    ("chez le docteur Dridi", "M14"),
    ("chez dr trabelsi demain", "M02"),
    ("avec madame Brahmi", "M23"),
    ("avec M. Zouari", "M19"),
])
def test_trouver_medecin(texte, attendu):
    d = trouver_medecin(texte)
    assert d is not None and d.id == attendu, d


@pytest.mark.parametrize("texte", [
    "je m'appelle Ali Ben Ali",                 # le PATIENT s'appelle Ben Ali
    "je veux voir le docteur pour mon dos",
    "je veux un rdv chez le dentiste",
    "Je voudrais un détartrage",
])
def test_pas_de_medecin(texte):
    assert trouver_medecin(texte) is None


def test_nom_retire_avant_le_bot():
    d = trouver_medecin("Je veux une consultation avec Mme. Emel. Fictif Benali.")
    assert sans_medecin("Je veux une consultation avec Mme. Emel. Fictif Benali.", d) == "je veux une consultation"


def test_consultation_exacte_avant_teleconsultation():
    assert Bot().identifier("Je veux une consultation de médecine générale").prestation_id == "MG-01"


@pytest.fixture
def agent(tmp_path):
    return Agent(llm=LLMRegles(), agenda=Agenda(creer_base(tmp_path / "a.sqlite", depart=date(2026, 12, 1)), maintenant=datetime(2026, 11, 30, 18, 0)))


def _jouer(agent, phrases):
    c = agent.conversation()
    t = None
    for p in phrases:
        t = c.tour(p)
    return c, t


INFOS = ["Ayoub Garba", "22 111 333", "37 ans", "oui", "CNAM"]


def test_rdv_avec_le_medecin_demande(agent):
    c, t = _jouer(agent, ["Je veux une consultation avec Mme. Emel. Fictif Benali."] + INFOS)
    assert c.e.prestation_id == "MG-01"
    assert c.e.creneaux and all(cr.medecin_id == "M01" for cr in c.e.creneaux), t.message
    assert "Amel Fictif-Ben Ali" in t.message


def test_psychologue_pas_psychiatre(agent):
    c, t = _jouer(agent, ["Je voudrais un rendez-vous avec madame Brahmi"])
    assert "psycholog" in agent.catalogue.loc[c.e.prestation_id, "prestation"].lower(), t.message


def test_acte_d_une_autre_specialite_prime(agent):
    # Dr Bouzid est cardiologue ; un détartrage reste un détartrage, chez un dentiste
    c, t = _jouer(agent, ["Je voudrais un détartrage avec le Dr Bouzid"])
    assert c.e.prestation_id == "DEN-02" and c.e.medecin is None and "ne réalise pas" in t.message


def test_sans_medecin_rien_ne_change(agent):
    c, _ = _jouer(agent, ["Je veux une consultation de médecine générale"] + INFOS)
    assert {cr.medecin_id for cr in c.e.creneaux} <= {"M01", "M02"}


# --------------------------------------------------------------------------- réponse tapée à une confirmation audio
class FauxSTT:
    def __init__(self, sorties):
        self.sorties = list(sorties)

    def transcribe(self, y, already_preprocessed=False):
        texte, conf = self.sorties.pop(0)
        return Transcription(texte, conf, "fr", 1.0, 0.0)


@pytest.fixture
def appel(agent, monkeypatch):
    monkeypatch.setattr(module_appel, "assess", lambda y: QualityReport(2.0, -20.0, 0.0, 0.8, 25.0, "ok", []))

    def fabriquer(sorties):
        a = module_appel.Appel(agent, FauxSTT(sorties), voix=False)
        for p in ["Je veux une consultation de médecine générale", "Ayoub Garba", "22 111 333"]:
            a.tour_texte(p)
        return a
    return fabriquer


SILENCE = np.zeros(16000, dtype="float32")


def test_oui_tape_confirme_l_audio(appel):
    a = appel([("37.", 0.5)])
    assert a.tour_audio(SILENCE).action == "confirmer_audio"
    r = a.tour_texte("oui")
    assert a.conv.e.patient.get("age") == 37 and "déjà venu" in r.message, r.message


def test_non_tape_avec_correction(appel):
    a = appel([("37.", 0.5)])
    a.tour_audio(SILENCE)
    a.tour_texte("non, 47")
    assert a.conv.e.patient.get("age") == 47


def test_non_tape_redemande(appel):
    a = appel([("37.", 0.5)])
    a.tour_audio(SILENCE)
    r = a.tour_texte("non")
    assert r.action == "redemander" and "age" not in a.conv.e.patient


def test_texte_tape_remplace_l_audio(appel):
    a = appel([("37.", 0.5)])
    a.tour_audio(SILENCE)
    a.tour_texte("52 ans")
    assert a.conv.e.patient.get("age") == 52
