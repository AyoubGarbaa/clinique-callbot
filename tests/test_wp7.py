"""Tests WP7 : journaux anonymisés et escalade (catégories, fiche pour l'opérateur).

Lancer : python -m pytest tests -q        Patients FICTIFS.
"""
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinibot.agenda import Agenda, creer_base  # noqa: E402
from clinibot.agent import Agent  # noqa: E402
from clinibot.escalade import CATEGORIES, categorie  # noqa: E402
from clinibot.journal import masquer, tranche_age  # noqa: E402
from clinibot.llm import LLMRegles  # noqa: E402


@pytest.mark.parametrize("texte,attendu", [
    ("Je m'appelle Nour Hamdi, j'ai 29 ans, mon numéro est le 55 444 333",
     "Je m'appelle [NOM], j'ai [AGE], mon numéro est le [TEL]"),
    ("+216 29 888 777", "[TEL]"),
    ("ismi Karim Ayari w 3andi 40 sna", "ismi [NOM] w 3andi [AGE]"),
    ("née le 12/03/1980, mail leila@exemple.tn", "née le [DATE], mail [COURRIEL]"),
    ("Il me faut une IRM du genou", "Il me faut une IRM du genou"),
])
def test_masquer(texte, attendu):
    assert masquer(texte) == attendu


def test_masquer_nom_connu_sans_accents_ni_casse():
    assert masquer("LEILA TRABÉLSI", ["Leila Trabelsi"]) == "[NOM]"
    assert masquer("au nom de Leila Trabelsi. Je confirme ?", ["Leila Trabelsi"]) == "au nom de [NOM]. Je confirme ?"


def test_tranche_age():
    assert tranche_age(45) == "40-49" and tranche_age(0) == "0-9" and tranche_age(None) is None


@pytest.mark.parametrize("raison,cat", [
    ("urgence", "urgence"), ("demande", "demande"), ("hors_perimetre_llm", "question_medicale"),
    ("frustration_lexique", "frustration"), ("incompris_age", "ambiguite"), ("audio", "audio_inexploitable"),
    ("securite_grossesse", "securite_acte"), ("age", "faisabilite"), ("rdv_introuvable", "rdv_introuvable"),
    (None, "autre"),
])
def test_categories(raison, cat):
    assert categorie(raison) == cat and cat in CATEGORIES


@pytest.fixture(scope="module")
def agent_journalise(tmp_path_factory):
    d = tmp_path_factory.mktemp("j")
    ag = Agent(llm=LLMRegles(), agenda=Agenda(creer_base(d / "a.sqlite", depart=date(2026, 12, 1)), maintenant=datetime(2026, 11, 30, 18, 0)),
               journaux=d / "journaux")
    return ag, d / "journaux"


def _jouer(ag, phrases):
    c = ag.conversation()
    for p in phrases:
        t = c.tour(p)
        if t.fin or t.transfert:
            break
    return c


def test_journal_sans_donnee_identifiante(agent_journalise):
    ag, dossier = agent_journalise
    c = _jouer(ag, ["Je voudrais faire un électrocardiogramme", "Je m'appelle Sami Ben Salah", "22 111 333",
                    "60 ans", "oui", "CNAM", "le premier", "oui"])
    assert c.issue == "rdv"
    texte = "\n".join(f.read_text(encoding="utf-8") for f in dossier.glob("*.jsonl"))
    lignes = [json.loads(x) for x in texte.splitlines() if c.journal_anonyme.appel_id in x]
    assert not re.search(r"(?i)sami|salah|22 ?111 ?333|22111333", texte)
    assert not any(re.search(r"\b60\b", l.get("patient", "")) for l in lignes)
    fin = [l for l in lignes if l["type"] == "fin"][0]
    assert fin["issue"] == "rdv" and fin["tranche_age"] == "60-69" and fin["prestation"] == "CAR-03"


def test_fiche_de_transfert_en_clair_mais_pas_journalisee(agent_journalise):
    ag, dossier = agent_journalise
    c = _jouer(ag, ["Il me faut un scanner de la tête", "Mouna Riahi", "22 000 111", "31 ans", "non", "CNAM", "oui"])
    f = c.fiche
    assert f.categorie == "securite_acte" and f.priorite == "haute"
    assert f.patient["nom"] == "Mouna Riahi" and "Mouna Riahi" in f.resume()        # pour l'opérateur
    texte = "\n".join(p.read_text(encoding="utf-8") for p in dossier.glob("*.jsonl"))
    assert "Mouna" not in texte and "Riahi" not in texte and "22000111" not in texte


def test_urgence_au_premier_tour_categorisee(agent_journalise):
    ag, _ = agent_journalise
    c = _jouer(ag, ["Vite, mon père ne respire plus"])
    assert c.fiche.categorie == "urgence" and c.fiche.priorite == "immediate"


def test_transfert_externe_audio(agent_journalise):
    ag, _ = agent_journalise
    c = ag.conversation()
    c.tour("Je voudrais un détartrage")
    t = c.transferer("audio", "Je n'arrive pas à vous entendre. Je vous transfère.")
    assert t.transfert and c.fiche.categorie == "audio_inexploitable" and c.issue == "transfert"


# --------------------------------------------------------------------------- appel audio → audio (STT simulé)
import numpy as np  # noqa: E402

from clinibot import appel as module_appel  # noqa: E402
from clinibot.audio_quality import QualityReport  # noqa: E402
from clinibot.stt import Transcription  # noqa: E402


class FauxSTT:
    """Renvoie, dans l'ordre, des (texte, confiance) préparés ; aucun modèle chargé."""

    def __init__(self, sorties):
        self.sorties = list(sorties)

    def transcribe(self, y, already_preprocessed=False):
        texte, conf = self.sorties.pop(0)
        return Transcription(texte, conf, "fr", 1.0, 0.0)


@pytest.fixture
def appel_factice(agent_journalise, monkeypatch):
    monkeypatch.setattr(module_appel, "assess",
                        lambda y: QualityReport(2.0, -20.0, 0.0, 0.8, 25.0, "ok", []))

    def fabriquer(sorties):
        return module_appel.Appel(agent_journalise[0], FauxSTT(sorties), voix=False)
    return fabriquer


SILENCE = np.zeros(16000, dtype="float32")


def test_urgence_douteuse_pas_de_confirmation(appel_factice):
    a = appel_factice([("mon mari ne respire plus", 0.45)])
    r = a.tour_audio(SILENCE)
    assert r.action == "script_urgence" and r.transfert


def test_confirmation_oui_envoie_le_texte_a_l_agent(appel_factice):
    a = appel_factice([("Je voudrais un détartrage", 0.6), ("oui", 0.9)])
    r1 = a.tour_audio(SILENCE)
    assert r1.action == "confirmer_audio" and "détartrage" in r1.message
    r2 = a.tour_audio(SILENCE)
    assert r2.patient == "Je voudrais un détartrage" and a.conv.e.prestation_id == "DEN-02"


def test_reformulation_remplace_la_phrase_douteuse(appel_factice):
    a = appel_factice([("Je voudrais un détartage euh", 0.6), ("Je voudrais faire un électrocardiogramme", 0.95)])
    a.tour_audio(SILENCE)
    r = a.tour_audio(SILENCE)
    assert r.details.get("reformulation") and a.conv.e.prestation_id == "CAR-03"


def test_trois_echecs_audio_transfert(appel_factice):
    a = appel_factice([("", 0.1), ("", 0.2), ("", 0.1)])
    r = [a.tour_audio(SILENCE) for _ in range(3)][-1]
    assert r.transfert and a.conv.fiche.categorie == "audio_inexploitable"


def test_telephone_avec_virgules_de_whisper():
    from clinibot.llm import _telephone
    assert _telephone("Mon numéro est le 22,111,333.") == "22111333"
    assert masquer("Mon numéro est le 22,111,333.") == "Mon numéro est le [TEL]."


def test_telephone_separateurs_avec_espaces():
    from clinibot.llm import _telephone
    assert _telephone("7, 7, 4, 4, 3, 3, 2, 2.") == "77443322"
    assert _telephone("7 - 7 - 4 - 4 - 3 - 3 - 2 - 2") == "77443322"
    assert _telephone("+216 22 33 44 55") == "22334455"
    assert _telephone("7-7-4-4-3-2-2") is None                 # 7 chiffres seulement
    assert _telephone("22 33 44 55, 30 ans") == "22334455"     # l'âge ne colle pas au numéro
    assert masquer("Patient : 7, 7, 4, 4, 3, 3, 2, 2.") == "Patient : [TEL]."


def test_nom_peu_sur_accepte_sans_confirmation(appel_factice):
    """Whisper donne une confiance basse aux noms propres inconnus, même bien écrits."""
    a = appel_factice([("Je voudrais un détartrage", 0.95), ("Ahmed Meliti", 0.55)])
    a.tour_audio(SILENCE)
    r = a.tour_audio(SILENCE)
    assert r.action == "question" and a.conv.e.patient["nom"] == "Ahmed Meliti"


def test_non_suivi_d_une_correction(appel_factice):
    a = appel_factice([("Je voudrais un détartage", 0.6), ("Non, non. Je voudrais un détartrage.", 0.9)])
    assert a.tour_audio(SILENCE).action == "confirmer_audio"
    r = a.tour_audio(SILENCE)
    assert r.details.get("correction") and a.conv.e.prestation_id == "DEN-02"


def test_non_merci_n_est_pas_une_correction(appel_factice):
    a = appel_factice([("Je voudrais un détartage", 0.6), ("non merci beaucoup", 0.9)])
    a.tour_audio(SILENCE)
    assert a.tour_audio(SILENCE).action == "redemander"


def test_chiffres_dictes_en_lettres():
    from clinibot.texte import chiffres_dictes as c
    assert c("huit huit, sept sept, six six, cinq cinq") == "8 8, 7 7, 6 6, 5 5"
    assert c("Quatre-vingt-huit, soixante-dix-sept, soixante-six, cinquante-cinq.") == "88, 77, 66, 55."
    assert c("zéro neuf, soixante et onze, quatre-vingt-dix-neuf") == "0 9, 71, 99"
    assert c("dix-sept dix huit") == "17 18"
    assert c("c'est un numéro") == "c'est un numéro"            # article « un » : pas un chiffre
    assert c("Oui, oui, c'est sang sang.") == "Oui, oui, c'est sang sang."


def test_numero_sans_chiffre_pas_de_confirmation(appel_factice):
    """Démonstrateur : « 88 77 66 55 » dicté, Whisper entend « Oui, oui, c'est, c'est… ». Le faire
    confirmer était inutile (et son « oui » le confirmait) : l'agent redemande le numéro, deux par deux."""
    a = appel_factice([("Je voudrais un détartrage", 0.95), ("Ahmed Meliti", 0.55),
                       ("Oui, oui, c'est, c'est, c'est sang sang.", 0.5)])
    a.tour_audio(SILENCE)
    a.tour_audio(SILENCE)
    r = a.tour_audio(SILENCE)
    assert r.action == "question" and "deux par deux" in r.message
    assert "telephone" not in a.conv.e.patient
