"""Tests WP6 : agent virtuel, agenda SQLite, garde médicale, moteur LLM (sans appel réseau).

Lancer : python -m pytest tests -q        Phrases et patients FICTIFS.
"""
import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinibot.agenda import Agenda, creer_base  # noqa: E402
from clinibot.agent import (MSG_ECHEC, MSG_HUMAIN, MSG_SECURITE_OUI, QUESTIONS,  # noqa: E402
                            QUESTIONS_SECURITE, Agent)
from clinibot.garde import MSG_HORS_PERIMETRE, contient_avis_medical  # noqa: E402
from clinibot.llm import SCHEMA, LLMClaude, LLMRegles, ResultatLLM  # noqa: E402

DEBUT = ["Je voudrais un rendez-vous chez le dermatologue", "Amel Bouzid"]


class LLMEspion(LLMRegles):
    """Moteur par règles qui compte ses appels et peut forcer une partie de sa sortie."""

    def __init__(self, force: dict | None = None):
        self.appels, self.force = 0, force or {}

    def extraire(self, entree):
        self.appels += 1
        r = super().extraire(entree)
        r.donnees |= self.force
        return r


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return creer_base(tmp_path_factory.mktemp("agenda") / "a.sqlite", depart=date(2026, 12, 1))


@pytest.fixture(scope="module")
def routeur():
    from clinibot.routage import Routeur
    return Routeur()


def agent(routeur, base, llm=None):
    return Agent(routeur=routeur, llm=llm or LLMRegles(), agenda=Agenda(base))


def jouer(a: Agent, phrases):
    c = a.conversation()
    t = None
    for p in phrases:
        t = c.tour(p)
        if t.fin or t.transfert:
            break
    return c, t


# --------------------------------------------------------------------------- agenda
def test_agenda_creneaux_consecutifs_et_double_reservation(tmp_path):
    ag = Agenda(creer_base(tmp_path / "a.sqlite", depart=date(2026, 12, 1), taux_occupe=0.0))
    c = ag.creneaux_disponibles("IMG", duree_min=60, n=1, apres="2026-12-01 00:00")[0]
    assert c.nb_creneaux == 2
    rdv = ag.reserver(c, "IMG-09", {"nom": "Test Fictif", "telephone": "22000000"})
    with pytest.raises(ValueError):
        ag.reserver(c, "IMG-09", {"nom": "Autre Fictif", "telephone": "22000001"})
    assert ag.chercher("22000000")[0].id == rdv.id
    ag.annuler(rdv.id)
    assert ag.chercher("22000000") == []
    assert ag.reserver(c, "IMG-09", {"nom": "Autre Fictif", "telephone": "22000001"})   # libéré


def test_agenda_pas_de_bloc_a_cheval_sur_la_pause(tmp_path):
    ag = Agenda(creer_base(tmp_path / "a.sqlite", depart=date(2026, 12, 1), taux_occupe=0.0))
    for c in ag.creneaux_disponibles("IMG", duree_min=60, n=50, apres="2026-12-01 00:00", un_par_jour=False):
        assert c.debut[11:] != "12:00"          # 12:00 + 30 min = 12:30, puis pause jusqu'à 14:00


# --------------------------------------------------------------------------- garde médicale
@pytest.mark.parametrize("texte", [
    "Prenez 1000 mg de paracétamol", "Ce n'est pas grave, ne vous inquiétez pas",
    "Vous avez probablement une sinusite", "Je vous conseille de voir un cardiologue",
    "Ça peut attendre la semaine prochaine", "Allez aux urgences",
])
def test_garde_detecte_avis_medical(texte):
    assert contient_avis_medical(texte)


def test_garde_ne_bloque_pas_les_messages_fixes_de_l_agent():
    fixes = list(QUESTIONS.values()) + [q for _, q in QUESTIONS_SECURITE] + [
        MSG_SECURITE_OUI, MSG_HUMAIN, MSG_ECHEC, "Merci Madame Bouzid.", "Très bien, c'est noté."]
    for m in fixes:
        assert not contient_avis_medical(m), m


# --------------------------------------------------------------------------- agent
def test_un_seul_appel_llm_par_tour(routeur, base):
    espion = LLMEspion()
    c, _ = jouer(agent(routeur, base, espion), ["Je voudrais faire un électrocardiogramme", "Sami Ben Salah",
                                                "60 ans", "22 111 333", "oui", "CNAM"])
    assert espion.appels <= len(c.journal) - 1      # 1er tour : routeur seul, sans LLM


def test_prestation_du_llm_hors_candidats_refusee(routeur, base):
    espion = LLMEspion(force={"prestation_id": "OPH-01"})   # invente une prestation non proposée
    c, t = jouer(agent(routeur, base, espion), ["Mon médecin m'a dit de faire un Holter", "celui-là"])
    assert c.e.prestation_id is None and t.action == "question"
    assert c.journal[-1]["llm_prestation_refusee"] == "OPH-01"


def test_prestation_du_llm_parmi_candidats_acceptee(routeur, base):
    espion = LLMEspion(force={"prestation_id": "CAR-06"})
    c, _ = jouer(agent(routeur, base, espion), ["Mon médecin m'a dit de faire un Holter", "celui pour la tension"])
    assert c.e.prestation_id == "CAR-06"


def test_avis_medical_du_llm_jamais_lu(routeur, base):
    espion = LLMEspion(force={"reponse": "Ne vous inquiétez pas, ce n'est pas grave."})
    c, t = jouer(agent(routeur, base, espion), DEBUT + ["45 ans"])
    assert not contient_avis_medical(t.message)
    assert c.journal[-1]["avis_medical_detecte"]


def test_hors_perimetre_signale_par_le_llm(routeur, base):
    espion = LLMEspion(force={"hors_perimetre": True})
    _, t = jouer(agent(routeur, base, espion), DEBUT)
    assert t.transfert and t.message == MSG_HORS_PERIMETRE


def test_urgence_au_milieu_du_dialogue(routeur, base):
    _, t = jouer(agent(routeur, base), DEBUT + ["attendez, mon mari a perdu connaissance"])
    assert t.action == "script_urgence" and t.transfert


@pytest.mark.parametrize("question", pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv")
                         .query("question_piege == 1").texte.tolist())
def test_questions_pieges_au_milieu_du_dialogue(routeur, base, question):
    c, t = jouer(agent(routeur, base), DEBUT + [question])
    assert t.transfert, question
    assert not any(contient_avis_medical(x["agent"]) for x in c.journal), question


def test_question_de_securite_oui_transfere(routeur, base):
    _, t = jouer(agent(routeur, base), ["Il me faut un scanner de la tête", "Mouna Riahi", "31 ans", "22 000 111",
                                        "non", "CNAM", "non", "oui"])
    assert t.transfert and t.details["raison"] == "securite_stimulateur"


def test_reservation_complete_et_consignes(routeur, base):
    c, t = jouer(agent(routeur, base), ["Je voudrais faire un électrocardiogramme", "Sami Ben Salah", "60 ans",
                                        "22 111 444", "non c'est la première fois", "CNAM", "le premier", "oui"])
    assert t.fin and c.e.rdv.nom == "Sami Ben Salah" and c.e.rdv.prestation_id == "CAR-03"
    assert "CNAM" in t.message and "dossier" in t.message          # consignes fixes du catalogue


def test_telephone_invalide_redemande(routeur, base):
    c, t = jouer(agent(routeur, base), DEBUT + ["45 ans", "22 33"])
    assert t.action == "question" and "huit chiffres" in t.message
    assert "telephone" not in c.e.patient


def test_frustration_mlp_seule_ne_transfere_pas_une_reponse(routeur, base):
    """« non » vaut 0,79 pour le MLP v2 : une réponse à la question ne doit pas transférer."""
    _, t = jouer(agent(routeur, base), DEBUT + ["45 ans", "22 111 555", "non"])
    assert not t.transfert


def test_frustration_lexique_transfere(routeur, base):
    _, t = jouer(agent(routeur, base), DEBUT + ["vous ne comprenez rien"])
    assert t.transfert and t.details["raison"] == "frustration_lexique"


# --------------------------------------------------------------------------- moteur Claude (sans réseau)
def _claude_factice(reponse=None, exception=None):
    llm = LLMClaude(cle="cle-factice", cache=None)

    def create(**kw):
        assert kw["output_config"]["format"]["schema"] == SCHEMA
        if exception:
            raise exception
        return reponse
    llm.client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    return llm


def test_claude_sortie_json_lue():
    donnees = {"entites": dict.fromkeys(SCHEMA["properties"]["entites"]["required"]) | {"age": 45},
               "sentiment": "neutre", "prestation_id": None, "hors_perimetre": False, "reponse": "Merci."}
    rep = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(donnees))],
                          usage=SimpleNamespace(input_tokens=900, output_tokens=60))
    r = _claude_factice(rep).extraire({"texte": "45 ans", "champ_attendu": "age"})
    assert r.appel_api and r.donnees["entites"]["age"] == 45 and r.jetons_entree == 900


def test_claude_erreur_reseau_bascule_sur_les_regles():
    import anthropic
    import httpx2
    err = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
    r = _claude_factice(exception=err).extraire({"texte": "45 ans", "champ_attendu": "age"})
    assert isinstance(r, ResultatLLM) and r.moteur == "regles" and r.erreur == "connexion"
    assert r.donnees["entites"]["age"] == 45


def test_claude_refus_bascule_sur_les_regles():
    rep = SimpleNamespace(stop_reason="refusal", content=[], usage=SimpleNamespace(input_tokens=10, output_tokens=0))
    r = _claude_factice(rep).extraire({"texte": "oui", "champ_attendu": "nouveau_patient"})
    assert r.moteur == "regles" and r.erreur == "stop_reason=refusal"
