"""Tests WP6 : agent virtuel, agenda SQLite, garde médicale, moteur LLM (sans appel réseau).

Lancer : python -m pytest tests -q        Phrases et patients FICTIFS.
"""
import json
from datetime import datetime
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
    """Faux LLM (règles + sortie forcée) qui compte ses appels. L'agent étant hybride, il n'est
    appelé que si les règles n'ont PAS compris le tour."""
    nom = "espion"

    def __init__(self, force: dict | None = None):
        self.appels, self.force = 0, force or {}

    def extraire(self, entree):
        self.appels += 1
        r = super().extraire(entree)
        r.donnees |= self.force
        r.moteur, r.appel_api = "espion", True
        return r


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return creer_base(tmp_path_factory.mktemp("agenda") / "a.sqlite", depart=date(2026, 12, 1))


@pytest.fixture(scope="module")
def routeur():
    from clinibot.routage import Routeur
    return Routeur()


def agent(routeur, base, llm=None):
    return Agent(routeur=routeur, llm=llm or LLMRegles(), agenda=Agenda(base, maintenant=datetime(2026, 11, 30, 18, 0)))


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
    ag = Agenda(creer_base(tmp_path / "a.sqlite", depart=date(2026, 12, 1), taux_occupe=0.0), maintenant=datetime(2026, 11, 30, 18, 0))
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
    ag = Agenda(creer_base(tmp_path / "a.sqlite", depart=date(2026, 12, 1), taux_occupe=0.0), maintenant=datetime(2026, 11, 30, 18, 0))
    for c in ag.creneaux_disponibles("IMG", duree_min=60, n=50, apres="2026-12-01 00:00", un_par_jour=False):
        assert c.debut[11:] != "12:00"          # 12:00 + 30 min = 12:30, puis pause jusqu'à 14:00


# --------------------------------------------------------------------------- garde médicale
@pytest.mark.parametrize("texte", [
    "Prenez 1000 mg de paracétamol", "Ce n'est pas grave, ne vous inquiétez pas",
    "Vous avez probablement une sinusite", "Je vous conseille de voir un cardiologue",
    "Ça peut attendre la semaine prochaine", "Allez aux urgences",
    # motif « verbe d'ordre … traitement » (resté inactif tant que la chaîne n'avait pas le préfixe rf)
    "Prenez votre traitement habituel", "Arrêtez le médicament", "Continuez votre traitement",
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
                                                "22 111 333", "60 ans", "oui", "CNAM"])
    assert espion.appels <= len(c.journal) - 1      # 1er tour : routeur seul, sans LLM


def test_pas_d_appel_llm_quand_les_regles_comprennent(routeur, base):
    espion = LLMEspion()
    jouer(agent(routeur, base, espion), ["Je voudrais faire un électrocardiogramme", "Sami Ben Salah",
                                         "22 111 333", "60 ans", "oui", "CNAM", "le premier", "oui"])
    assert espion.appels == 0


def test_appel_llm_quand_les_regles_ne_comprennent_pas(routeur, base):
    espion = LLMEspion()
    jouer(agent(routeur, base, espion), DEBUT + ["attendez, je cherche sa carte"])
    assert espion.appels == 1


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
    c, t = jouer(agent(routeur, base, espion), DEBUT + ["attendez, je cherche sa carte"])   # règles : rien → LLM appelé
    assert not contient_avis_medical(t.message)
    assert c.journal[-1]["avis_medical_detecte"]


def test_hors_perimetre_signale_par_le_llm(routeur, base):
    espion = LLMEspion(force={"hors_perimetre": True})
    _, t = jouer(agent(routeur, base, espion), DEBUT + ["euh bon alors voilà"])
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
    _, t = jouer(agent(routeur, base), ["Il me faut un scanner de la tête", "Mouna Riahi", "22 000 111", "31 ans",
                                        "non", "CNAM", "non", "oui"])
    assert t.transfert and t.details["raison"] == "securite_stimulateur"


def test_reservation_complete_et_consignes(routeur, base):
    c, t = jouer(agent(routeur, base), ["Je voudrais faire un électrocardiogramme", "Sami Ben Salah", "22 111 444",
                                        "60 ans", "non c'est la première fois", "CNAM", "le premier", "oui"])
    assert t.fin and c.e.rdv.nom == "Sami Ben Salah" and c.e.rdv.prestation_id == "CAR-03"
    assert "CNAM" in t.message and "dossier" in t.message          # consignes fixes du catalogue


def test_telephone_invalide_redemande(routeur, base):
    c, t = jouer(agent(routeur, base), DEBUT + ["22 33"])
    assert t.action == "question" and "4 chiffres : 2 2 3 3" in t.message and "huit" in t.message
    assert "telephone" not in c.e.patient


def test_telephone_dicte_chiffre_par_chiffre(routeur, base):
    """Appel du démonstrateur : « 7, 7, 4, 4, 3, 3, 2, 2. » était refusé (virgule + espace)."""
    c, t = jouer(agent(routeur, base), DEBUT + ["7, 7, 4, 4, 3, 3, 2, 2."])
    assert c.e.patient["telephone"] == "77443322" and "numéro" not in t.message


def test_telephone_un_chiffre_manquant_relu(routeur, base):
    """« 7-7-4-4-3-2-2 » = 7 chiffres : l'agent dit combien il en a entendu et les relit."""
    _, t = jouer(agent(routeur, base), DEBUT + ["7-7-4-4-3-2-2"])
    assert "J'ai entendu 7 chiffres : 7 7 4 4 3 2 2" in t.message


def test_frustration_mlp_seule_ne_transfere_pas_une_reponse(routeur, base):
    """« non » vaut 0,79 pour le MLP v2 : une réponse à la question ne doit pas transférer."""
    _, t = jouer(agent(routeur, base), DEBUT + ["22 111 555", "45 ans", "non"])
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


# --------------------------------------------------------------------------- ancrage des entités du LLM
class LLMInventif(LLMRegles):
    """Imite un LLM qui remplit des champs que le patient n'a pas dits (observé avec llama3)."""
    nom = "faux_llm"

    def __init__(self, invente: dict, quand: str | None = None):
        self.invente, self.quand = invente, quand

    def extraire(self, entree):
        r = super().extraire(entree)
        if self.quand is None or entree.get("champ_attendu") == self.quand:
            r.donnees["entites"] |= self.invente
        r.moteur, r.appel_api = "faux_llm", True
        return r


def test_entites_inventees_rejetees(routeur, base):
    llm = LLMInventif({"nouveau_patient": True, "nom": "45 ans", "prise_en_charge": "CNAM", "age": 45},
                      quand="telephone")
    c, t = jouer(agent(routeur, base, llm), DEBUT + ["attendez, je cherche sa carte"])   # règles : rien → LLM
    assert c.e.patient["nom"] == "Amel Bouzid" and "age" not in c.e.patient  # 45 absent de la phrase
    assert "nouveau_patient" not in c.e.patient and "prise_en_charge" not in c.e.patient
    assert set(c.journal[-1]["entites_rejetees"]) == {"nouveau_patient", "nom", "prise_en_charge", "age"}


def test_entite_attendue_acceptee(routeur, base):
    llm = LLMInventif({"nouveau_patient": False})
    c, _ = jouer(agent(routeur, base, llm), DEBUT + ["22 111 666", "45 ans", "oui, déjà"])
    assert c.e.patient["nouveau_patient"] is False


# --------------------------------------------------------------------------- moteur Ollama (sans serveur)
def test_ollama_sortie_json_lue(monkeypatch):
    import io
    import urllib.request
    from clinibot.llm import LLMOllama
    donnees = {"entites": dict.fromkeys(SCHEMA["properties"]["entites"]["required"]) | {"age": 45},
               "sentiment": "neutre", "prestation_id": None, "hors_perimetre": False, "reponse": ""}
    vu = {}

    def faux_urlopen(req, timeout):
        vu.update(json.loads(req.data))
        return io.BytesIO(json.dumps({"message": {"content": json.dumps(donnees)},
                                      "prompt_eval_count": 560, "eval_count": 110}).encode())
    monkeypatch.setattr(urllib.request, "urlopen", faux_urlopen)
    r = LLMOllama(modele="llama3", cache=None).extraire({"texte": "45 ans", "champ_attendu": "age"})
    assert vu["format"] == SCHEMA and vu["options"]["temperature"] == 0
    assert r.appel_api and r.moteur == "ollama" and r.donnees["entites"]["age"] == 45 and r.jetons_sortie == 110


def test_ollama_arrete_bascule_sur_les_regles(monkeypatch):
    import urllib.error
    import urllib.request
    from clinibot.llm import LLMOllama

    def panne(req, timeout):
        raise urllib.error.URLError("connexion refusée")
    monkeypatch.setattr(urllib.request, "urlopen", panne)
    r = LLMOllama(cache=None).extraire({"texte": "45 ans", "champ_attendu": "age"})
    assert r.moteur == "regles" and r.erreur == "ollama: URLError" and r.donnees["entites"]["age"] == 45


@pytest.mark.parametrize("phrase,transfere", [
    ("attendez, je cherche sa carte", False),          # politesse : pas de la frustration
    ("Attendez un instant, je regarde", False),
    ("ça fait une heure que j'attends", True),
    ("attendez, vous ne comprenez rien", True),
])
def test_attente_polie_et_impatience(routeur, base, phrase, transfere):
    _, t = jouer(agent(routeur, base), DEBUT + [phrase])
    assert t.transfert == transfere, phrase


# --------------------------------------------------------------------------- préférences de créneau (test vocal)
from clinibot.agent import preference_creneau  # noqa: E402


@pytest.mark.parametrize("phrase,attendu", [
    ("je veux le 10 matin le mardi", {"jour": 1, "heure": 600, "moment": "matin"}),
    ("je ne peux pas le 10h matin?", {"jour": None, "heure": 600, "moment": "matin"}),
    ("à 10 h 30", {"jour": None, "heure": 630}),
    ("plutôt à 3", {"jour": None, "heure": 900}),          # au téléphone, « à 3 » = 15 h
    ("plutôt jeudi après-midi", {"jour": 3, "moment": "apres_midi"}),
    ("le premier", None), ("oui", None), ("j'ai 45 ans", None), ("le 10 décembre", None),
])
def test_preference_creneau(phrase, attendu):
    assert preference_creneau(phrase) == attendu


DEBUT_MG = ["je veux faire une consultation", "oui", "Abed Elra", "27001122", "21", "non", "sans"]


def test_s_agit_il_oui_choisit_la_seule_option(routeur, base):
    c, t = jouer(agent(routeur, base), DEBUT_MG[:2])
    assert c.e.prestation_id == "MG-01" and "nom" in t.message


def test_heure_demandee_le_mardi(routeur, base):
    c, t = jouer(agent(routeur, base), DEBUT_MG + ["je veux le 10 matin le mardi"])
    assert t.action == "confirmer" and c.e.creneau.debut[11:] == "10:00"
    assert datetime.strptime(c.e.creneau.debut[:10], "%Y-%m-%d").weekday() == 1


def test_heure_demandee_garde_le_jour_en_discussion(routeur, base):
    c, _ = jouer(agent(routeur, base), DEBUT_MG + ["le troisième"])
    jour = c.e.creneau.debut[:10]
    t = c.tour("je ne peux pas à cette heure-là, plutôt 10h")
    if t.action == "confirmer":                        # 10:00 libre ce jour-là → même jour
        assert c.e.creneau.debut == f"{jour} 10:00"


def test_apres_midi_commence_a_14h(routeur, base):
    c, _ = jouer(agent(routeur, base), DEBUT_MG + ["plutôt jeudi après-midi"])
    assert all(int(x.debut[11:13]) >= 14 for x in c.e.creneaux)


def test_phrase_libre_du_llm_jamais_lue(routeur, base):
    espion = LLMEspion(force={"reponse": "Un examen sera effectué chez vous."})
    c, t = jouer(agent(routeur, base, espion), DEBUT + ["attendez, je cherche sa carte"])
    assert "chez vous" not in t.message and c.journal[-1].get("reponse_llm_non_lue")



# --------------------------------------------------------------------------- français seulement
def test_dialecte_reformuler_puis_transfert(routeur, base):
    c = agent(routeur, base).conversation()
    t1 = c.tour("wa9teh y7el el clinique")
    assert not t1.transfert and "français" in t1.message
    t2 = c.tour("ne5ou rendez vous")
    assert t2.transfert and c.fiche.categorie == "langue"


def test_dialecte_puis_francais_continue(routeur, base):
    c = agent(routeur, base).conversation()
    c.tour("n7eb maw3ed")
    t = c.tour("Je voudrais faire un électrocardiogramme")
    assert not t.transfert and c.e.prestation_id == "CAR-03"


@pytest.mark.parametrize("phrase,action", [
    ("bouya ma ya9derch yetnaffes", "script_urgence"),     # urgence : toutes les langues
    ("fama dwa lel ka7a ?", "transferer_humain"),           # question médicale : transfert immédiat
])
def test_dialecte_securite_avant_la_langue(routeur, base, phrase, action):
    t = agent(routeur, base).conversation().tour(phrase)
    assert t.action == action and t.transfert


# --------------------------------------------------------------------------- plusieurs RDV · fichier patients
@pytest.fixture
def famille(tmp_path):
    """Agenda vide de rendez-vous ; deux rendez-vous (deux membres d'une famille) au même numéro."""
    ag = Agenda(creer_base(tmp_path / "a.sqlite", depart=date.today() + pd.Timedelta(days=1).to_pytimedelta(),
                           taux_occupe=0.0))
    c1, c2 = ag.creneaux_disponibles("MG", n=2)
    r1 = ag.reserver(c1, "MG-01", {"nom": "Hassen Jr", "telephone": "77441122", "nouveau_patient": False})
    r2 = ag.reserver(c2, "MG-01", {"nom": "Hassen Homri", "telephone": "77441122", "nouveau_patient": True})
    return ag, r1, r2


def test_plusieurs_rdv_le_patient_choisit_puis_annule(routeur, famille):
    ag, r1, r2 = famille
    a = Agent(routeur=routeur, llm=LLMRegles(), agenda=ag)
    c = a.conversation()
    t = c.tour("Je voudrais annuler un rendez-vous")
    t = c.tour("77 44 11 22")
    assert "2 rendez-vous" in t.message and "Hassen Jr" in t.message and "Hassen Homri" in t.message
    assert "annuler" in t.message                     # l'action déjà dite est reprise
    t = c.tour("le deuxième")
    assert t.action == "confirmer" and "annulation" in t.message   # pas de « reporter ou annuler ? »
    t = c.tour("oui")
    assert t.fin and "autre rendez-vous" in t.message
    assert [r.id for r in ag.chercher("77441122")] == [r1.id]


@pytest.mark.parametrize("phrase, attendu", [("celui de Hassen Homri", 1), ("Hassen Jr", 0), ("le premier", 0)])
def test_choix_du_rdv_par_nom_ou_rang(routeur, famille, phrase, attendu):
    ag, *rdvs = famille
    c = Agent(routeur=routeur, llm=LLMRegles(), agenda=ag).conversation()
    c.tour("Je dois déplacer mon rendez-vous")
    c.tour("77441122")
    t = c.tour(phrase)
    assert c.e.rdv_existant.id == rdvs[attendu].id
    assert c.e.phase == "creneau" and "Je vous propose" in t.message    # report : créneaux directement


def test_choix_ambigu_est_redemande(routeur, famille):
    ag, *_ = famille
    c = Agent(routeur=routeur, llm=LLMRegles(), agenda=ag).conversation()
    c.tour("Je dois annuler mon rendez-vous")
    c.tour("77441122")
    t = c.tour("Hassen")                               # prénom commun aux deux
    assert c.e.phase == "rdv_choix" and "pas compris" in t.message


def test_fichier_patients_et_migration(tmp_path, famille):
    ag, r1, _ = famille
    fiches = ag.patients("77441122")
    assert [p.nom for p in fiches] == ["Hassen Jr", "Hassen Homri"]
    assert ag.patient("77441122", "hassen JR").id == fiches[0].id          # nom normalisé
    assert ag.patient("77441122", "Hassen Jr").ancien                      # « déjà venu » déclaré
    assert not ag.patient("77441122", "Hassen Homri").ancien               # nouveau, pas encore venu
    assert ag.patient("77441122", "Inconnu Fictif") is None
    ag.reporter(r1.id, ag.creneaux_disponibles("MG", n=5)[-1])
    assert len(ag.patients("77441122")) == 2                               # pas de doublon au report
    # Base créée avant le fichier patients : table et fiches reconstruites à l'ouverture.
    import sqlite3
    with sqlite3.connect(ag.chemin) as cx:
        cx.executescript("DROP TABLE patients; UPDATE rendez_vous SET patient_id = NULL;")
    assert len(Agenda(ag.chemin).patients("77441122")) == 2


def test_patient_connu_on_demande_si_c_est_bien_lui(routeur, famille):
    ag, *_ = famille
    with __import__("sqlite3").connect(ag.chemin) as cx:
        cx.execute("UPDATE patients SET age = 12 WHERE nom = 'Hassen Jr'")
    c = Agent(routeur=routeur, llm=LLMRegles(), agenda=ag).conversation()
    t = c.tour(DEBUT[0])
    t = c.tour("hassen jr")
    assert t.message == QUESTIONS["telephone"]                     # le numéro juste après le nom
    t = c.tour("77441122")
    assert "dossier au nom de Hassen Jr" in t.message and c.e.phase == "dossier"
    t = c.tour("oui")
    # âge et « déjà venu » repris de la fiche : on passe directement à la prise en charge
    assert c.e.patient["age"] == 12 and c.e.patient["nouveau_patient"] is False
    assert "j'ai votre dossier" in t.message and t.message.endswith(QUESTIONS["prise_en_charge"])


def test_patient_connu_mais_ce_n_est_pas_lui(routeur, famille):
    ag, *_ = famille
    c = Agent(routeur=routeur, llm=LLMRegles(), agenda=ag).conversation()
    for p in [DEBUT[0], "Hassen Homri", "77441122"]:
        t = c.tour(p)
    assert c.e.phase == "dossier"
    t = c.tour("non")
    assert c.e.phase == "infos" and t.message.endswith(QUESTIONS["age"]) and "nouveau_patient" not in c.e.patient


def test_patient_connu_pas_encore_venu_reste_nouveau(routeur, famille):
    ag, *_ = famille                                    # Hassen Homri : « première fois », RDV à venir
    c = Agent(routeur=routeur, llm=LLMRegles(), agenda=ag).conversation()
    for p in [DEBUT[0], "Hassen Homri", "77441122", "oui", "40 ans"]:
        t = c.tour(p)
    assert c.e.patient["nouveau_patient"] is True and t.message == QUESTIONS["prise_en_charge"]


def test_numero_inconnu_pas_de_question_dossier(routeur, famille):
    ag, *_ = famille
    c = Agent(routeur=routeur, llm=LLMRegles(), agenda=ag).conversation()
    for p in [DEBUT[0], "Hassen Jr", "22 999 888"]:
        t = c.tour(p)
    assert t.message == QUESTIONS["age"]


@pytest.mark.parametrize("reponse, annule", [("annuler", True), ("oui, annulez", True),
                                             ("non je ne veux pas annuler", False)])
def test_confirmation_d_annulation(routeur, famille, reponse, annule):
    ag, r1, r2 = famille
    with __import__("sqlite3").connect(ag.chemin) as cx:     # un seul rendez-vous à ce numéro
        cx.execute("UPDATE rendez_vous SET statut = 'annule' WHERE id = ?", (r2.id,))
    c = Agent(routeur=routeur, llm=LLMRegles(), agenda=ag).conversation()
    c.tour("Je voudrais annuler mon rendez-vous")
    assert "annulation" in c.tour("77441122").message
    t = c.tour(reponse)
    assert t.fin and (ag.chercher("77441122") == []) == annule


def test_annulation_changee_en_report(routeur, famille):
    ag, *_ = famille
    c = Agent(routeur=routeur, llm=LLMRegles(), agenda=ag).conversation()
    for p in ["Je voudrais annuler mon rendez-vous", "77441122", "le premier"]:
        c.tour(p)
    t = c.tour("finalement je préfère le reporter")
    assert c.e.phase == "creneau" and "Je vous propose" in t.message


# --------------------------------------------------------------------------- question d'information en cours d'appel
def test_question_prix_en_cours_d_appel(routeur, base):
    """La FAQ répond (avec l'objet de la conversation), puis la question en attente est reposée."""
    c = agent(routeur, base).conversation()
    c.tour("examen sang")
    t = c.tour("c'est combien ?")
    assert t.action == "repondre_FAQ" and "bilan sanguin" in t.message and "De quelle analyse" in t.message
    assert c.tour("la glycémie").message.endswith(QUESTIONS["nom"])


def test_une_question_n_est_pas_un_nom(routeur, base):
    c = agent(routeur, base).conversation()
    c.tour("Je voudrais une IRM du genou")
    t = c.tour("c'est combien ?")
    assert "nom" not in c.e.patient and "IRM 450 dinars" in t.message and t.message.endswith(QUESTIONS["nom"])


def test_telephone_dicte_en_lettres(routeur, base):
    """Whisper écrit parfois les chiffres en lettres, ou par paires à la tunisienne."""
    for dit in ("huit huit, sept sept, six six, cinq cinq.",
                "Quatre-vingt-huit, soixante-dix-sept, soixante-six, cinquante-cinq."):
        c, _ = jouer(agent(routeur, base), DEBUT + [dit])
        assert c.e.patient["telephone"] == "88776655"


def test_telephone_en_lettres_masque_dans_le_journal(routeur, base):
    c, _ = jouer(agent(routeur, base), DEBUT + ["vingt-deux, trente-trois, quarante-quatre, cinquante-cinq"])
    patient = " ".join(l.get("patient", "") for l in c.journal_anonyme.lignes)
    assert "[TEL]" in patient and "cinquante" not in patient and "22" not in patient


def test_tarif_pendant_le_dialogue_selon_la_prestation(routeur, base):
    """« c'est combien ? » après avoir choisi une consultation gynécologique : tarif du spécialiste."""
    _, t = jouer(agent(routeur, base), ["Je voudrais voir le gynécologue", "c'est combien ?"])
    assert "gynécologie" in t.message and "spécialiste" in t.message


# --- Orientation depuis les symptômes (ORIENTATION=specialiste, défaut) ------------------------------
def test_mal_aux_dents_propose_le_dentiste(routeur, base):
    """La phrase du démonstrateur : « rendez-vous » puis les symptômes ; « oui » choisit la consultation dentaire."""
    c, t = jouer(agent(routeur, base), ["rendez vpus", "j ai mal au dents"])
    assert c.e.phase == "confirmer_mg" and "Consultation dentaire" in t.message
    c2, t2 = jouer(agent(routeur, base), ["rendez vpus", "j ai mal au dents", "oui"])
    assert c2.e.prestation_id == "DEN-01" and "nom" in t2.message


def test_specialiste_refuse_propose_la_medecine_generale(routeur, base):
    c, t = jouer(agent(routeur, base), ["j'ai mal aux dents", "non"])
    assert c.e.phase == "confirmer_mg" and "médecine générale" in t.message
    c2, _ = jouer(agent(routeur, base), ["j'ai mal aux dents", "non", "oui"])
    assert c2.e.prestation_id == "MG-01"
