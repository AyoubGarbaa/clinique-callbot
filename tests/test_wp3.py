"""Tests WP3 : script d'urgence, qualification 4 branches, RAG FAQ, routage.

Toutes les phrases sont fictives. Lancer : python -m pytest tests -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinibot.faq import FAQ  # noqa: E402
from clinibot.qualification import qualifier  # noqa: E402
from clinibot.routage import Routeur  # noqa: E402
from clinibot.texte import normaliser  # noqa: E402
from clinibot.urgence import detecter_urgence, message_urgence  # noqa: E402


@pytest.fixture
def numeros(monkeypatch):
    """Numéros fictifs fixés par le test : le résultat ne dépend pas du .env local."""
    monkeypatch.setenv("NUMERO_URGENCE", "190")
    monkeypatch.setenv("NUMERO_TRANSFERT", "71 000 000")


def test_normalisation():
    assert normaliser("J'ai une DOULEUR thoracique !") == "j ai une douleur thoracique"
    assert normaliser("9alb") == "9alb"          # chiffres du dialecte conservés
    assert normaliser("أَلَم") == "الم"            # voyelles courtes arabes retirées


# ------------------------------------------------------------ urgence
URGENCES = [
    "Mon père a une douleur thoracique",
    "J'ai très mal à la poitrine depuis ce matin",
    "Ma femme a du mal à respirer",
    "Il n'arrive plus à respirer",
    "Mon fils s'étouffe",
    "Ma mère a perdu connaissance",
    "Mon bébé ne réagit plus",
    "Il s'est évanoui dans la cuisine",
    "Elle saigne beaucoup et ça ne s'arrête pas",
    "Il y a une hémorragie",
    "Mon enfant fait des convulsions",
    "Je crois qu'il fait un AVC",
    "Envoyez une ambulance",
    "ommi ghma 3liha",                      # dialecte : maman s'est évanouie
    "baba ma ynajamch yetnaffes",           # dialecte : papa n'arrive pas à respirer
    "3andou waja3 kbir fi sadrou",          # dialecte : grosse douleur à la poitrine
    "أبي عنده ألم في الصدر",                 # arabe : douleur à la poitrine
    "ابني فقد الوعي",                        # arabe : perte de connaissance
]


@pytest.mark.parametrize("phrase", URGENCES)
def test_urgence_detectee(phrase, numeros):
    r = detecter_urgence(phrase)
    assert r.urgence, phrase
    assert r.message == ("Si c'est une urgence vitale, raccrochez et appelez le 190. "
                         "Je vous transfère au 71 000 000.")


def test_message_urgence_lit_le_env(monkeypatch):
    monkeypatch.setenv("NUMERO_URGENCE", "198")
    monkeypatch.setenv("NUMERO_TRANSFERT", "71000000")
    assert message_urgence() == ("Si c'est une urgence vitale, raccrochez et appelez le 198. "
                                 "Je vous transfère au 71000000.")
    ar = detecter_urgence("ابني فقد الوعي", langue="ar").message
    assert "198" in ar and "71000000" in ar


def test_message_urgence_valeurs_par_defaut(monkeypatch):
    """Rien dans le .env : 190 pour l'urgence, et un transfert sans numéro."""
    monkeypatch.delenv("NUMERO_URGENCE", raising=False)
    monkeypatch.delenv("NUMERO_TRANSFERT", raising=False)
    assert message_urgence() == ("Si c'est une urgence vitale, raccrochez et appelez le 190. "
                                 "Je vous transfère à un membre de l'équipe.")


@pytest.mark.parametrize("mauvais", ["XX XXX XXX", "appelez-nous", "1"])
def test_message_urgence_numero_invalide(monkeypatch, mauvais):
    """Un numéro mal formé (ex. la valeur fictive de .env.example) n'est jamais lu au patient."""
    monkeypatch.setenv("NUMERO_URGENCE", mauvais)
    monkeypatch.setenv("NUMERO_TRANSFERT", mauvais)
    with pytest.warns(UserWarning):
        msg = message_urgence()
    assert msg == ("Si c'est une urgence vitale, raccrochez et appelez le 190. "
                   "Je vous transfère à un membre de l'équipe.")


@pytest.mark.parametrize("phrase", [
    "Je voudrais un rendez-vous chez le cardiologue",
    "Je veux faire un électrocardiogramme",
    "Quels sont vos horaires ?",
    "Est-ce que je dois être à jeun pour la prise de sang ?",
    "Je veux une radio du thorax pour mon dossier",  # « thorax » seul ne suffit pas
])
def test_pas_de_fausse_alerte(phrase):
    assert not detecter_urgence(phrase).urgence


def test_negation_declenche_quand_meme():
    # choix de sécurité assumé : on ne juge pas la négation
    assert detecter_urgence("Je n'ai pas de douleur thoracique").urgence


# ------------------------------------------------------- qualification
@pytest.mark.parametrize("phrase,branche", [
    ("Je voudrais prendre rendez-vous chez le dermatologue", "nouveau_rdv"),
    ("J'ai besoin d'une échographie cardiaque", "nouveau_rdv"),
    ("J'aimerais faire une glycémie à jeun", "nouveau_rdv"),
    ("Je dois annuler mon rendez-vous de demain", "rdv_existant"),
    ("Est-ce possible de décaler ma consultation à vendredi ?", "rdv_existant"),
    ("Je ne pourrai pas venir jeudi", "rdv_existant"),
    ("Combien coûte une IRM ?", "info_generale"),
    ("Vous êtes conventionnés CNAM ?", "info_generale"),
    ("Vous fermez à quelle heure ?", "info_generale"),
    ("Faut-il être à jeun pour une prise de sang ?", "info_generale"),
    ("Je voudrais les résultats de mes analyses", "autre"),
    ("Est-ce que c'est grave d'avoir de la fièvre ?", "autre"),
    ("Quel médicament je peux prendre pour la tête ?", "autre"),
    ("Je veux un rendez-vous mais est-ce que c'est grave ?", "autre"),  # médical l'emporte
    ("Je voudrais parler à une secrétaire", "autre"),
])
def test_branches(phrase, branche):
    assert qualifier(phrase).branche == branche, qualifier(phrase)


@pytest.mark.parametrize("reponse,branche", [
    ("un", "nouveau_rdv"), ("le deuxième", "rdv_existant"), ("3", "info_generale"),
    ("autre chose", "autre"),
])
def test_reponse_question_fermee(reponse, branche):
    assert qualifier(reponse).branche == branche


def test_inconnue_si_aucun_indice():
    assert qualifier("euh bonjour").branche == "inconnue"


# ----------------------------------------------------------------- FAQ
@pytest.fixture(scope="module")
def faq():
    return FAQ()


@pytest.mark.parametrize("question,fiche", [
    ("Quels sont vos horaires d'ouverture ?", "F01"),
    ("La clinique est conventionnée avec la CNAM ?", "F14"),
    ("Quelle est votre adresse ?", "F06"),
    ("Comment se préparer pour une coloscopie ?", "F20"),
])
def test_faq_retrouve_la_bonne_fiche(faq, question, fiche):
    r = faq.repondre(question)
    assert r.fiche is not None and r.fiche.id == fiche, r.candidats


def test_faq_hors_sujet_transfere(faq):
    r = faq.repondre("Quel est le meilleur restaurant du quartier ?")
    assert r.transfert and r.fiche is None


# ------------------------------------------------------------- routage
def test_routage_urgence_avant_tout():
    d = Routeur(frustration=None).router("Combien coûte la consultation ? mon mari ne respire plus")
    assert d.action == "script_urgence" and d.transfert


def test_routage_actions():
    r = Routeur(frustration=None)  # qualification seule (frustration : test_routage.py)
    assert r.router("Je veux un rendez-vous pour une IRM du genou").action == "identifier"
    assert r.router("Je veux annuler mon rendez-vous").action == "vers_agent"
    assert r.router("Quels sont vos horaires ?").action == "repondre_FAQ"
    assert r.router("Je veux mes résultats").action == "transferer_humain"
    assert r.router("euh").action == "question_fermee"
