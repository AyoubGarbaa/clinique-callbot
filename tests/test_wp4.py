"""Tests WP4 : Bot niveau 1 (filtre A, filtre B flou, paires confondables, symptômes → MG).

Phrases fictives, écrites indépendamment du jeu d'évaluation. Lancer : python -m pytest tests -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinibot.bot import Bot, type_mot_cle  # noqa: E402


@pytest.fixture(scope="module")
def bot():
    return Bot()


def test_types_de_mots_cles():
    assert type_mot_cle("maux de tete", "maux tete") == "symptome"   # testé avant retrait de « de »
    assert type_mot_cle("vertiges", "vertiges") == "symptome"
    assert type_mot_cle("genou", "genou") == "corps"
    assert type_mot_cle("cardiologue", "cardiologue") == "specialiste"
    assert type_mot_cle("electrocardiogramme", "electrocardiogramme") == "acte"


@pytest.mark.parametrize("phrase,attendu", [
    ("Je voudrais faire un électrocardiogramme", "CAR-03"),
    ("Il me faut une IRM du genou", "IMG-09"),
    ("C'est pour une mammographie", "IMG-05"),
    ("Je dois faire une coloscopie", "GAS-03"),
    ("Je voudrais un rendez-vous chez le cardiologue", "CAR-01"),
])
def test_acte_nomme_identifie(bot, phrase, attendu):
    r = bot.identifier(phrase)
    assert r.action == "identifier" and r.prestation_id == attendu, r.raisons


def test_recherche_floue_tolere_les_fautes(bot):
    r = bot.identifier("Je voudrais faire une mamographie")      # un « m » manquant
    assert r.top[0] == "IMG-05"
    r = bot.identifier("je dois faire une colonoscopi")
    assert r.top[0] == "GAS-03"


def test_specialiste_et_motif_precis(bot):
    # le motif précis passe devant la consultation générale du spécialiste
    assert bot.identifier("Je veux voir le dermatologue pour un psoriasis").top[0] == "DER-11"


def test_specialiste_nomme_en_dialecte(bot):
    assert bot.identifier("n7eb maw3ed m3a tbib el 3inin").top[0] == "OPH-01"


@pytest.mark.parametrize("phrase", [
    "J'ai mal au ventre depuis hier",
    "J'ai mal au genou quand je marche",
    "J'ai des vertiges le matin",
    "Mon fils tousse beaucoup",
    "J'ai mal aux dents",
])
def test_symptomes_seuls_medecine_generale(bot, phrase):
    r = bot.identifier(phrase)
    assert r.action == "proposer_MG" and r.prestation_id == "MG-01", (r.action, r.top)


def test_symptome_mais_acte_nomme(bot):
    # le patient NOMME l'examen : on ne le renvoie pas vers le généraliste
    r = bot.identifier("J'ai mal au dos, mon médecin m'a prescrit une IRM lombaire")
    assert r.action == "identifier" and r.prestation_id == "IMG-10"


def test_paire_confondable_clarifie(bot):
    r = bot.identifier("Je voudrais faire un Holter")           # CAR-05 / CAR-06
    assert r.action == "clarifier"
    assert {"CAR-05", "CAR-06"} <= set(r.top[:3])
    assert "?" in r.message


def test_hesitation_clarifie(bot):
    r = bot.identifier("Une IRM ou un scanner de la tête, je ne sais plus")
    assert r.action == "clarifier"


def test_rien_reconnu_clarifie(bot):
    r = bot.identifier("Je voudrais un rendez-vous s'il vous plaît")
    assert r.action == "clarifier" and r.candidats == []


# --- Étape 7 : classifieur de spécialité SOUS GARDE -------------------------------------------
class FauxClassifieur:
    """Renvoie toujours la même spécialité avec la même probabilité."""
    def __init__(self, code, p, seuil=0.6):
        self.code, self.p, self.seuil = code, p, seuil

    def __call__(self, texte):
        return self.code, self.p


@pytest.mark.parametrize("phrase", ["kerchi youja3ni barcha", "jeldi yekelni", "nheb maw3ed"])
def test_classifieur_ne_propose_jamais_un_specialiste(phrase):
    """Même sûr à 99 %, le classifieur n'ajoute pas une spécialité que le patient n'a pas nommée."""
    r = Bot(classifieur=FauxClassifieur("GAS", 0.99)).identifier(phrase)
    assert r.action == "clarifier" and r.prestation_id is None and not r.candidats


def test_classifieur_mg_sur_devient_proposition_mg():
    r = Bot(classifieur=FauxClassifieur("MG", 0.80)).identifier("kerchi youja3ni barcha")
    assert r.action == "proposer_MG" and r.prestation_id == "MG-01"


def test_classifieur_mg_peu_sur_ne_change_rien():
    r = Bot(classifieur=FauxClassifieur("MG", 0.40)).identifier("kerchi youja3ni barcha")
    assert r.action == "clarifier"


@pytest.mark.parametrize("phrase,attendu", [
    ("Je voudrais faire un électrocardiogramme", "CAR-03"),
    ("Il me faut une IRM du genou", "IMG-09"),
])
def test_classifieur_ne_touche_pas_ce_que_le_gazetteer_reconnait(phrase, attendu):
    r = Bot(classifieur=FauxClassifieur("MG", 0.99)).identifier(phrase)
    assert r.prestation_id == attendu
