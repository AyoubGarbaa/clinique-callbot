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


# --- Demandes génériques (laboratoire, imagerie, kiné) et sang dans les urines -----------------------
@pytest.mark.parametrize("phrase", ["examen de sang", "examen sang", "Je voudrais une analyse de sang", "une prise de sang",
                                    "bilan sanguin", "je dois faire des analyses", "laboratoire"])
def test_analyse_generique_demande_laquelle(bot, phrase):
    """Le laboratoire est nommé sans l'analyse : on demande laquelle (avant : « examen » → ECBU)."""
    r = bot.identifier(phrase)
    assert r.action == "clarifier" and r.top == ["LAB-01", "LAB-02", "LAB-03"] and "analyse" in r.message


@pytest.mark.parametrize("phrase,attendu", [("une prise de sang à domicile", "LAB-12"), ("glycémie à jeun", "LAB-02"),
                                            ("radio dents", "DEN-10"), ("une analyse d'urine", "LAB-07")])
def test_acte_precis_reste_identifie(bot, phrase, attendu):
    assert bot.identifier(phrase).prestation_id == attendu


def test_sang_dans_les_urines_est_un_symptome(bot):
    """Un symptôme, pas une demande d'analyse : médecine générale, jamais le laboratoire."""
    assert bot.identifier("J'ai du sang dans les urines").action == "proposer_MG"


# --- Modèle 4 : classifieur de prestation à la place de la recherche floue -------------------------
class FauxClassifieurPrestation:
    """Renvoie toujours le même classement [(prestation, proba), …] ; seuil fixé."""
    def __init__(self, classement, seuil=0.5):
        self.classement, self.seuil = classement, seuil

    def top(self, texte, k=5):
        return self.classement[:k]


def test_modele_seul_propose_et_fait_confirmer():
    """Aucun mot-clé trouvé : le modèle propose, mais ne réserve jamais sans confirmation (même à 95 %)."""
    r = Bot(classifieur=FauxClassifieurPrestation([("CAR-03", 0.95), ("CAR-04", 0.02)])).identifier(
        "le truc pour le cœur avec les électrodes")
    assert r.action == "clarifier" and r.top[0] == "CAR-03" and r.message.startswith("S'agit-il bien de")


def test_hesitation_du_patient_jamais_effacee_par_le_modele():
    phrase = "Pour les lunettes, c'est une consultation ou juste la mesure de la vue ?"
    r = Bot(classifieur=FauxClassifieurPrestation([("OPH-02", 0.95)])).identifier(phrase)
    assert r.action == "clarifier"


def test_modele_peu_sur_pose_une_question():
    r = Bot(classifieur=FauxClassifieurPrestation([("CAR-03", 0.55), ("CAR-04", 0.40)])).identifier(
        "le truc pour le cœur")
    assert r.action == "clarifier" and r.top[:2] == ["CAR-03", "CAR-04"]


def test_modele_sous_son_seuil_ne_propose_rien():
    r = Bot(classifieur=FauxClassifieurPrestation([("CAR-03", 0.30)])).identifier("je voudrais un rendez-vous")
    assert r.action == "clarifier" and "CAR-03" not in r.top


def test_mot_cle_exact_passe_avant_le_modele():
    r = Bot(classifieur=FauxClassifieurPrestation([("DER-01", 0.99)])).identifier("Je voudrais faire un électrocardiogramme")
    assert r.prestation_id == "CAR-03"


@pytest.mark.parametrize("phrase", ["J'ai mal au ventre depuis trois jours", "j'ai des vertiges"])
def test_symptomes_avant_le_modele(phrase):
    """Même sûr à 99 % d'une spécialité, le modèle ne voit jamais une phrase de symptômes seuls."""
    r = Bot(classifieur=FauxClassifieurPrestation([("GAS-01", 0.99)])).identifier(phrase)
    assert r.action == "proposer_MG"


def test_analyse_generique_avant_le_modele():
    r = Bot(classifieur=FauxClassifieurPrestation([("LAB-07", 0.99)])).identifier("examen de sang")
    assert r.action == "clarifier" and r.top == ["LAB-01", "LAB-02", "LAB-03"]
