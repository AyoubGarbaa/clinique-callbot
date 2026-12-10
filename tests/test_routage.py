"""Tests du routage complet : urgence → frustration → qualification / Bot.

Règle de sécurité vérifiée ici : une urgence n'est JAMAIS traitée comme de la frustration,
même quand le détecteur de frustration la juge « frustrée ».
Lancer : python -m pytest tests -q
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinibot.frustration import FICHIER_MODELE, DetecteurFrustration  # noqa: E402
from clinibot.routage import MSG_FRUSTRATION, Routeur  # noqa: E402

PHRASES = pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv")
URGENCES = PHRASES[PHRASES.urgence == 1].texte.tolist()


def test_25_urgences_dans_le_jeu():
    assert len(URGENCES) == 25


class ToujoursFrustre:
    """Faux détecteur qui dit « frustré » à TOUT : le pire cas pour l'ordre du routage."""
    seuil = 0.5

    def __init__(self):
        self.appels = 0

    def __call__(self, texte):
        self.appels += 1
        return True, 1.0


@pytest.mark.parametrize("phrase", URGENCES)
def test_urgence_passe_avant_frustration(phrase):
    det = ToujoursFrustre()
    d = Routeur(frustration=det).router(phrase)
    assert d.action == "script_urgence" and d.etape == "urgence" and d.transfert, phrase
    assert det.appels == 0          # le détecteur n'est même pas consulté


def test_frustration_avant_qualification():
    d = Routeur(frustration=ToujoursFrustre()).router("Je veux un rendez-vous pour une IRM du genou")
    assert (d.etape, d.action, d.message, d.transfert) == ("frustration", "transferer_humain",
                                                            MSG_FRUSTRATION, True)


def test_sans_frustration_la_qualification_continue():
    d = Routeur(frustration=lambda t: (False, 0.1)).router("Je veux un rendez-vous pour une IRM du genou")
    assert d.etape == "qualification" and d.action == "identifier"
    assert d.details["proba_frustration"] == 0.1


# ---------------------------------------------- avec le vrai modèle de l'étape 6
@pytest.fixture(scope="module")
def detecteur():
    if not FICHIER_MODELE.exists():
        pytest.skip("models/frustration_mlp.pt absent : lancer scripts/train_frustration.py")
    return DetecteurFrustration()


def test_seuil_choisi_sur_la_validation(detecteur):
    """Le seuil vient du modèle (choisi sur la validation, grille 0,3 → 0,7), pas du code."""
    assert 0.3 <= detecteur.seuil <= 0.7
    assert f"au seuil {detecteur.seuil}" in (ROOT / "results" / "frustration_resume.md").read_text(encoding="utf-8")


def test_vraies_urgences_jugees_frustrees_donnent_le_script(detecteur):
    """Les urgences que le vrai détecteur juge frustrées (5 sur 25 pour la v1, 4 pour la v2)
    donnent quand même le script d'urgence, comme toutes les autres."""
    frustrees = [p for p in URGENCES if detecteur(p)[0]]
    assert len(frustrees) >= 1, "le test ne couvre plus le cas dangereux : le revoir"
    routeur = Routeur(frustration=detecteur)
    for p in URGENCES:
        assert routeur.router(p).action == "script_urgence", p


def test_mlp_seul_ne_transfere_pas_une_question_pratique():
    """Démonstrateur : « quels sont vos horaires » transféré avec des excuses (MLP 0,78, aucun mot du lexique)."""
    r = Routeur(frustration=ToujoursFrustre())
    d = r.router("quels sont vos horaires")
    assert not d.transfert and d.action == "repondre_FAQ" and d.details["frustration_ignoree"]


def test_lexique_de_frustration_transfere_toujours():
    r = Routeur(frustration=ToujoursFrustre())
    d = r.router("vous ne comprenez rien, c'est quoi vos horaires")
    assert d.transfert and d.message == MSG_FRUSTRATION


@pytest.mark.parametrize("phrase, fiche, specialite", [
    ("je veux savoir le prix d un consultation chez un genycoloque", "F11", "gynécologie"),   # faute de frappe
    ("combien coûte le dermatologe", "F11", "dermatologie"),
    ("prix ORL", "F11", "En ORL"),
    ("c'est combien une consultation", "F10", "médecine générale"),
    ("prix d'une IRM", "F12", "IRM"),                     # pas une consultation : recherche habituelle
])
def test_tarif_selon_la_specialite(phrase, fiche, specialite):
    r = Routeur(frustration=None)
    d = r.router(phrase)
    assert d.details["faq"] == fiche and specialite in d.message
