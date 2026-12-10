"""Modèle 2 — classifieur d'intention : ses GARDE-FOUS (intention.qualifier_avec_modele).

Testés avec un FAUX classifieur (aucun modèle entraîné nécessaire) qui répond toujours la même
branche avec une confiance choisie : on vérifie que les règles de sécurité gardent le dernier mot.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clinibot.intention import FICHIER_MODELE, qualifier_avec_modele  # noqa: E402
from clinibot.routage import Routeur  # noqa: E402


class FauxClassifieur:
    """Répond toujours `branche` avec la probabilité `p` ; seuil fixé à 0,5."""
    seuil = 0.5

    def __init__(self, branche: str, p: float):
        self.branche, self.p = branche, p

    def __call__(self, texte):
        return self.branche, self.p


@pytest.mark.parametrize("phrase", [
    "Est-ce que c'est grave d'avoir de la fièvre ?", "Quel médicament je peux prendre ?",
    "Je veux mes résultats", "Je voudrais parler à un humain",
])
def test_question_medicale_ou_humain_toujours_autre(phrase):
    """Garde-fou 1 : même sûr à 99 % d'un rendez-vous, le modèle ne retient pas une question médicale."""
    q = qualifier_avec_modele(phrase, FauxClassifieur("nouveau_rdv", 0.99))
    assert q.branche == "autre" and q.source == "garde_regles"


def test_sous_le_seuil_les_regles_decident():
    """Garde-fou 2 : sous son seuil, le modèle s'abstient."""
    q = qualifier_avec_modele("Je veux annuler mon rendez-vous", FauxClassifieur("info_generale", 0.3))
    assert q.branche == "rdv_existant" and q.source == "regles" and q.proba_modele == 0.3


@pytest.mark.parametrize("phrase", ["euh", "allô bonjour", "oui"])
def test_phrase_sans_mot_utile_reste_aux_regles(phrase):
    """Garde-fou 3 : rien à classer → règles (question fermée), pas une branche inventée."""
    assert qualifier_avec_modele(phrase, FauxClassifieur("nouveau_rdv", 0.99)).branche == "inconnue"


def test_reponse_a_la_question_fermee_reste_aux_regles():
    assert qualifier_avec_modele("deux", FauxClassifieur("nouveau_rdv", 0.99)).source == "question_fermee"


@pytest.mark.parametrize("phrase", ["Je voudrais une analyse pour le sucre",
                                    "Est-ce que je peux avoir un créneau pour endocrino ?"])
def test_le_modele_seul_ne_transfere_pas(phrase):
    """Garde-fou 4 : un « autre » du modèle (même sûr) ne transfère pas ; la décision des règles reste."""
    q = qualifier_avec_modele(phrase, FauxClassifieur("autre", 0.95))
    assert q.branche == "nouveau_rdv" and q.source == "regles" and q.proba_modele == 0.95


def test_le_modele_decide_au_dessus_du_seuil():
    q = qualifier_avec_modele("Je voudrais décommander ma venue de jeudi", FauxClassifieur("rdv_existant", 0.9))
    assert q.branche == "rdv_existant" and q.source == "modele"


def test_routeur_avec_et_sans_modele():
    """intention=None : règles seules ; un classifieur donné est utilisé par le routeur."""
    assert Routeur(frustration=None, intention=None).intention is None
    # (« rdv_existant » : une demande vers « info_generale » serait bloquée par le garde-fou 5)
    d = Routeur(frustration=None, intention=FauxClassifieur("rdv_existant", 0.9)).router(
        "Je voudrais un rendez-vous pour une IRM du genou")
    assert d.branche == "rdv_existant" and d.details["qualification"] == "modele"


@pytest.mark.skipif(not FICHIER_MODELE.exists(), reason="modèle non entraîné (scripts/train_intentions.py)")
def test_modele_reel_questions_pieges():
    """Avec le vrai modèle : quelques questions médicales restent transférées."""
    r = Routeur(frustration=None)
    for t in ["C'est dangereux d'avoir des vertiges ?", "Je peux prendre du Doliprane avec mon traitement ?"]:
        assert r.router(t).action == "transferer_humain", t


@pytest.mark.parametrize("phrase", ["examen sang", "examen de sang"])
def test_demande_reconnue_ne_devient_pas_une_question_faq(phrase):
    """Garde-fou 5 : les règles voient une demande, aucun indice d'information → pas de FAQ."""
    q = qualifier_avec_modele(phrase, FauxClassifieur("info_generale", 0.95))
    assert q.branche == "nouveau_rdv" and q.source == "regles"


def test_vraie_question_d_information_reste_au_modele():
    q = qualifier_avec_modele("C'est loin de la gare ?", FauxClassifieur("info_generale", 0.95))
    assert q.branche == "info_generale" and q.source == "modele"
