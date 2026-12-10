"""Modèle 3 — classifieur de réponses aux questions fermées : décision hybride et garde-fous de l'agent.

Testés avec un FAUX classifieur (réponse et confiance choisies) : on vérifie la décision hybride
(reponses.comprendre_reponse) et que l'agent choisit toujours le sens prudent. Phrases FICTIVES.
"""
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinibot.agenda import Agenda, creer_base  # noqa: E402
from clinibot.agent import MSG_SECURITE_DOUTE, QUESTIONS, Agent  # noqa: E402
from clinibot.llm import LLMRegles  # noqa: E402
from clinibot.reponses import FICHIER_MODELE, comprendre_reponse  # noqa: E402

SCANNER = ["Il me faut un scanner de la tête", "Mouna Riahi", "22 000 111", "31 ans", "non", "CNAM"]
ECG = ["Je voudrais faire un électrocardiogramme", "Sami Ben Salah", "22 111 444", "60 ans", "non", "CNAM",
       "le premier"]


class FauxClassifieur:
    """Répond `classe` avec la probabilité `p` à toute phrase listée dans `pour` (sinon « autre », 0,99)."""
    seuil = 0.6

    def __init__(self, classe: str, p: float = 0.95, pour: tuple = ()):
        self.classe, self.p, self.pour = classe, p, pour

    def __call__(self, texte):
        return (self.classe, self.p) if texte in self.pour else ("autre", 0.99)


@pytest.fixture(scope="module")
def routeur():
    from clinibot.routage import Routeur
    return Routeur()


def conversation(routeur, tmp_path, clf):
    ag = Agenda(creer_base(tmp_path / "a.sqlite", depart=date(2026, 12, 1)), maintenant=datetime(2026, 11, 30, 18, 0))
    return Agent(routeur=routeur, llm=LLMRegles(), agenda=ag, reponses=clf).conversation(), ag


def jouer(c, phrases):
    t = None
    for p in phrases:
        t = c.tour(p)
        if t.fin or t.transfert:
            break
    return t


# --------------------------------------------------------------------------- décision hybride
@pytest.mark.parametrize("regles, classe, p, attendu", [
    (None, "oui", 0.9, ("oui", "modele")),            # les règles n'ont rien lu : le modèle complète
    ("non", "oui", 0.9, ("non", "regles")),           # les règles lisent non : elles gardent la main
    ("non", "incertain", 0.9, ("incertain", "modele")),  # « aucune idée » : le doute l'emporte
    ("oui", "autre", 0.9, (None, "modele")),          # « … exactement ? » : le oui des règles est refusé
    (None, "oui", 0.3, (None, "aucun")),              # sous le seuil : rien
    ("oui", None, None, ("oui", "regles")),           # sans modèle : les règles seules
])
def test_decision_hybride(regles, classe, p, attendu):
    assert comprendre_reponse(regles, classe, p, 0.6) == attendu


# --------------------------------------------------------------------------- garde-fous de l'agent
def test_securite_incertain_transfere(routeur, tmp_path):
    c, _ = conversation(routeur, tmp_path, FauxClassifieur("incertain", pour=("je ne suis pas sûre",)))
    t = jouer(c, SCANNER + ["je ne suis pas sûre"])
    assert t.transfert and t.message == MSG_SECURITE_DOUTE and t.details["raison"] == "securite_doute_grossesse"


def test_securite_non_du_modele_seul_refuse(routeur, tmp_path):
    c, _ = conversation(routeur, tmp_path, FauxClassifieur("non", 0.99, pour=("ça ne me concerne pas",)))
    t = jouer(c, SCANNER + ["ça ne me concerne pas"])
    assert not t.transfert and c.e.securite_idx == 0 and "oui ou non" in t.message   # question reposée
    assert t.details["reponse_fermee"]["source"] == "garde_fou"


def test_confirmation_par_le_modele(routeur, tmp_path):
    c, _ = conversation(routeur, tmp_path, FauxClassifieur("oui", pour=("ça m'arrange",)))
    t = jouer(c, ECG + ["ça m'arrange"])
    assert t.fin and c.e.rdv is not None and t.details["reponse_fermee"]["source"] == "modele"


def test_sans_modele_la_confirmation_est_reposee(routeur, tmp_path):
    c, _ = conversation(routeur, tmp_path, None)
    t = jouer(c, ECG + ["ça m'arrange"])
    assert not t.fin and c.e.rdv is None


def test_annulation_oui_du_modele_seul_refuse(routeur, tmp_path):
    c, ag = conversation(routeur, tmp_path, FauxClassifieur("oui", pour=("allez-y",)))
    cr = ag.creneaux_disponibles("MG", n=1)[0]
    ag.reserver(cr, "MG-01", {"nom": "Rim Saidi", "telephone": "71000009"})
    t = jouer(c, ["Je voudrais annuler mon rendez-vous", "71 000 009", "allez-y"])
    assert not t.fin and ag.chercher("71000009")                 # rien n'est annulé sans un oui des règles


def test_deja_venu_incertain_premiere_visite(routeur, tmp_path):
    c, _ = conversation(routeur, tmp_path, FauxClassifieur("incertain", pour=("aucune idée",)))
    t = jouer(c, ECG[:4] + ["aucune idée"])
    assert c.e.patient["nouveau_patient"] is True and "première visite" in t.message
    assert t.message.endswith(QUESTIONS["prise_en_charge"])


def test_creneau_seul_le_non_du_modele_sert(routeur, tmp_path):
    c, _ = conversation(routeur, tmp_path, FauxClassifieur("non", pour=("ça ne m'arrange pas",)))
    jouer(c, ECG[:-1])
    premiers = list(c.e.creneaux)
    t = c.tour("ça ne m'arrange pas")
    assert c.e.phase == "creneau" and c.e.creneaux != premiers and "Je vous propose" in t.message


@pytest.mark.skipif(not FICHIER_MODELE.exists(), reason="models/reponses_mlp.pt absent (scripts/train_reponses.py)")
def test_vrai_modele_comprend_une_reponse_naturelle(routeur, tmp_path):
    from clinibot.reponses import ClassifieurReponses
    c, _ = conversation(routeur, tmp_path, ClassifieurReponses())
    t = jouer(c, ECG + ["ça me convient parfaitement"])
    assert t.fin and c.e.rdv is not None
