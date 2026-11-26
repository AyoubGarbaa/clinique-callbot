"""Tests WP5 : détecteur de frustration (découpage, règles, entraînement reproductible).

Ne télécharge rien : les embeddings sont remplacés par des vecteurs aléatoires.
Lancer : python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinibot.frustration import decouper, regle_frustration  # noqa: E402
from clinibot.training import Config, choisir_seuil, configs, entrainer, predire_proba, scores  # noqa: E402

DONNEES = ROOT / "data" / "phrases" / "frustration.csv"


@pytest.fixture(scope="module")
def df():
    d = pd.read_csv(DONNEES)
    d["jeu"] = decouper(d, 42)
    return d


def test_aucun_groupe_partage(df):
    assert (df.groupby("groupe").jeu.nunique() == 1).all()


def test_proportions_et_categories(df):
    part = df.jeu.value_counts(normalize=True)
    assert 0.65 <= part["train"] <= 0.77 and part["val"] >= 0.10 and part["test"] >= 0.10
    # les cas difficiles du README doivent être présents dans le test
    for cat in ("inquietude_sante", "colere_maladie", "frustration_autre"):
        assert ((df.categorie == cat) & (df.jeu == "test")).any(), cat


def test_decoupage_reproductible(df):
    assert (decouper(df.drop(columns="jeu"), 42) == df.jeu).all()


def test_pas_de_fuite_vers_le_test_externe(df):
    ext = pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv")
    assert not set(df.texte.str.lower()) & set(ext.texte.str.lower())


@pytest.mark.parametrize("texte,attendu", [
    ("Vous ne comprenez rien !", 1),
    ("Je veux parler à un humain, pas à ce robot", 1),
    ("ma fhemtnich", 1),
    ("Je voudrais un rendez-vous chez le dentiste", 0),
])
def test_regles(texte, attendu):
    assert regle_frustration(texte) == attendu


def test_grille_du_readme():
    assert len(configs()) == 3 * 2 * 3 * 3 * 2


def test_entrainement_reproductible_et_early_stopping():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 16)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    cfg = Config(lr=1e-2, batch=16, couches=(8,), dropout=0.2, weight_decay=0.0, max_epoques=60, patience=5)
    m1, h1 = entrainer(X[:80], y[:80], X[80:], y[80:], cfg, 42)
    m2, h2 = entrainer(X[:80], y[:80], X[80:], y[80:], cfg, 42)
    assert h1["perte_val"] == h2["perte_val"]
    assert np.allclose(predire_proba(m1, X), predire_proba(m2, X))
    assert h1["meilleure_epoque"] == int(np.argmin(h1["perte_val"])) + 1
    assert h1["epoques"] <= cfg.max_epoques
    s, f1 = choisir_seuil(y[80:], predire_proba(m1, X[80:]))
    assert 0.3 <= s <= 0.7 and f1 > 0.8


def test_scores():
    assert scores([1, 1, 0, 0], [1, 0, 1, 0]) == {"precision": 0.5, "rappel": 0.5, "f1": 0.5, "accuracy": 0.5}
