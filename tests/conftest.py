"""Réglages communs à tous les tests.

PRESTATION=modele : les tests du DIALOGUE (agent, porte audio, routage, médecin demandé) utilisent le
choix de prestation hybride (règles + recherche floue + modèle 4), qui est aussi le défaut du pipeline
depuis le 11/12/2026. Le mode optionnel PRESTATION=seul (modèle 4 seul, 60 % de top-1 sur les phrases
écrites à la main) a ses propres tests : tests/test_wp4.py (Bot(seul=True)).
setdefault : un PRESTATION déjà fixé dans l'environnement est respecté.
"""
import os

os.environ.setdefault("PRESTATION", "modele")
