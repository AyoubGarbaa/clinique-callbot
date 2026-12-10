"""Réglages communs à tous les tests.

PRESTATION=modele : les tests du DIALOGUE (agent, porte audio, routage, médecin demandé) utilisent le
choix de prestation hybride (recherche floue + modèle 4), pour que leurs scénarios ne dépendent pas des
hésitations du modèle 4 seul (60 % de top-1 sur les phrases écrites à la main). Le mode par défaut du
pipeline, PRESTATION=seul, a ses propres tests : tests/test_wp4.py (Bot(seul=True)).
setdefault : un PRESTATION déjà fixé dans l'environnement est respecté.
"""
import os

os.environ.setdefault("PRESTATION", "modele")
