"""Réglages lus dans le fichier .env (jamais commité ; modèle : .env.example).

Pourquoi un .env ? Les numéros de téléphone et les clés d'API changent d'une clinique à l'autre
et ne doivent pas être écrits dans le code. Une variable déjà définie dans l'environnement
(par exemple par un test) passe avant le .env.
"""
from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

from dotenv import load_dotenv

# Racine du dépôt : ce fichier est dans <racine>/src/clinibot/config.py,
# donc parents[0] = clinibot, parents[1] = src, parents[2] = racine.
ROOT = Path(__file__).resolve().parents[2]
# override=False : une variable déjà présente dans l'environnement n'est PAS écrasée par le .env
# (c'est ce qui permet aux tests d'imposer leurs propres valeurs).
load_dotenv(ROOT / ".env", override=False)

# Un numéro lu à voix haute au patient : seulement des chiffres, des espaces et un « + » initial.
# \+?        : un « + » facultatif au début (indicatif international, ex. +216)
# [0-9]      : le premier caractère après le « + » est obligatoirement un chiffre
# [0-9 ]{1,19}: puis 1 à 19 chiffres ou espaces (un numéro fait donc 2 à 20 caractères)
_NUMERO = re.compile(r"\+?[0-9][0-9 ]{1,19}")


def lire(nom: str, defaut: str | None = None) -> str | None:
    """Valeur de la variable `nom`, ou `defaut` si elle est absente ou vide."""
    valeur = os.environ.get(nom, "").strip()
    # "" est « faux » en Python : `valeur or defaut` renvoie defaut si la variable est vide.
    return valeur or defaut


def numero(nom: str, defaut: str | None = None) -> str | None:
    """Numéro de téléphone lu dans le .env.

    Absent → `defaut`. Mal formé (lettres, « XX XXX XXX » recopié de .env.example…) →
    `defaut` avec un avertissement : on ne lit jamais au patient un numéro invalide.
    """
    valeur = lire(nom)
    if valeur is None:
        return defaut
    # split() sans argument coupe sur n'importe quel blanc (espaces multiples, tabulations) :
    # « 71  000\t000 » devient « 71 000 000 ».
    valeur = " ".join(valeur.split())
    # fullmatch : la regex doit couvrir TOUTE la chaîne (pas seulement un morceau).
    if not _NUMERO.fullmatch(valeur):
        # stacklevel=2 : l'avertissement pointe vers la ligne qui a APPELÉ numero(), plus utile.
        warnings.warn(f"{nom}={valeur!r} n'est pas un numéro valide ; valeur par défaut utilisée.",
                      stacklevel=2)
        return defaut
    return valeur
