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

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)

# Un numéro lu à voix haute au patient : seulement des chiffres, des espaces et un « + » initial.
_NUMERO = re.compile(r"\+?[0-9][0-9 ]{1,19}")


def lire(nom: str, defaut: str | None = None) -> str | None:
    """Valeur de la variable `nom`, ou `defaut` si elle est absente ou vide."""
    valeur = os.environ.get(nom, "").strip()
    return valeur or defaut


def numero(nom: str, defaut: str | None = None) -> str | None:
    """Numéro de téléphone lu dans le .env.

    Absent → `defaut`. Mal formé (lettres, « XX XXX XXX » recopié de .env.example…) →
    `defaut` avec un avertissement : on ne lit jamais au patient un numéro invalide.
    """
    valeur = lire(nom)
    if valeur is None:
        return defaut
    valeur = " ".join(valeur.split())
    if not _NUMERO.fullmatch(valeur):
        warnings.warn(f"{nom}={valeur!r} n'est pas un numéro valide ; valeur par défaut utilisée.",
                      stacklevel=2)
        return defaut
    return valeur
