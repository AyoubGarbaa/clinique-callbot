"""Étape 8 — (Re)crée l'agenda simulé des médecins : data/agenda/agenda.sqlite (non versionné).

Créneaux de 30 min sur 21 jours à partir de demain (ou --depart AAAA-MM-JJ), 55 % déjà pris
(graine 42). Les médecins viennent de data/catalogue/medecins.csv. Tout est fictif.
Usage : python scripts/build_agenda.py [--depart 2026-12-01]
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.agenda import BASE, creer_base  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--depart", type=date.fromisoformat, default=None)
chemin = creer_base(BASE, depart=ap.parse_args().depart)
with sqlite3.connect(chemin) as cx:
    n, libres = cx.execute("SELECT COUNT(*), SUM(libre) FROM creneaux").fetchone()
    d0, d1 = cx.execute("SELECT MIN(debut), MAX(debut) FROM creneaux").fetchone()
print(f"{chemin.relative_to(ROOT)} : {n} créneaux ({libres} libres) du {d0} au {d1}")
