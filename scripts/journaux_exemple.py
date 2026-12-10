"""Étape 9 — Journaux anonymisés d'EXEMPLE (livrable du cahier des charges § 7).

Joue 6 appels fictifs typiques (réservation, urgence, question médicale, frustration, annulation,
question de sécurité) avec le moteur par règles, sur un agenda fixe, et copie le journal produit
par journal.py dans results/journaux_exemple.jsonl. Vérifie au passage qu'aucun nom ni numéro de
patient n'y figure. Les fiches de transfert (en clair, pour l'opérateur) sont affichées, pas écrites.
Usage : python scripts/journaux_exemple.py
"""
from __future__ import annotations

import re
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.agenda import Agenda, creer_base  # noqa: E402
from clinibot.agent import Agent  # noqa: E402
from clinibot.llm import LLMRegles  # noqa: E402

APPELS = [
    ["Je voudrais faire un électrocardiogramme", "Je m'appelle Sami Ben Salah", "60 ans", "22 111 333",
     "non c'est la première fois", "CNAM", "le premier", "oui"],
    ["Je voudrais un rendez-vous chez le cardiologue", "Ali Ben Amor", "attendez, mon père ne respire plus"],
    ["Je voudrais un détartrage", "Nour Hamdi", "Est-ce que je peux prendre un antibiotique avant ?"],
    ["Je voudrais une IRM du dos", "Hela Mansour", "vous ne comprenez rien, c'est la troisième fois"],
    ["Je voudrais annuler mon rendez-vous", "22 111 333", "annuler", "oui"],
    ["Il me faut un scanner de la tête", "Mouna Riahi", "31 ans", "22 000 111", "non", "CNAM", "oui"],
]
SENSIBLES = r"(?i)sami|salah|ben amor|\bali\b|nour|hamdi|hela|mansour|mouna|riahi|22 ?111 ?333|22111333|22 ?000 ?111"


def main() -> int:
    """Joue quelques appels fictifs sur un agenda temporaire et copie le journal anonymisé dans results/."""
    d = Path(tempfile.mkdtemp())
    agent = Agent(llm=LLMRegles(), agenda=Agenda(creer_base(d / "a.sqlite", depart=date(2026, 12, 1)), maintenant=datetime(2026, 11, 30, 18, 0)),
                  journaux=d / "journaux")
    for phrases in APPELS:
        c = agent.conversation()
        for p in phrases:
            t = c.tour(p)
            if t.fin or t.transfert:
                break
        print(f"- {phrases[0]!r} → {c.issue}" + (f" ({c.fiche.categorie})" if c.fiche else ""))
        if c.fiche:
            print("    fiche opérateur (non journalisée) : " + c.fiche.resume().replace("\n", " | "))
    texte = "".join(f.read_text(encoding="utf-8") for f in sorted((d / "journaux").glob("*.jsonl")))
    fuites = re.findall(SENSIBLES, texte)
    if fuites:
        print(f"ERREUR : données identifiantes dans le journal : {sorted(set(fuites))}")
        return 1
    sortie = ROOT / "results" / "journaux_exemple.jsonl"
    sortie.write_text(texte, encoding="utf-8")
    print(f"→ {sortie.relative_to(ROOT)} ({texte.count(chr(10))} lignes, aucune donnée identifiante)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
