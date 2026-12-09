"""Étape 3 — Synthèse des réponses types de l'agent avec les 2 moteurs TTS.

Produit data/audio/output/tts_demo/<moteur>_<id>.(mp3|wav) et la grille
d'écoute docs/grille_ecoute_tts.csv (intelligibilité + naturel, 1 à 5,
≥ 5 auditeurs ; objectif du cahier des charges : moyenne ≥ 3,5).

Usage : python scripts/demo_tts.py
"""
from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)

from clinibot.speech_gate import MSG_REPEAT, MSG_TRANSFER  # noqa: E402
from clinibot.tts import synthesize  # noqa: E402
from clinibot.urgence import message_urgence  # noqa: E402

OUT = ROOT / "data" / "audio" / "output" / "tts_demo"

REPONSES = {
    "R01_accueil": ("fr", "Bonjour, clinique Les Jasmins, je suis l'assistant vocal. "
                          "Souhaitez-vous prendre un nouveau rendez-vous, modifier un rendez-vous, "
                          "ou obtenir une information ?"),
    "R02_confirmation": ("fr", "J'ai compris : une échographie cardiaque. Est-ce bien cela ?"),
    "R03_rdv": ("fr", "Votre rendez-vous d'électrocardiogramme est fixé au mardi 3 décembre "
                      "à 10 heures 30, avec le docteur Fictif-Ben Ali."),
    "R04_preparation": ("fr", "Pour votre bilan sanguin, merci de venir à jeun depuis douze heures, "
                              "avec votre ordonnance et votre carte CNAM."),
    "R05_redemander": ("fr", MSG_REPEAT),
    "R06_transfert": ("fr", MSG_TRANSFER),
    "R07_urgence": ("fr", message_urgence("fr")),   # numéros lus dans le .env
    "R08_accueil_ar": ("ar", "مرحبا بكم في المصحة. هل تريد حجز موعد جديد؟"),
}


def main() -> None:
    """Synthétise chaque réponse type avec gTTS et pyttsx3 et prépare la grille d'écoute (docs/grille_ecoute_tts.csv)."""
    OUT.mkdir(parents=True, exist_ok=True)
    grille = []
    for engine in ("gtts", "pyttsx3"):
        for rid, (lang, text) in REPONSES.items():
            try:
                r = synthesize(text, engine=engine, lang=lang, fallback=False)
            except RuntimeError as e:
                print(f"✗ {engine} {rid} : {e}")
                continue
            dst = OUT / f"{engine}_{rid}{r.path.suffix}"
            shutil.copy(r.path, dst)
            print(f"✓ {dst.relative_to(ROOT)}  ({r.latency_s:.2f} s{', cache' if r.cached else ''})")
            grille.append(dict(fichier=dst.name, moteur=engine, langue=lang, texte=text,
                               auditeur="", intelligibilite_1_5="", naturel_1_5="", commentaire=""))

    with open(ROOT / "docs" / "grille_ecoute_tts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grille[0]))
        w.writeheader()
        w.writerows(grille)
    print("Grille d'écoute : docs/grille_ecoute_tts.csv (une ligne par fichier, à dupliquer par auditeur)")


if __name__ == "__main__":
    main()
