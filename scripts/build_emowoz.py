"""Étape 6 (expérience) — Télécharge EmoWOZ et le convertit en données de frustration (0/1).

EmoWOZ (Feng et al., LREC 2022) : ~11 400 dialogues en ANGLAIS entre un utilisateur et un
système de réservation (hôtels, restaurants, trains…). Chaque tour de l'utilisateur a une émotion :
    0 neutre · 1 peur / tristesse (causée par les faits, PAS par le système) · 2 insatisfait
    (causé par le système) · 3 s'excuse · 4 abusif (causé par le système, impoli) · 5 enthousiaste
    · 6 satisfait.
Correspondance avec notre tâche (frustration ENVERS LE SYSTÈME) :
    2 insatisfait, 4 abusif → 1        toutes les autres émotions → 0
    (1 « peur / tristesse » → 0 : c'est l'équivalent de notre « inquiétude pour la santé »)

Licence : CC BY-NC 4.0 (attribution obligatoire, usage non commercial). Les fichiers ne sont
PAS versionnés dans le dépôt : ce script les télécharge depuis Zenodo.
On lit les fichiers JSON directement (pas le script de chargement Hugging Face, qui exécute du code).

Seule la partie « train » officielle d'EmoWOZ est utilisée, et UNIQUEMENT pour l'entraînement :
la validation et le test restent nos phrases de clinique.

Sous-échantillonnage (graine fixe) : tous les tours frustrés (2, 4) + autant de tours non frustrés,
tirés en respectant la répartition naturelle des émotions 0, 1, 3, 5, 6. Ainsi les jeux A et B ont
des classes équilibrées comme nos données, et l'entraînement reste rapide sur CPU.

Sortie : data/externe/emowoz/  (JSON bruts)  et  data/externe/emowoz_frustration.csv
Usage  : python scripts/build_emowoz.py
"""
from __future__ import annotations

import csv
import json
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)
DOSSIER = ROOT / "data" / "externe" / "emowoz"
SORTIE = ROOT / "data" / "externe" / "emowoz_frustration.csv"
ZENODO = "https://zenodo.org/record/6506504/files/"
FICHIERS = ["emowoz-multiwoz.json", "emowoz-dialmage.json", "data-split.json"]
FRUSTRATION = {2, 4}
NOMS = {0: "neutre", 1: "peur_tristesse", 2: "insatisfait", 3: "excuse", 4: "abusif",
        5: "enthousiaste", 6: "satisfait"}


def telecharger() -> None:
    """Télécharge les fichiers EmoWOZ depuis Zenodo dans data/externe/ (sauf s'ils sont déjà là)."""
    DOSSIER.mkdir(parents=True, exist_ok=True)
    for nom in FICHIERS:
        dst = DOSSIER / nom
        if dst.exists() and dst.stat().st_size > 0:
            continue
        print(f"Téléchargement de {nom}…")
        req = urllib.request.Request(ZENODO + nom, headers={"User-Agent": "clinibot-etude"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
            f.write(r.read())


def main() -> int:
    """Convertit les tours utilisateur d'EmoWOZ (partie train) en phrases étiquetées frustration 0/1."""
    telecharger()
    split = json.load(open(DOSSIER / "data-split.json", encoding="utf-8"))
    ids_train = set(split["train"]["multiwoz"]) | set(split["train"]["dialmage"])
    tours = []
    for nom in ("emowoz-multiwoz.json", "emowoz-dialmage.json"):
        data = json.load(open(DOSSIER / nom, encoding="utf-8"))
        for did, dial in data.items():
            if did not in ids_train:
                continue
            for k, tour in enumerate(dial["log"]):
                # Tours pairs = utilisateur ; tours impairs = système (liste vide, pas d'émotion).
                # « emotion » = [annotateur 1, annotateur 2, annotateur 3, {"emotion", "sentiment"}] :
                # la dernière entrée est l'étiquette finale (même lecture que le script officiel
                # emowoz.py : a['emotion'][3]["emotion"] pour i pair).
                if k % 2:
                    continue
                finale = [e for e in tour.get("emotion") or [] if "emotion" in e]
                if not finale:
                    continue
                emo = finale[-1]["emotion"]
                if not isinstance(emo, int) or emo < 0:
                    continue
                tours.append(dict(texte=tour["text"].strip(), emotion=emo, dialogue=did, tour=k))

    tous = Counter(t["emotion"] for t in tours)
    print("Tours utilisateur (train) par émotion :",
          ", ".join(f"{NOMS[e]}={n}" for e, n in sorted(tous.items())))

    rng = random.Random(42)
    pos = [t for t in tours if t["emotion"] in FRUSTRATION]
    neg = [t for t in tours if t["emotion"] not in FRUSTRATION]
    neg = rng.sample(neg, min(len(pos), len(neg)))   # tirage uniforme = répartition naturelle
    lignes = [dict(texte=t["texte"], frustration=int(t["emotion"] in FRUSTRATION),
                   emotion=NOMS[t["emotion"]], dialogue=t["dialogue"]) for t in pos + neg]
    rng.shuffle(lignes)
    with open(SORTIE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["texte", "frustration", "emotion", "dialogue"])
        w.writeheader()
        w.writerows(lignes)
    print(f"{len(lignes)} tours retenus ({len(pos)} frustrés, {len(neg)} non frustrés) → "
          f"{SORTIE.relative_to(ROOT)}")
    print("Répartition retenue :", Counter(l["emotion"] for l in lignes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
