"""Étape 6 (expérience) — Télécharge GoEmotions et le convertit en données de frustration (0/1).

GoEmotions (Demszky et al., ACL 2020, Google Research) : 58 000 VRAIS commentaires Reddit en
ANGLAIS, annotés par des humains en 27 émotions + neutre. Licence : Apache 2.0.
Source : https://huggingface.co/datasets/google-research-datasets/go_emotions (config « simplified »,
fichier parquet lu directement, sans exécuter de code tiers).

Pourquoi ce jeu (après AlloSat, introuvable sans demande aux auteurs, et TUNIZI, sans licence) :
il sépare l'AGACEMENT / la COLÈRE de la PEUR / NERVOSITÉ / TRISTESSE, la même frontière que notre
tâche (frustration = 1, inquiétude pour la santé = 0).

Correspondance :
    anger (2), annoyance (3) → 1          les 26 autres étiquettes → 0
    (fear, nervousness, sadness, grief → 0 : l'équivalent de notre « inquiétude »)
Limite : la colère de GoEmotions n'est PAS dirigée vers un système (Reddit, tous sujets), alors
qu'EmoWOZ l'est. Écart de tâche attendu.

On ne garde que les commentaires à UNE seule étiquette (pas d'ambiguïté), de la partie « train »
officielle, et UNIQUEMENT pour l'entraînement. Sous-échantillonnage comme EmoWOZ (graine 42) :
tous les commentaires positifs + autant de négatifs tirés au hasard (répartition naturelle).

Sortie : data/externe/goemotions/train.parquet  et  data/externe/goemotions_frustration.csv
Usage  : python scripts/build_goemotions.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
DOSSIER = ROOT / "data" / "externe" / "goemotions"
SORTIE = ROOT / "data" / "externe" / "goemotions_frustration.csv"
URL = ("https://huggingface.co/datasets/google-research-datasets/go_emotions/resolve/main/"
       "simplified/train-00000-of-00001.parquet")
NOMS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
        "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
        "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
        "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"]
FRUSTRATION = {"anger", "annoyance"}


def main() -> int:
    """Télécharge GoEmotions (train) puis le convertit en phrases étiquetées frustration 0/1."""
    DOSSIER.mkdir(parents=True, exist_ok=True)
    brut = DOSSIER / "train.parquet"
    if not brut.exists():
        print("Téléchargement de GoEmotions (train, simplified)…")
        req = urllib.request.Request(URL, headers={"User-Agent": "clinibot-etude"})
        with urllib.request.urlopen(req, timeout=120) as r:
            brut.write_bytes(r.read())
    df = pd.read_parquet(brut)
    print(f"{len(df)} commentaires (train)")
    df = df[df.labels.map(len) == 1].copy()
    df["emotion"] = df.labels.map(lambda l: NOMS[int(l[0])])
    df["frustration"] = df.emotion.isin(FRUSTRATION).astype(int)
    df["texte"] = df.text.str.strip()
    df = df[df.texte.str.len() > 0].drop_duplicates("texte")
    print(f"{len(df)} à une seule étiquette ; frustrés : {df.frustration.sum()}")

    pos = df[df.frustration == 1]
    neg = df[df.frustration == 0].sample(n=len(pos), random_state=42)
    out = pd.concat([pos, neg]).sample(frac=1, random_state=42)
    out[["texte", "frustration", "emotion", "id"]].to_csv(SORTIE, index=False)
    print(f"{len(out)} retenus ({len(pos)} frustrés) → {SORTIE.relative_to(ROOT)}")
    print("Émotions des non frustrés :", neg.emotion.value_counts().head(10).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
