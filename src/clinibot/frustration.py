"""Détecteur de frustration envers le système (modèle 1, WP5).

    texte → embedding multilingue gelé (384) → MLP → probabilité → ≥ seuil ⇒ frustration

Frustration = le patient est agacé PAR LE ROBOT ou l'appel (incompréhension, répétition, attente,
sarcasme…). L'inquiétude pour sa santé, la colère contre sa maladie ou la frustration envers
autre chose (embouteillages…) ne sont PAS de la frustration : le détecteur doit les laisser passer,
sinon chaque patient anxieux serait transféré à tort.

Ce module contient aussi :
- `decouper` : découpage 70 / 15 / 15 stratifié et PAR GROUPE (les variantes d'une même phrase
  restent du même côté, sinon le test mesurerait de la mémorisation) ;
- `regle_frustration` : la référence « règles / lexique » de la comparaison ;
- `encoder` : embeddings avec cache disque (models/, non versionné).
"""
from __future__ import annotations

import hashlib
import re
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from .texte import compiler, normaliser

ROOT = Path(__file__).resolve().parents[2]
MODELE_EMB = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Certains modèles demandent un préfixe devant chaque texte (consigne de leurs auteurs).
PREFIXES = {"intfloat/multilingual-e5-small": "query: ", "intfloat/multilingual-e5-base": "query: "}
CACHE = ROOT / "models" / "embeddings"
FICHIER_MODELE = ROOT / "models" / "frustration_mlp.pt"


# ---------------------------------------------------------------------------
# Découpage
# ---------------------------------------------------------------------------
def decouper(df: pd.DataFrame, graine: int = 42, parts=(0.70, 0.15, 0.15),
             col_strat: str = "categorie", col_groupe: str = "groupe") -> pd.Series:
    """Renvoie une série « train » / « val » / « test » alignée sur df.

    Stratifié par CATÉGORIE (inquiétude, colère contre la maladie, sarcasme…), pas seulement par
    étiquette 0/1 : sinon tous les groupes d'une catégorie difficile peuvent tomber dans le train,
    et le test ne mesure plus les fausses alertes sur l'inquiétude. Chaque catégorie a une seule
    étiquette, donc l'étiquette est stratifiée aussi.
    Pour chaque catégorie, les groupes sont mélangés (graine fixe), puis rangés du plus grand au
    plus petit ; chacun va dans le jeu le plus EN RETARD sur sa cible (cible − phrases déjà mises).
    Un simple remplissage « train jusqu'à 70 %, puis val… » déborde avec des groupes de 9 phrases
    et laisse le test presque vide (6 % au lieu de 15 %).
    """
    if (df.groupby(col_groupe)[col_strat].nunique() > 1).any():
        raise ValueError(f"un groupe contient plusieurs valeurs de {col_strat}")
    if "frustration" in df and (df.groupby(col_strat)["frustration"].nunique() > 1).any():
        raise ValueError(f"une valeur de {col_strat} contient les deux étiquettes")
    rng = random.Random(graine)
    jeu = pd.Series("", index=df.index)
    for _, d in df.groupby(col_strat):
        tailles = d.groupby(col_groupe).size()
        groupes = sorted(tailles.index)
        rng.shuffle(groupes)
        groupes.sort(key=lambda g: -tailles[g])          # tri stable : l'ordre aléatoire départage
        cible = {"train": parts[0] * len(d), "val": parts[1] * len(d), "test": parts[2] * len(d)}
        mis = dict.fromkeys(cible, 0)
        for g in groupes:
            nom = max(cible, key=lambda j: cible[j] - mis[j])
            jeu[d.index[d[col_groupe] == g]] = nom
            mis[nom] += tailles[g]
    return jeu


# ---------------------------------------------------------------------------
# Référence : règles / lexique
# ---------------------------------------------------------------------------
# Indices lexicaux d'agacement envers le système (texte normalisé : sans accents, minuscules).
LEXIQUE = [
    r"(ne )?(me )?comprenez (vraiment )?rien", r"vous ne comprenez", r"mal compris", r"pas compris",
    r"deja dit", r"je (vous )?repete", r"repeter", r"(trois|3|quatre|dix) fois", r"encore une fois",
    r"(j en ai )?marre", r"ras le bol", r"robot", r"machine", r"repondeur", r"humain",
    r"(une )?vraie personne", r"raccroch\w*", r"nul(le)?", r"inutile", r"sert a rien",
    r"perdre (mon|un) temps", r"ca suffit", r"sourd", r"n importe quoi", r"c est pas possible",
    r"incroyable", r"toujours pas", r"attend(re|s|u|ez)?", r"ridicule", r"agacant", r"enervant",
    r"ma fhemt\w*", r"3awed\w*", r"3asba", r"barcha marat", r"9ole\w* (lek|lik)",
    # darija en lettres arabes (extension dialecte)
    r"ما (?:\w+ )?(?:فهمت|تفهم|فهمتش|تفهمش|فهمتني|تفهمني)\w*", r"\w*(?:نعاود|عاودت|نعاودلك|عاودتلك)\w*",
    r"(?:ثاني|ثالث|رابع|عشره) مره", r"برشا مرات", r"روبو\w*", r"ماكينه", r"يزي\w*",
    r"\w*(?:تضيع|ضيعت|ضيعتلي)\w* (?:\w+ )?وقت\w*", r"\w*(?:نسكر|سكرت|نقطع) (?:\w+ )?(?:ال)?(?:تليفون|تيليفون|خط)\w*",
    r"قعدت (?:\w+ )?نستن\w*", r"(?:ما فما|حتى) حد (?:ما )?\w*(?:يجاوب|جاوب|جاوبني)\w*",
    r"مالا خدمه", r"حشومه", r"كل مره نفس الشي",
]
_LEXIQUE = compiler(LEXIQUE)
_ARABE = re.compile(r"[؀-ۿ]")


def regle_frustration(texte: str) -> int:
    return int(bool(_LEXIQUE.search(normaliser(texte))))


# ---------------------------------------------------------------------------
# Embeddings (gelés) avec cache disque
# ---------------------------------------------------------------------------
_encodeurs: dict = {}


def _charger_encodeur(modele: str = MODELE_EMB):
    if modele not in _encodeurs:
        from sentence_transformers import SentenceTransformer
        _encodeurs[modele] = SentenceTransformer(modele, device="cpu")
    return _encodeurs[modele]


def encoder(textes: list[str], cache: bool = True, modele: str = MODELE_EMB) -> np.ndarray:
    """Embeddings normalisés (norme 1) ; mis en cache selon (modèle, textes)."""
    textes = [str(t) for t in textes]
    cle = hashlib.sha1(json.dumps([modele, textes], ensure_ascii=False).encode()).hexdigest()
    chemin = CACHE / f"{cle[:16]}.npy"
    if cache and chemin.exists():
        return np.load(chemin)
    entrees = [PREFIXES.get(modele, "") + t for t in textes]
    X = _charger_encodeur(modele).encode(entrees, batch_size=64, convert_to_numpy=True,
                                         normalize_embeddings=True, show_progress_bar=len(textes) > 500)
    X = X.astype(np.float32)
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(chemin, X)
    return X


# ---------------------------------------------------------------------------
# Détecteur utilisé par le pipeline
# ---------------------------------------------------------------------------
class DetecteurFrustration:
    """Charge le MLP entraîné par scripts/train_frustration.py (models/frustration_mlp.pt)."""

    def __init__(self, chemin: Path = FICHIER_MODELE):
        import torch
        from .training import MLP
        d = torch.load(chemin, map_location="cpu", weights_only=False)
        self.seuil = float(d["seuil"])
        self.embeddings = d.get("embeddings", MODELE_EMB)   # le modèle d'embeddings de l'entraînement
        self.modele = MLP(d["dim"], tuple(d["couches"]), d["dropout"])
        self.modele.load_state_dict(d["etat"])
        self.modele.eval()

    def proba(self, texte: str) -> float:
        from .training import predire_proba
        return float(predire_proba(self.modele, encoder([texte], cache=False, modele=self.embeddings))[0])

    def __call__(self, texte: str) -> tuple[bool, float]:
        # Extension dialecte : sur le darija en LETTRES ARABES, le MLP n'est pas fiable (entraîné
        # sans aucune phrase en lettres arabes ; mesuré : 27 fausses alertes sur 66 phrases calmes de
        # holdout_darija_ar, à l'aveugle). On n'y utilise que le lexique, jusqu'à un réentraînement.
        if _ARABE.search(texte or ""):
            r = bool(regle_frustration(texte))
            return r, float(r)
        p = self.proba(texte)
        return p >= self.seuil, p
