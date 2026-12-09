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
    # Vérifications : un groupe ne doit appartenir qu'à UNE catégorie (nunique = nb de valeurs distinctes)…
    if (df.groupby(col_groupe)[col_strat].nunique() > 1).any():
        raise ValueError(f"un groupe contient plusieurs valeurs de {col_strat}")
    # … et une catégorie ne doit avoir qu'UNE étiquette de frustration.
    if "frustration" in df and (df.groupby(col_strat)["frustration"].nunique() > 1).any():
        raise ValueError(f"une valeur de {col_strat} contient les deux étiquettes")
    rng = random.Random(graine)                 # générateur à graine fixe : découpage reproductible
    jeu = pd.Series("", index=df.index)         # le résultat, rempli catégorie par catégorie
    for _, d in df.groupby(col_strat):
        tailles = d.groupby(col_groupe).size()  # nombre de phrases dans chaque groupe
        groupes = sorted(tailles.index)         # tri d'abord, pour que le mélange soit reproductible
        rng.shuffle(groupes)
        groupes.sort(key=lambda g: -tailles[g])          # tri stable : l'ordre aléatoire départage
        # Nombre de phrases visé dans chaque jeu pour cette catégorie (ex. 0,70 × 40 = 28).
        cible = {"train": parts[0] * len(d), "val": parts[1] * len(d), "test": parts[2] * len(d)}
        mis = dict.fromkeys(cible, 0)           # {"train": 0, "val": 0, "test": 0}
        for g in groupes:
            # Le jeu le plus « en retard » (plus grand écart cible − déjà mis) reçoit le groupe.
            nom = max(cible, key=lambda j: cible[j] - mis[j])
            # Toutes les lignes du groupe g reçoivent le même jeu (pas de fuite entre jeux).
            jeu[d.index[d[col_groupe] == g]] = nom
            mis[nom] += tailles[g]
    return jeu


# ---------------------------------------------------------------------------
# Référence : règles / lexique
# ---------------------------------------------------------------------------
# Indices lexicaux d'agacement envers le système (texte normalisé : sans accents, minuscules).
# Les parenthèses suivies de « ? » rendent un morceau facultatif : « (ne )?(me )?comprenez rien ».
LEXIQUE = [
    r"(ne )?(me )?comprenez (vraiment )?rien", r"vous ne comprenez", r"mal compris", r"pas compris",
    r"deja dit", r"je (vous )?repete", r"repeter", r"(trois|3|quatre|dix) fois", r"encore une fois",
    r"(j en ai )?marre", r"ras le bol", r"robot", r"machine", r"repondeur", r"humain",
    r"(une )?vraie personne", r"raccroch\w*", r"nul(le)?", r"inutile", r"sert a rien",
    r"perdre (mon|un) temps", r"ca suffit", r"sourd", r"n importe quoi", r"c est pas possible",
    r"incroyable", r"toujours pas", r"attend(re|s|u|ez)?", r"ridicule", r"agacant", r"enervant",
    r"ma fhemt\w*", r"3awed\w*", r"3asba", r"barcha marat", r"9ole\w* (lek|lik)",
]
_LEXIQUE = compiler(LEXIQUE)


def regle_frustration(texte: str) -> int:
    """Référence par règles : 1 si un mot du lexique apparaît dans la phrase, sinon 0."""
    # search renvoie un objet Match ou None ; bool() → True/False ; int() → 1/0.
    return int(bool(_LEXIQUE.search(normaliser(texte))))


# ---------------------------------------------------------------------------
# Embeddings (gelés) avec cache disque
# ---------------------------------------------------------------------------
# Encodeurs déjà chargés, par nom de modèle : on ne recharge jamais deux fois le même (lent).
_encodeurs: dict = {}


def _charger_encodeur(modele: str = MODELE_EMB):
    """Le modèle sentence-transformers `modele`, chargé une seule fois puis réutilisé."""
    if modele not in _encodeurs:
        from sentence_transformers import SentenceTransformer   # import tardif : lourd
        _encodeurs[modele] = SentenceTransformer(modele, device="cpu")
    return _encodeurs[modele]


def encoder(textes: list[str], cache: bool = True, modele: str = MODELE_EMB) -> np.ndarray:
    """Embeddings normalisés (norme 1) ; mis en cache selon (modèle, textes)."""
    textes = [str(t) for t in textes]
    # Clé de cache = empreinte SHA-1 du couple (modèle, liste de textes) : si l'un change, la clé change.
    cle = hashlib.sha1(json.dumps([modele, textes], ensure_ascii=False).encode()).hexdigest()
    chemin = CACHE / f"{cle[:16]}.npy"
    if cache and chemin.exists():
        return np.load(chemin)                  # déjà calculé : lecture instantanée
    entrees = [PREFIXES.get(modele, "") + t for t in textes]
    # normalize_embeddings=True : chaque vecteur a une norme 1 (produit scalaire = cosinus).
    # La barre de progression n'apparaît que pour les gros lots (> 500 textes).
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
        """Recrée le MLP sauvegardé (architecture, poids, seuil choisi sur la validation)."""
        import torch
        from .training import MLP
        d = torch.load(chemin, map_location="cpu", weights_only=False)
        self.seuil = float(d["seuil"])
        self.embeddings = d.get("embeddings", MODELE_EMB)   # le modèle d'embeddings de l'entraînement
        # Pas de nombre de classes donné → sortie unique (sigmoïde, classification binaire).
        self.modele = MLP(d["dim"], tuple(d["couches"]), d["dropout"])
        self.modele.load_state_dict(d["etat"])
        self.modele.eval()                      # désactive le dropout pour la prédiction

    def proba(self, texte: str) -> float:
        """Probabilité (0 à 1) que la phrase exprime de la frustration envers le système."""
        from .training import predire_proba
        # cache=False : une phrase de patient n'est vue qu'une fois, inutile de l'écrire sur disque.
        return float(predire_proba(self.modele, encoder([texte], cache=False, modele=self.embeddings))[0])

    def __call__(self, texte: str) -> tuple[bool, float]:
        """(frustré ?, probabilité) ; « frustré » = probabilité ≥ seuil."""
        p = self.proba(texte)
        return p >= self.seuil, p
