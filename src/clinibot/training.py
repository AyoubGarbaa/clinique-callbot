"""Entraînement d'un petit MLP sur des embeddings gelés (modèle 1, réutilisé par les modèles 2 et 3).

Les embeddings (sentence-transformers) sont calculés UNE fois et ne bougent plus : seul le MLP
apprend. Il a peu de paramètres (384×128 + 128 ≈ 50 000), ce qui limite le surapprentissage
sur quelques centaines de phrases.

    entrée (384) → [Dense(h, ReLU) → Dropout(p)] × len(couches) → Dense(1) → sigmoïde
    multi-classe (modèles 2, 3) :                                   → Dense(K) → softmax

Choix :
- Perte : entropie croisée binaire pondérée par classe (pos_weight = n_neg / n_pos), pour que la
  classe minoritaire pèse autant que l'autre si le jeu est déséquilibré.
- Multi-classe (n_classes = K > 1) : entropie croisée pondérée par classe (n / (K × n_classe)),
  même logique ; probabilités par softmax ; la grille note le F1 MACRO de validation (argmax).
- Optimiseur Adam ; weight decay = pénalité L2 sur les poids.
- Early stopping : à chaque époque, on mesure la perte de validation ; on garde les poids de la
  meilleure époque et on s'arrête après `patience` époques sans amélioration.
- Courbes : la perte et l'accuracy d'entraînement sont remesurées en fin d'époque en mode
  évaluation (sans dropout), pour être comparables à celles de validation.
- Graine fixe (torch, numpy, random) : deux lancements donnent le même résultat.
"""
from __future__ import annotations

import copy
import itertools
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

# 0,30 ; 0,35 ; … ; 0,70. La borne 0.701 (et non 0.70) garantit que 0,70 est inclus malgré
# les erreurs d'arrondi des flottants ; np.round(…, 2) nettoie les valeurs (0.35000000001 → 0.35).
SEUILS = np.round(np.arange(0.30, 0.701, 0.05), 2)   # seuil de décision choisi sur la validation

# Grille d'hyperparamètres : 3 × 2 × 3 × 3 × 2 = 108 configurations essayées.
GRILLE = {
    "lr": [1e-2, 1e-3, 1e-4],
    "batch": [16, 32],
    "couches": [(64,), (128,), (128, 64)],
    "dropout": [0.2, 0.3, 0.5],
    "weight_decay": [0.0, 1e-4],
}


# frozen=True : objet non modifiable après création (et utilisable comme clé de dict).
@dataclass(frozen=True)
class Config:
    """Une combinaison d'hyperparamètres."""
    lr: float
    batch: int
    couches: tuple
    dropout: float
    weight_decay: float
    max_epoques: int = 100
    patience: int = 10

    def nom(self) -> str:
        """Nom court et lisible de la configuration (pour les journaux et les tableaux)."""
        c = "-".join(map(str, self.couches))   # (128, 64) → « 128-64 »
        # :g = format court des nombres (0.001 → « 0.001 », 0.0 → « 0 »).
        return f"lr={self.lr:g} b={self.batch} h=[{c}] d={self.dropout} wd={self.weight_decay:g}"


def configs(grille: dict = GRILLE) -> list[Config]:
    """Toutes les combinaisons de la grille (produit cartésien), sous forme de Config."""
    cles = list(grille)
    # itertools.product(*listes) énumère toutes les combinaisons (une valeur prise dans chaque liste) ;
    # zip(cles, v) associe chaque nom d'hyperparamètre à sa valeur, puis Config(**dict) les passe en arguments nommés.
    return [Config(**dict(zip(cles, v))) for v in itertools.product(*grille.values())]


def fixer_graine(graine: int) -> None:
    """Fixe le hasard des 3 bibliothèques utilisées : résultats reproductibles."""
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)


class MLP(nn.Module):
    """Perceptron multicouche : couches cachées (Linear → ReLU → Dropout) puis une couche de sortie."""

    def __init__(self, dim_entree: int, couches: tuple, dropout: float, n_sorties: int = 1):
        """dim_entree : taille de l'embedding (384) ; couches : tailles des couches cachées ;
        n_sorties : 1 (binaire, sigmoïde) ou K classes (softmax)."""
        super().__init__()
        self.n_sorties = n_sorties
        blocs, d = [], dim_entree
        for h in couches:
            # Couche dense d → h, activation ReLU (max(0, x)), puis dropout (neurones éteints au hasard).
            blocs += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h                       # la sortie de cette couche est l'entrée de la suivante
        blocs.append(nn.Linear(d, n_sorties))
        # nn.Sequential(*blocs) enchaîne les couches dans l'ordre de la liste.
        self.reseau = nn.Sequential(*blocs)

    def forward(self, x):            # logit(s) ; sigmoïde (binaire) ou softmax (K classes)
        """Calcule les logits (scores avant sigmoïde / softmax)."""
        z = self.reseau(x)
        # Binaire : forme (n, 1) → (n,) avec squeeze(-1), pour correspondre aux étiquettes 0/1.
        return z.squeeze(-1) if self.n_sorties == 1 else z


def n_parametres(modele: nn.Module) -> int:
    """Nombre total de poids appris par le modèle."""
    return sum(p.numel() for p in modele.parameters())   # numel = nombre d'éléments du tenseur


def _mesurer(modele, X, y, perte):
    """(perte, accuracy) du modèle sur (X, y), en mode évaluation (sans dropout ni gradient)."""
    modele.eval()
    with torch.no_grad():           # pas de calcul de gradient : plus rapide, moins de mémoire
        logits = modele(X)
        # Binaire : logit > 0 ⇔ sigmoïde > 0,5. Multi-classe : la classe au plus grand logit.
        pred = (logits > 0).float() if logits.dim() == 1 else logits.argmax(1)
        # .item() convertit un tenseur à une seule valeur en nombre Python.
        return perte(logits, y).item(), (pred == y).float().mean().item()


def entrainer(Xtr, ytr, Xva, yva, cfg: Config, graine: int = 42, n_classes: int = 1):
    """Entraîne un MLP avec early stopping. Renvoie (modèle aux meilleurs poids, historique).

    n_classes = 1 : binaire (étiquettes 0/1) ; n_classes = K : étiquettes 0 … K-1.
    """
    fixer_graine(graine)
    Xtr, Xva = torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(Xva, dtype=torch.float32)
    if n_classes == 1:
        ytr, yva = torch.as_tensor(ytr, dtype=torch.float32), torch.as_tensor(yva, dtype=torch.float32)
        n_pos = float(ytr.sum())
        # pos_weight = n_négatifs / n_positifs : une erreur sur un positif (rare) coûte plus cher.
        # max(n_pos, 1.0) évite une division par zéro s'il n'y a aucun positif.
        poids = torch.tensor((len(ytr) - n_pos) / max(n_pos, 1.0))
        # BCEWithLogitsLoss = sigmoïde + entropie croisée binaire, en une seule opération stable.
        perte = nn.BCEWithLogitsLoss(pos_weight=poids)
    else:
        ytr, yva = torch.as_tensor(ytr, dtype=torch.long), torch.as_tensor(yva, dtype=torch.long)
        # bincount compte les exemples de chaque classe ; clamp(min=1) évite la division par 0.
        n_k = torch.bincount(ytr, minlength=n_classes).float().clamp(min=1.0)
        # Poids de la classe k = n / (K × n_k) : une classe rare pèse plus lourd.
        perte = nn.CrossEntropyLoss(weight=len(ytr) / (n_classes * n_k))

    modele = MLP(Xtr.shape[1], cfg.couches, cfg.dropout, n_classes)
    opt = torch.optim.Adam(modele.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(graine)   # générateur dédié au mélange des lots

    hist = {"perte_train": [], "perte_val": [], "acc_train": [], "acc_val": []}
    # float("inf") : l'infini, pour que la première perte mesurée soit toujours « meilleure ».
    meilleure, meilleur_etat, sans_progres = float("inf"), None, 0
    for _ in range(cfg.max_epoques):
        modele.train()                                   # active le dropout
        ordre = torch.randperm(len(Xtr), generator=gen)  # exemples mélangés à chaque époque
        for i in range(0, len(Xtr), cfg.batch):
            idx = ordre[i:i + cfg.batch]                 # indices du mini-lot
            opt.zero_grad()                              # remet les gradients à zéro
            perte(modele(Xtr[idx]), ytr[idx]).backward()  # calcule la perte puis les gradients
            opt.step()                                   # met à jour les poids
        pt, at = _mesurer(modele, Xtr, ytr, perte)
        pv, av = _mesurer(modele, Xva, yva, perte)
        # zip(hist, …) parcourt les clés du dict dans l'ordre d'insertion : perte_train, perte_val, acc_train, acc_val.
        for k, v in zip(hist, (pt, pv, at, av)):
            hist[k].append(v)
        if pv < meilleure - 1e-4:          # amélioration d'au moins 0,0001
            # deepcopy : copie indépendante des poids (sinon elle changerait avec l'entraînement).
            meilleure, meilleur_etat, sans_progres = pv, copy.deepcopy(modele.state_dict()), 0
        else:
            sans_progres += 1
            if sans_progres >= cfg.patience:
                break                      # early stopping
    modele.load_state_dict(meilleur_etat)  # on revient aux poids de la meilleure époque
    modele.eval()
    hist["meilleure_epoque"] = int(np.argmin(hist["perte_val"])) + 1   # +1 : époques numérotées à partir de 1
    hist["epoques"] = len(hist["perte_val"])
    return modele, hist


def predire_proba(modele, X) -> np.ndarray:
    """Binaire : P(classe 1), forme (n,). Multi-classe : softmax, forme (n, K)."""
    modele.eval()
    with torch.no_grad():
        z = modele(torch.as_tensor(X, dtype=torch.float32))
        # z.dim() == 1 → modèle binaire (sigmoïde) ; sinon softmax sur l'axe des classes (1).
        return (torch.sigmoid(z) if z.dim() == 1 else torch.softmax(z, 1)).numpy()


def f1_macro(y, pred, n_classes: int) -> float:
    """Moyenne des F1 par classe (chaque spécialité compte autant, quelle que soit sa taille)."""
    y, pred = np.asarray(y), np.asarray(pred)
    # Pour chaque classe k : problème binaire « k contre le reste », puis moyenne des F1.
    return float(np.mean([scores((y == k).astype(int), (pred == k).astype(int))["f1"]
                          for k in range(n_classes)]))


def scores(y, pred) -> dict:
    """Précision, rappel, F1 et accuracy d'une prédiction binaire."""
    y, pred = np.asarray(y), np.asarray(pred)
    # & = « et » élément par élément sur des tableaux de booléens ; .sum() compte les True.
    vp = int(((pred == 1) & (y == 1)).sum())   # vrais positifs
    fp = int(((pred == 1) & (y == 0)).sum())   # faux positifs (fausses alertes)
    fn = int(((pred == 0) & (y == 1)).sum())   # faux négatifs (frustrations ratées)
    p = vp / (vp + fp) if vp + fp else 0.0
    r = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0   # moyenne harmonique de p et r
    return {"precision": p, "rappel": r, "f1": f1, "accuracy": float((pred == y).mean())}


def choisir_seuil(y, proba, seuils=SEUILS) -> tuple[float, float]:
    """Seuil de 0,30 à 0,70 qui maximise le F1 ; à égalité, le plus proche de 0,5."""
    # Tuples (F1, −distance à 0,5, seuil) : max() compare d'abord le F1, puis préfère la plus
    # petite distance à 0,5 (le « − » transforme « plus petit » en « plus grand »).
    res = [(scores(y, (proba >= s).astype(int))["f1"], -abs(s - 0.5), float(s)) for s in seuils]
    f1, _, s = max(res)
    return s, f1


def recherche_grille(Xtr, ytr, Xva, yva, grille: dict = GRILLE, graine: int = 42,
                     afficher=print, n_classes: int = 1) -> list[dict]:
    """Essaie chaque configuration ; la note est le F1 de validation au meilleur seuil
    (binaire) ou le F1 macro de validation par argmax (multi-classe, « seuil » vide).

    À égalité de F1, on préfère la plus faible perte de validation (modèle mieux calibré).
    """
    essais = []
    liste = configs(grille)
    for k, cfg in enumerate(liste, 1):              # enumerate(…, 1) : numérotation à partir de 1
        modele, hist = entrainer(Xtr, ytr, Xva, yva, cfg, graine, n_classes)
        proba = predire_proba(modele, Xva)
        if n_classes == 1:
            seuil, f1 = choisir_seuil(yva, proba)
        else:
            seuil, f1 = None, f1_macro(yva, proba.argmax(1), n_classes)
        # {**asdict(cfg), …} : copie tous les champs de la config puis ajoute / remplace des clés.
        # Les valeurs train sont prises à la MEILLEURE époque (indice meilleure_epoque − 1).
        e = {**asdict(cfg), "couches": "-".join(map(str, cfg.couches)),
             "f1_val": round(f1, 4), "seuil": seuil,
             "perte_val": round(min(hist["perte_val"]), 4),
             "perte_train": round(hist["perte_train"][hist["meilleure_epoque"] - 1], 4),
             "acc_train": round(hist["acc_train"][hist["meilleure_epoque"] - 1], 4),
             "acc_val": round(hist["acc_val"][hist["meilleure_epoque"] - 1], 4),
             "meilleure_epoque": hist["meilleure_epoque"], "epoques": hist["epoques"]}
        essais.append(e)
        if afficher and (k % 18 == 0 or k == len(liste)):   # message de progression toutes les 18 configs
            afficher(f"  {k}/{len(liste)} configurations essayées")
    # Meilleur F1 d'abord ; à égalité, plus faible perte de validation.
    essais.sort(key=lambda e: (-e["f1_val"], e["perte_val"]))
    return essais


def config_depuis(essai: dict) -> Config:
    """Recrée une Config à partir d'une ligne de résultats de la grille (ex. lue dans un CSV)."""
    return Config(lr=essai["lr"], batch=int(essai["batch"]),
                  couches=tuple(int(c) for c in str(essai["couches"]).split("-")),   # « 128-64 » → (128, 64)
                  dropout=essai["dropout"], weight_decay=essai["weight_decay"])
