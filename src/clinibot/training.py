"""Entraînement d'un petit MLP sur des embeddings gelés (modèle 1, réutilisé par le modèle 2).

Les embeddings (sentence-transformers) sont calculés UNE fois et ne bougent plus : seul le MLP
apprend. Il a peu de paramètres (384×128 + 128 ≈ 50 000), ce qui limite le surapprentissage
sur quelques centaines de phrases.

    entrée (384) → [Dense(h, ReLU) → Dropout(p)] × len(couches) → Dense(1) → sigmoïde
    multi-classe (modèle 2) :                                   → Dense(K) → softmax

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

SEUILS = np.round(np.arange(0.30, 0.701, 0.05), 2)   # seuil de décision choisi sur la validation

GRILLE = {
    "lr": [1e-2, 1e-3, 1e-4],
    "batch": [16, 32],
    "couches": [(64,), (128,), (128, 64)],
    "dropout": [0.2, 0.3, 0.5],
    "weight_decay": [0.0, 1e-4],
}


@dataclass(frozen=True)
class Config:
    lr: float
    batch: int
    couches: tuple
    dropout: float
    weight_decay: float
    max_epoques: int = 100
    patience: int = 10

    def nom(self) -> str:
        c = "-".join(map(str, self.couches))
        return f"lr={self.lr:g} b={self.batch} h=[{c}] d={self.dropout} wd={self.weight_decay:g}"


def configs(grille: dict = GRILLE) -> list[Config]:
    cles = list(grille)
    return [Config(**dict(zip(cles, v))) for v in itertools.product(*grille.values())]


def fixer_graine(graine: int) -> None:
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)


class MLP(nn.Module):
    def __init__(self, dim_entree: int, couches: tuple, dropout: float, n_sorties: int = 1):
        super().__init__()
        self.n_sorties = n_sorties
        blocs, d = [], dim_entree
        for h in couches:
            blocs += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        blocs.append(nn.Linear(d, n_sorties))
        self.reseau = nn.Sequential(*blocs)

    def forward(self, x):            # logit(s) ; sigmoïde (binaire) ou softmax (K classes)
        z = self.reseau(x)
        return z.squeeze(-1) if self.n_sorties == 1 else z


def n_parametres(modele: nn.Module) -> int:
    return sum(p.numel() for p in modele.parameters())


def _mesurer(modele, X, y, perte):
    modele.eval()
    with torch.no_grad():
        logits = modele(X)
        pred = (logits > 0).float() if logits.dim() == 1 else logits.argmax(1)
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
        poids = torch.tensor((len(ytr) - n_pos) / max(n_pos, 1.0))
        perte = nn.BCEWithLogitsLoss(pos_weight=poids)
    else:
        ytr, yva = torch.as_tensor(ytr, dtype=torch.long), torch.as_tensor(yva, dtype=torch.long)
        n_k = torch.bincount(ytr, minlength=n_classes).float().clamp(min=1.0)
        perte = nn.CrossEntropyLoss(weight=len(ytr) / (n_classes * n_k))

    modele = MLP(Xtr.shape[1], cfg.couches, cfg.dropout, n_classes)
    opt = torch.optim.Adam(modele.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(graine)

    hist = {"perte_train": [], "perte_val": [], "acc_train": [], "acc_val": []}
    meilleure, meilleur_etat, sans_progres = float("inf"), None, 0
    for _ in range(cfg.max_epoques):
        modele.train()
        ordre = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr), cfg.batch):
            idx = ordre[i:i + cfg.batch]
            opt.zero_grad()
            perte(modele(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        pt, at = _mesurer(modele, Xtr, ytr, perte)
        pv, av = _mesurer(modele, Xva, yva, perte)
        for k, v in zip(hist, (pt, pv, at, av)):
            hist[k].append(v)
        if pv < meilleure - 1e-4:
            meilleure, meilleur_etat, sans_progres = pv, copy.deepcopy(modele.state_dict()), 0
        else:
            sans_progres += 1
            if sans_progres >= cfg.patience:
                break
    modele.load_state_dict(meilleur_etat)
    modele.eval()
    hist["meilleure_epoque"] = int(np.argmin(hist["perte_val"])) + 1
    hist["epoques"] = len(hist["perte_val"])
    return modele, hist


def predire_proba(modele, X) -> np.ndarray:
    """Binaire : P(classe 1), forme (n,). Multi-classe : softmax, forme (n, K)."""
    modele.eval()
    with torch.no_grad():
        z = modele(torch.as_tensor(X, dtype=torch.float32))
        return (torch.sigmoid(z) if z.dim() == 1 else torch.softmax(z, 1)).numpy()


def f1_macro(y, pred, n_classes: int) -> float:
    """Moyenne des F1 par classe (chaque spécialité compte autant, quelle que soit sa taille)."""
    y, pred = np.asarray(y), np.asarray(pred)
    return float(np.mean([scores((y == k).astype(int), (pred == k).astype(int))["f1"]
                          for k in range(n_classes)]))


def scores(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    vp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = vp / (vp + fp) if vp + fp else 0.0
    r = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "rappel": r, "f1": f1, "accuracy": float((pred == y).mean())}


def choisir_seuil(y, proba, seuils=SEUILS) -> tuple[float, float]:
    """Seuil de 0,30 à 0,70 qui maximise le F1 ; à égalité, le plus proche de 0,5."""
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
    for k, cfg in enumerate(liste, 1):
        modele, hist = entrainer(Xtr, ytr, Xva, yva, cfg, graine, n_classes)
        proba = predire_proba(modele, Xva)
        if n_classes == 1:
            seuil, f1 = choisir_seuil(yva, proba)
        else:
            seuil, f1 = None, f1_macro(yva, proba.argmax(1), n_classes)
        e = {**asdict(cfg), "couches": "-".join(map(str, cfg.couches)),
             "f1_val": round(f1, 4), "seuil": seuil,
             "perte_val": round(min(hist["perte_val"]), 4),
             "perte_train": round(hist["perte_train"][hist["meilleure_epoque"] - 1], 4),
             "acc_train": round(hist["acc_train"][hist["meilleure_epoque"] - 1], 4),
             "acc_val": round(hist["acc_val"][hist["meilleure_epoque"] - 1], 4),
             "meilleure_epoque": hist["meilleure_epoque"], "epoques": hist["epoques"]}
        essais.append(e)
        if afficher and (k % 18 == 0 or k == len(liste)):
            afficher(f"  {k}/{len(liste)} configurations essayées")
    essais.sort(key=lambda e: (-e["f1_val"], e["perte_val"]))
    return essais


def config_depuis(essai: dict) -> Config:
    return Config(lr=essai["lr"], batch=int(essai["batch"]),
                  couches=tuple(int(c) for c in str(essai["couches"]).split("-")),
                  dropout=essai["dropout"], weight_decay=essai["weight_decay"])
