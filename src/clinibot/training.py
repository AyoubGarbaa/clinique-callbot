"""Entraînement d'un petit MLP sur des embeddings gelés (modèle 1, réutilisé par le modèle 2).

Les embeddings (sentence-transformers) sont calculés UNE fois et ne bougent plus : seul le MLP
apprend. Il a peu de paramètres (384×128 + 128 ≈ 50 000), ce qui limite le surapprentissage
sur quelques centaines de phrases.

    entrée (384) → [Dense(h, ReLU) → Dropout(p)] × len(couches) → Dense(1) → sigmoïde

Choix :
- Perte : entropie croisée binaire pondérée par classe (pos_weight = n_neg / n_pos), pour que la
  classe minoritaire pèse autant que l'autre si le jeu est déséquilibré.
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
    def __init__(self, dim_entree: int, couches: tuple, dropout: float):
        super().__init__()
        blocs, d = [], dim_entree
        for h in couches:
            blocs += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        blocs.append(nn.Linear(d, 1))
        self.reseau = nn.Sequential(*blocs)

    def forward(self, x):            # renvoie le logit ; sigmoïde(logit) = probabilité
        return self.reseau(x).squeeze(-1)


def n_parametres(modele: nn.Module) -> int:
    return sum(p.numel() for p in modele.parameters())


def _mesurer(modele, X, y, perte):
    modele.eval()
    with torch.no_grad():
        logits = modele(X)
        return perte(logits, y).item(), ((logits > 0).float() == y).float().mean().item()


def entrainer(Xtr, ytr, Xva, yva, cfg: Config, graine: int = 42):
    """Entraîne un MLP avec early stopping. Renvoie (modèle aux meilleurs poids, historique)."""
    fixer_graine(graine)
    Xtr, Xva = torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(Xva, dtype=torch.float32)
    ytr, yva = torch.as_tensor(ytr, dtype=torch.float32), torch.as_tensor(yva, dtype=torch.float32)
    n_pos = float(ytr.sum())
    poids = torch.tensor((len(ytr) - n_pos) / max(n_pos, 1.0))
    perte = nn.BCEWithLogitsLoss(pos_weight=poids)

    modele = MLP(Xtr.shape[1], cfg.couches, cfg.dropout)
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
    modele.eval()
    with torch.no_grad():
        return torch.sigmoid(modele(torch.as_tensor(X, dtype=torch.float32))).numpy()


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
                     afficher=print) -> list[dict]:
    """Essaie chaque configuration ; la note est le F1 de validation au meilleur seuil.

    À égalité de F1, on préfère la plus faible perte de validation (modèle mieux calibré).
    """
    essais = []
    liste = configs(grille)
    for k, cfg in enumerate(liste, 1):
        modele, hist = entrainer(Xtr, ytr, Xva, yva, cfg, graine)
        proba = predire_proba(modele, Xva)
        seuil, f1 = choisir_seuil(yva, proba)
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
