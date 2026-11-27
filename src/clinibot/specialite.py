"""Classifieur de spécialité (modèle 2, étape 7) — utilisé par le Bot sous GARDE.

    texte → embedding gelé (MiniLM, 384) → MLP → softmax sur 20 spécialités

Seul, ce modèle choisit un spécialiste à partir de symptômes (« mal au ventre depuis trois
jours » → gastro-entérologie à 0,87), ce que le projet interdit. Le Bot ne s'en sert donc que
d'une façon : quand le gazetteer ne reconnaît RIEN, une prédiction « MG » sûre (≥ seuil) devient
une proposition de médecine générale. Il n'ajoute jamais une spécialité que le patient n'a pas
nommée. Détails et chiffres : results/specialites_resume.md, docs/resumes/etape_7.md.
"""
from __future__ import annotations

from pathlib import Path

from .frustration import MODELE_EMB, ROOT, encoder

FICHIER_MODELE = ROOT / "models" / "specialite_mlp.pt"


class ClassifieurSpecialite:
    """Charge le MLP entraîné par scripts/train_specialites.py (models/specialite_mlp.pt)."""

    def __init__(self, chemin: Path = FICHIER_MODELE):
        import torch
        from .training import MLP
        d = torch.load(chemin, map_location="cpu", weights_only=False)
        self.seuil = float(d["seuil"])
        self.codes: list[str] = list(d["codes"])
        self.embeddings = d.get("embeddings", MODELE_EMB)
        self.modele = MLP(d["dim"], tuple(d["couches"]), d["dropout"], len(self.codes))
        self.modele.load_state_dict(d["etat"])
        self.modele.eval()

    def probas(self, texte: str) -> dict[str, float]:
        from .training import predire_proba
        p = predire_proba(self.modele, encoder([texte], cache=False, modele=self.embeddings))[0]
        return dict(zip(self.codes, map(float, p)))

    def __call__(self, texte: str) -> tuple[str, float]:
        """(spécialité la plus probable, sa probabilité)."""
        p = self.probas(texte)
        code = max(p, key=p.get)
        return code, p[code]
