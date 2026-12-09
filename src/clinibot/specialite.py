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
        """Recrée le MLP à partir du fichier sauvegardé (architecture + poids + seuil)."""
        # Imports tardifs : torch est lourd, on ne le charge que si le classifieur est utilisé.
        import torch
        from .training import MLP
        # map_location="cpu" : le modèle se charge même sans carte graphique.
        # weights_only=False : le fichier contient aussi des listes/dictionnaires (codes, couches),
        # pas seulement des tenseurs ; c'est notre propre fichier, donc digne de confiance.
        d = torch.load(chemin, map_location="cpu", weights_only=False)
        self.seuil = float(d["seuil"])                  # probabilité minimale choisie sur la validation
        self.codes: list[str] = list(d["codes"])        # ordre des 20 spécialités = ordre des sorties
        self.embeddings = d.get("embeddings", MODELE_EMB)  # nom du modèle d'embeddings utilisé à l'entraînement
        # On reconstruit exactement la même architecture qu'à l'entraînement…
        self.modele = MLP(d["dim"], tuple(d["couches"]), d["dropout"], len(self.codes))
        # …puis on y recopie les poids appris.
        self.modele.load_state_dict(d["etat"])
        self.modele.eval()   # mode évaluation : désactive le dropout

    def probas(self, texte: str) -> dict[str, float]:
        """Probabilité de chaque spécialité pour `texte` : {"CARD": 0.02, "MG": 0.91, …}."""
        from .training import predire_proba
        # encoder() transforme la phrase en vecteur de 384 nombres ; [0] : une seule phrase en entrée.
        p = predire_proba(self.modele, encoder([texte], cache=False, modele=self.embeddings))[0]
        # zip associe chaque code à sa probabilité ; map(float, …) convertit les nombres numpy.
        return dict(zip(self.codes, map(float, p)))

    def __call__(self, texte: str) -> tuple[str, float]:
        """(spécialité la plus probable, sa probabilité)."""
        p = self.probas(texte)
        # max(dict, key=dict.get) : la clé dont la valeur est la plus grande (argmax).
        code = max(p, key=p.get)
        return code, p[code]
