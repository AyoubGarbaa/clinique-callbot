"""Classifieur de PRESTATION (modèle 4) : phrase → une des 181 prestations du catalogue.

    phrase → embedding gelé (MiniLM, 384) → MLP → softmax sur 181 prestations

Entraîné par scripts/train_prestations.py sur data/phrases/prestations.csv (scripts/build_prestations.py),
jamais sur un mot-clé de symptôme. Utilisé par le Bot niveau 1 (bot.py) À LA PLACE de la recherche
floue : correspondance exacte des mots-clés d'abord, puis le modèle. Les règles de sécurité du Bot
passent AVANT lui (symptômes seuls → médecine générale ; laboratoire / imagerie / kiné sans acte
précis → question), et ses propositions passent par la même confiance que la recherche floue
(paires confondables, candidat proche → question plutôt que deviner).
"""
from __future__ import annotations

from pathlib import Path

from .frustration import MODELE_EMB, ROOT, encoder

FICHIER_MODELE = ROOT / "models" / "prestation_mlp.pt"


class ClassifieurPrestation:
    """Charge le MLP entraîné par scripts/train_prestations.py (models/prestation_mlp.pt)."""

    def __init__(self, chemin: Path = FICHIER_MODELE):
        """Recrée le MLP sauvegardé : architecture, poids, liste des prestations, seuil de confiance."""
        import torch                     # import tardif : torch est lourd
        from .training import MLP
        d = torch.load(chemin, map_location="cpu", weights_only=False)
        self.seuil = float(d["seuil"])
        self.codes: list[str] = list(d["codes"])
        self.embeddings = d.get("embeddings", MODELE_EMB)
        self.modele = MLP(d["dim"], tuple(d["couches"]), d["dropout"], len(self.codes))
        self.modele.load_state_dict(d["etat"])
        self.modele.eval()

    def top(self, texte: str, k: int = 5) -> list[tuple[str, float]]:
        """Les k prestations les plus probables : [(identifiant, probabilité), …], la plus probable d'abord."""
        from .training import predire_proba
        p = predire_proba(self.modele, encoder([texte], cache=False, modele=self.embeddings))[0]
        ordre = p.argsort()[::-1][:k]                 # indices triés par probabilité décroissante
        return [(self.codes[i], float(p[i])) for i in ordre]
