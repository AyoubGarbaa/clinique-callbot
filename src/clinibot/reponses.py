"""Classifieur de RÉPONSES aux questions fermées (modèle 3) : oui · non · incertain · autre.

    réponse → embedding gelé (MiniLM, 384) → MLP → softmax sur 4 classes

Entraîné par scripts/train_reponses.py sur data/phrases/reponses.csv (scripts/build_reponses.py) ;
test externe : data/phrases/reponses_test.csv, écrit à la main, jamais utilisé pour entraîner.

Utilisé par l'agent À CHAQUE TOUR où il a posé une question fermée (« Je confirme ? », questions de
sécurité, « S'agit-il bien de ce patient ? », « Le patient est-il déjà venu ? »…), APRÈS les règles et
AVANT le LLM. Décision hybride (`comprendre_reponse`), fixée avant de voir le test :
    1. « incertain » du modèle (au-dessus du seuil) l'emporte, même si les règles ont lu oui / non :
       le doute va toujours dans le sens prudent (« aucune idée » contient « aucun », lu « non » par
       les règles) ;
    1 bis. « autre » du modèle (au-dessus du seuil) annule un « oui » des règles : « c'est où la clinique
       exactement ? » contient « exactement », lu « oui » par les règles. Même sens prudent : un oui
       refusé fait seulement reposer la question (ajouté après le premier test externe) ;
    2. sinon le oui / non des règles, s'il y en a un ;
    3. sinon le oui / non du modèle, au-dessus de son seuil ;
    4. sinon rien (la question est reposée, ou le LLM essaie s'il est configuré).
Garde-fous appliqués par l'agent (agent.py) : aux questions de SÉCURITÉ (grossesse, stimulateur…),
un « non » du modèle seul n'est jamais accepté (il faut un « non » des règles), et « incertain »
transfère à un membre de l'équipe.
"""
from __future__ import annotations

from pathlib import Path

from .frustration import MODELE_EMB, ROOT, encoder

FICHIER_MODELE = ROOT / "models" / "reponses_mlp.pt"
CLASSES = ["oui", "non", "incertain", "autre"]


class ClassifieurReponses:
    """Charge le MLP entraîné par scripts/train_reponses.py (models/reponses_mlp.pt)."""

    def __init__(self, chemin: Path = FICHIER_MODELE):
        """Recrée le MLP sauvegardé : architecture, poids, ordre des classes, seuil de confiance."""
        import torch                     # import tardif : torch est lourd
        from .training import MLP
        d = torch.load(chemin, map_location="cpu", weights_only=False)
        self.seuil = float(d["seuil"])
        self.codes: list[str] = list(d["codes"])
        self.embeddings = d.get("embeddings", MODELE_EMB)
        self.modele = MLP(d["dim"], tuple(d["couches"]), d["dropout"], len(self.codes))
        self.modele.load_state_dict(d["etat"])
        self.modele.eval()

    def probas(self, texte: str) -> dict[str, float]:
        """Probabilité de chaque classe : {"oui": 0.93, "non": 0.02, …}."""
        from .training import predire_proba
        p = predire_proba(self.modele, encoder([texte], cache=False, modele=self.embeddings))[0]
        return dict(zip(self.codes, map(float, p)))

    def __call__(self, texte: str) -> tuple[str, float]:
        """(classe la plus probable, sa probabilité)."""
        p = self.probas(texte)
        code = max(p, key=p.get)
        return code, p[code]


def comprendre_reponse(oui_non_regles: str | None, classe: str | None, proba: float | None,
                       seuil: float) -> tuple[str | None, str]:
    """Décision hybride (voir l'en-tête) → (« oui » · « non » · « incertain » · None, qui a décidé).

    classe / proba : sortie du modèle (None si pas de modèle)."""
    sur = classe is not None and proba is not None and proba >= seuil
    if sur and classe == "incertain":
        return "incertain", "modele"
    if sur and classe == "autre" and oui_non_regles == "oui":
        return None, "modele"
    if oui_non_regles is not None:
        return oui_non_regles, "regles"
    if sur and classe in ("oui", "non"):
        return classe, "modele"
    return None, "aucun"
