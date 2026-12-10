"""Classifieur d'INTENTION (modèle 2) — qualification en 4 branches par un modèle entraîné.

    texte → embedding gelé (MiniLM, 384) → MLP → softmax sur 4 branches
            (nouveau_rdv · rdv_existant · info_generale · autre)

Entraîné par scripts/train_intentions.py sur data/phrases/intentions.csv (scripts/build_intentions.py).
Les 416 phrases annotées n'ont pas servi à l'entraînement : elles sont son test externe.

Utilisé par le Routeur au PREMIER tour, avec cinq garde-fous (`qualifier_avec_modele`) :
    1. les RÈGLES de la branche « autre » gardent le dernier mot : une question médicale, une demande
       de résultats ou d'un humain trouvée par les mots-clés est TOUJOURS transférée, quoi que dise
       le modèle (le principe directeur ne se confie pas à un modèle appris : voir le rapport, § 7.6) ;
    2. sous son seuil de confiance (choisi sur la validation), le modèle s'abstient et la décision
       des règles est gardée ;
    3. une phrase SANS mot utile (« euh », « allô », « bonjour ») reste aux règles (→ question
       fermée) : un softmax choisit toujours une des 4 branches, même pour une phrase vide de sens ;
    4. le modèle ne peut pas, SEUL, envoyer un appel vers « autre » (transfert) : seules les règles le
       peuvent. Le MLP avait appris que tout ce qui parle de santé ressemble à « autre » : « Je voudrais
       une analyse pour le sucre », « un créneau pour endocrino ? » partaient chez un humain (24 faux
       transferts sur les 391 phrases ; 0 avec ce garde-fou, accuracy 87,5 % → 93,6 %) ;
    5. une DEMANDE de rendez-vous reconnue par les règles (« examen de sang ») ne devient pas une
       question d'information sans aucun indice d'information (prix, horaires, « vous faites… ») :
       le modèle l'envoyait à la FAQ, qui répondait à côté (« durée des examens »). 4 phrases
       corrigées sur les 391, aucune dégradée ; test interne inchangé.
Les réponses courtes à la question fermée (« deux », « le premier ») restent traitées par les règles.
Pendant le dialogue (tours suivants), l'agent utilise les règles seules : le modèle a appris sur
des PREMIÈRES phrases, il n'a jamais vu de réponses courtes (« Adam Jaziri », « le mardi »).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .bot import _sans_outils
from .frustration import MODELE_EMB, ROOT, encoder
from .qualification import Qualification, qualifier

FICHIER_MODELE = ROOT / "models" / "intention_mlp.pt"


class ClassifieurIntention:
    """Charge le MLP entraîné par scripts/train_intentions.py (models/intention_mlp.pt)."""

    def __init__(self, chemin: Path = FICHIER_MODELE):
        """Recrée le MLP sauvegardé : architecture, poids, ordre des branches, seuil de confiance."""
        import torch                     # import tardif : torch est lourd
        from .training import MLP
        d = torch.load(chemin, map_location="cpu", weights_only=False)
        self.seuil = float(d["seuil"])
        self.codes: list[str] = list(d["codes"])            # ordre des 4 branches = ordre des sorties
        self.embeddings = d.get("embeddings", MODELE_EMB)
        self.modele = MLP(d["dim"], tuple(d["couches"]), d["dropout"], len(self.codes))
        self.modele.load_state_dict(d["etat"])
        self.modele.eval()                                   # désactive le dropout

    def probas(self, texte: str) -> dict[str, float]:
        """Probabilité de chaque branche : {"nouveau_rdv": 0.91, "autre": 0.02, …}."""
        from .training import predire_proba
        p = predire_proba(self.modele, encoder([texte], cache=False, modele=self.embeddings))[0]
        return dict(zip(self.codes, map(float, p)))

    def __call__(self, texte: str) -> tuple[str, float]:
        """(branche la plus probable, sa probabilité)."""
        p = self.probas(texte)
        code = max(p, key=p.get)          # argmax
        return code, p[code]


def qualifier_avec_modele(texte: str, classifieur: ClassifieurIntention) -> Qualification:
    """Qualification du 1er tour : le MODÈLE décide, sous les garde-fous décrits en tête de fichier.

    `source` dans le résultat dit qui a décidé : question_fermee · garde_regles · modele ·
    regles (modèle sous son seuil).
    """
    r = qualifier(texte)                                  # règles : toujours calculées (scores, indices)
    if r.source == "question_fermee":                     # « deux », « le premier » : réponse à la question fermée
        return r
    if r.branche == "autre":                              # garde-fou 1 : sécurité d'abord
        return replace(r, source="garde_regles")
    if not _sans_outils(texte):                           # garde-fou 3 : rien à classer (« euh »)
        return r
    code, p = classifieur(texte)
    if p < classifieur.seuil:                             # garde-fou 2 : le modèle n'est pas sûr
        return replace(r, proba_modele=round(p, 3), source="regles")
    if code == "autre":                                   # garde-fou 4 : seules les règles transfèrent
        return replace(r, proba_modele=round(p, 3), source="regles")
    # garde-fou 5 : demande de RDV reconnue par les règles, aucun indice d'information → pas de FAQ
    if code == "info_generale" and r.branche == "nouveau_rdv" and not r.scores.get("info_generale", 0):
        return replace(r, proba_modele=round(p, 3), source="regles")
    return replace(r, branche=code, ambigu=False, proba_modele=round(p, 3), source="modele")
