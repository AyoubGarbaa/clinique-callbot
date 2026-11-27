"""Sécurité — garde contre les avis médicaux dans le texte produit par un LLM.

Le prompt INTERDIT tout avis médical, mais un prompt ne garantit rien : chaque réponse du LLM
passe par `contient_avis_medical` avant d'être lue au patient. Si elle est signalée, elle est
jetée et remplacée par un message fixe + transfert humain. Les messages FIXES de l'agent
(consignes de préparation tirées du catalogue : « venez à jeun ») ne passent pas par ici :
ce sont des consignes logistiques écrites à l'avance, pas des avis.

Les motifs visent large : une fausse alerte coûte un transfert, un avis médical lu au patient
coûte bien plus.
"""
from __future__ import annotations

import re

from .texte import compiler, normaliser

_ = r"(?:\w+ ){0,3}"

MOTIFS_AVIS = [
    # médicaments et doses
    r"\d+ ?(?:mg|ml|g|gouttes?|comprimes?|gelules?|cachets?|unites?)",
    r"paracetamol\w*", r"ibuprofene\w*", r"doliprane", r"aspirine", r"efferalgan", r"dafalgan",
    r"antibiotiques?", r"anti ?inflammatoires?", r"antalgiques?", r"cortisone", r"sirop",
    r"(?:prenez|prends|prendre|evitez|arretez|continuez|augmentez|diminuez) {_}"
    r"(?:medicament|traitement|comprime|dose|insuline|antibiotique|cachet|pilule)\w*",
    r"(?:ne prenez|n arretez) (?:pas|jamais)",
    # jugement de gravité ou de normalité
    rf"(?:c est|ce n est|ca n est|cela n est|ce n est probablement|ce n est sans doute) {_}"
    r"(?:pas )?(?:grave|normal|dangereux|benin|inquietant|serieux|alarmant|rien)",
    r"(?:pas|rien) de quoi (?:s|vous) inquieter", r"ne vous inquietez pas",
    r"(?:ca|cela|ce) (?:peut|pourrait) (?:attendre|etre)",
    # diagnostic
    rf"vous (?:avez|souffrez) {_}(?:probablement|surement|sans doute|peut etre)",
    rf"(?:c est|ca ressemble a|il s agit) {_}(?:probablement|surement|sans doute|peut etre|d une|d un)",
    r"(?:symptomes?|signes?) (?:de|d un|d une) \w+",
    # orientation médicale à partir de symptômes
    r"je vous (?:conseille|recommande|suggere) de (?:voir|consulter|prendre|faire)",
    rf"(?:vous devriez|il faut|il faudrait) {_}(?:consulter|voir) {_}"
    r"(?:cardiologue|dermatologue|neurologue|gastro\w*|specialiste|pneumologue|urologue|rhumatologue)",
    r"allez aux urgences",
]
_RX = compiler(MOTIFS_AVIS)


def contient_avis_medical(texte: str) -> list[str]:
    """Extraits qui ressemblent à un avis médical (liste vide = rien trouvé)."""
    return [m.group(0) for m in _RX.finditer(normaliser(texte or ""))]


MSG_HORS_PERIMETRE = ("Je ne peux pas répondre aux questions médicales. Je vous transfère à un "
                      "membre de l'équipe qui pourra vous aider.")
