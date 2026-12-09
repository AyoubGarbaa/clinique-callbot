"""WP7 — Escalade : chaque transfert humain reçoit une CATÉGORIE, une PRIORITÉ et une FICHE.

Cahier des charges : « transfert humain à tout moment (demande, hors périmètre, question
médicale, audio inexploitable, frustration, ambiguïté, urgence) ». Les raisons internes de
l'agent (agent.py, routage.py, speech_gate.py) sont ramenées à ces catégories, plus trois
issues de la faisabilité et de la sécurité (questions fixes avant un acte, âge, agenda).

La FICHE est destinée à la personne qui reprend l'appel : elle contient les informations en
clair (nom, téléphone…), sinon il faudrait tout redemander au patient. Elle n'est JAMAIS écrite
dans les journaux (journal.py n'enregistre que la catégorie et des données masquées).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

# catégorie → (libellé lu par l'opérateur, priorité)
CATEGORIES = {
    "urgence": ("Urgence vitale signalée : script d'urgence lu", "immediate"),
    "demande": ("Le patient demande à parler à quelqu'un", "normale"),
    "question_medicale": ("Question médicale ou hors du périmètre (aucune réponse donnée)", "normale"),
    "frustration": ("Patient agacé par le système", "haute"),
    "ambiguite": ("Demande non comprise après plusieurs essais", "normale"),
    "audio_inexploitable": ("Audio inexploitable (bruit, silence, coupure)", "normale"),
    "securite_acte": ("Réponse « oui » à une question de sécurité avant un acte", "haute"),
    "faisabilite": ("Rendez-vous impossible tel quel (âge, agenda complet)", "normale"),
    "rdv_introuvable": ("Rendez-vous existant introuvable", "normale"),
    "langue": ("Le patient ne parle pas français (dialecte ou arabe)", "normale"),
    "autre": ("Transfert", "normale"),
}

# Raison technique interne (écrite par les autres modules) → catégorie du cahier des charges.
_RAISONS = {
    "urgence": "urgence", "script_urgence": "urgence",
    "demande": "demande",
    "hors_perimetre": "question_medicale", "hors_perimetre_llm": "question_medicale",
    "qualification": "question_medicale",          # 1er tour, branche « autre »
    "frustration": "frustration", "frustration_lexique": "frustration",
    "ambiguite": "ambiguite", "creneau": "ambiguite",
    "audio": "audio_inexploitable",
    "age": "faisabilite", "agenda_plein": "faisabilite",
    "rdv_introuvable": "rdv_introuvable",
    "langue": "langue",
}


def categorie(raison: str | None) -> str:
    """Catégorie d'escalade (clé de CATEGORIES) correspondant à une raison interne."""
    if not raison:
        return "autre"
    # Familles de raisons à préfixe commun : « incompris_nom », « incompris_date »…
    if raison.startswith("incompris_"):
        return "ambiguite"
    # « securite_IRM_pacemaker », etc. : réponse « oui » à une question de sécurité.
    if raison.startswith("securite_"):
        return "securite_acte"
    # .get(clé, défaut) : « autre » pour toute raison inconnue (jamais d'erreur).
    return _RAISONS.get(raison, "autre")


@dataclass
class FicheTransfert:
    """Fiche remise à l'opérateur humain qui reprend l'appel."""
    categorie: str
    raison: str | None
    priorite: str
    libelle: str
    prestation_id: str | None = None
    prestation: str | None = None
    # field(default_factory=dict) : un NOUVEAU dict par fiche (un `= {}` serait partagé entre toutes).
    patient: dict = field(default_factory=dict)        # EN CLAIR : pour l'opérateur seulement
    derniere_phrase: str = ""
    tours: int = 0

    def resume(self) -> str:
        """Texte affiché à l'opérateur qui reprend l'appel."""
        lignes = [f"[{self.priorite.upper()}] {self.libelle}"]
        if self.prestation:
            lignes.append(f"Prestation : {self.prestation} ({self.prestation_id})")
        if self.patient:
            lignes.append("Patient : " + ", ".join(f"{k} = {v}" for k, v in self.patient.items()))
        lignes.append(f"Dernière phrase du patient : « {self.derniere_phrase} » (tour {self.tours})")
        return "\n".join(lignes)

    def to_dict(self) -> dict:
        """La fiche sous forme de dictionnaire (pour l'affichage JSON dans la démo)."""
        return asdict(self)


def fiche(raison: str | None, prestation_id: str | None, prestation: str | None, patient: dict,
          derniere_phrase: str, tours: int) -> FicheTransfert:
    """Construit la fiche de transfert à partir de l'état de l'appel au moment de l'escalade."""
    cat = categorie(raison)
    libelle, priorite = CATEGORIES[cat]   # déballage du tuple (libellé, priorité)
    # La compréhension de dict ne garde que les champs patient connus (valeur non None).
    return FicheTransfert(cat, raison, priorite, libelle, prestation_id, prestation,
                          {k: v for k, v in patient.items() if v is not None}, derniere_phrase, tours)
