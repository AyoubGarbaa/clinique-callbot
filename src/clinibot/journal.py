"""WP7 — Journaux ANONYMISÉS des appels (une ligne JSON par tour, une par fin d'appel).

Données de santé (loi organique n° 2004-63) : rien d'identifiant n'est écrit sur le disque.
    - texte du patient ET de l'agent (qui répète le nom dans le récapitulatif) masqués :
        téléphone → [TEL] · nom du patient (connu ou introduit : « je m'appelle … ») → [NOM]
        âge (« 45 ans ») → [AGE] · date (« 12/03/1980 ») → [DATE] · courriel → [COURRIEL]
    - les VALEURS des entités ne sont jamais écrites, seulement leurs noms (« age », « telephone ») ;
    - en fin d'appel : âge par tranche de 10 ans, prestation, issue, catégorie d'escalade ;
    - identifiant d'appel aléatoire (pas de numéro de téléphone, pas de nom).
La fiche de transfert en clair (escalade.py) n'est jamais journalisée.

Fichiers : data/journaux/AAAA-MM-JJ.jsonl (non versionnés). Exemple versionné :
results/journaux_exemple.jsonl (scripts/journaux_exemple.py).
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path

from .texte import normaliser

ROOT = Path(__file__).resolve().parents[2]
DOSSIER = ROOT / "data" / "journaux"

# Téléphone : « + » ou « 00 » facultatif, indicatif 216 facultatif, puis 8 chiffres pouvant être
# séparés par un point, une virgule ou un tiret entouré d'espaces facultatifs :
# (?:\d\s*[.,-]?\s*){7}\d = 7 chiffres suivis chacun d'un séparateur facultatif, puis un 8e chiffre.
# Masque donc aussi un numéro dicté chiffre par chiffre : « 7, 7, 4, 4, 3, 3, 2, 2 ».
_TEL = re.compile(r"(?:\+|00)?(?:216\s*[.,-]?\s*)?(?:\d\s*[.,-]?\s*){7}\d")
# Date jj/mm/aaaa (ou avec « . » ou « - », année sur 2 à 4 chiffres).
_DATE = re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b")
# Âge : 1 à 3 chiffres suivis de « ans », « mois »… (« sna » et « 3am » = « an » en dialecte).
_AGE = re.compile(r"\b\d{1,3} ?(?:ans|an|mois|sna|3am)\b", re.IGNORECASE)
_COURRIEL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
# Formule d'introduction (groupe 1) suivie de 1 à 4 mots (groupe 2) = le nom probable.
# (?i) au début : insensible à la casse ; [A-Za-zÀ-ÿ'-] : lettres latines, accentuées, apostrophe, tiret.
_INTRO = re.compile(r"(?i)(je m'appelle|je m appelle|mon nom (?:est|c'est)|il s'appelle|elle s'appelle|"
                    r"au nom de|ismi|esmi|ismou|ismha)\s+((?:[A-Za-zÀ-ÿ'-]+ ?){1,4})")
# Mots qui marquent la FIN du nom : « je m'appelle Nour Hamdi ET j'ai… ».
_MOTS_LIAISON = {"et", "j", "mon", "ma", "il", "elle", "a", "ai", "je", "w"}


def _motif_nom(nom: str) -> re.Pattern | None:
    """Chaque mot du nom (≥ 2 lettres), sans tenir compte des accents ni de la casse."""
    mots = [m for m in normaliser(nom).split() if len(m) >= 2]
    if not mots:
        return None
    # on cherche dans le texte d'origine : chaque lettre accepte ses variantes accentuées
    def lettre(c):
        """Classe regex d'une lettre et de ses variantes accentuées (« e » → « [eéèêë] »)."""
        # re.escape protège les caractères spéciaux des regex (point, parenthèse…).
        return {"a": "[aàâä]", "e": "[eéèêë]", "i": "[iîï]", "o": "[oôö]", "u": "[uùûü]", "c": "[cç]"}.get(c, re.escape(c))
    # Les mots les plus longs d'abord dans l'alternative : « benali » est essayé avant « ben ».
    alt = "|".join("".join(lettre(c) for c in m) for m in sorted(mots, key=len, reverse=True))
    return re.compile(rf"(?i)\b(?:{alt})\b")


def masquer(texte: str, noms: list[str] | tuple = ()) -> str:
    """Texte sans donnée identifiante. `noms` : noms déjà connus (dossier du patient)."""
    t = texte or ""
    # L'ordre compte : le courriel et la date d'abord, sinon leurs chiffres seraient pris pour un téléphone.
    t = _COURRIEL.sub("[COURRIEL]", t)
    t = _DATE.sub("[DATE]", t)
    t = _TEL.sub("[TEL]", t)
    t = _AGE.sub("[AGE]", t)

    def intro(m):
        """Remplace le nom qui suit « je m'appelle … » par [NOM], en gardant la suite de la phrase."""
        mots = m.group(2).split()
        garde = []
        for w in mots:                      # « je m'appelle Nour Hamdi, j'ai… » : s'arrêter aux liaisons
            if normaliser(w) in _MOTS_LIAISON:
                break
            garde.append(w)
        # `reste` = ce que la regex a capturé APRÈS le nom (ex. « et j' »), remis tel quel.
        reste = m.group(2)[len(" ".join(garde)):] if garde else m.group(2)
        return f"{m.group(1)} [NOM]{reste}" if garde else m.group(0)
    # sub() accepte une fonction : elle est appelée pour chaque correspondance et renvoie le remplacement.
    t = _INTRO.sub(intro, t)
    for nom in noms:
        # := (opérateur « morse ») : affecte rx ET teste sa valeur dans la même condition.
        if nom and (rx := _motif_nom(nom)):
            t = rx.sub("[NOM]", t)
    # « [NOM] [NOM] » (prénom et nom remplacés séparément) → un seul « [NOM] ».
    return re.sub(r"\[NOM\](?:[ ,]*\[NOM\])+", "[NOM]", t)


def tranche_age(age) -> str | None:
    """Âge ramené à une tranche de 10 ans (47 → « 40-49 ») ; None si l'âge est inconnu."""
    try:
        a = int(age)
    except (TypeError, ValueError):
        return None
    # a // 10 * 10 : division entière puis multiplication → arrondi à la dizaine inférieure.
    return f"{a // 10 * 10}-{a // 10 * 10 + 9}"


class Journal:
    """Un journal par appel ; écrit au fil de l'eau dans data/journaux/AAAA-MM-JJ.jsonl."""

    def __init__(self, dossier: Path | None = DOSSIER, appel_id: str | None = None):
        """`dossier=None` : lignes gardées en mémoire seulement (tests, démo)."""
        # Identifiant aléatoire (UUID4) : ne contient aucune information sur le patient.
        self.appel_id = appel_id or uuid.uuid4().hex[:12]
        self.dossier = dossier
        self.lignes: list[dict] = []

    def _ecrire(self, ligne: dict) -> None:
        """Ajoute une ligne en mémoire et, si un dossier est donné, à la fin du fichier du jour."""
        self.lignes.append(ligne)
        if self.dossier is None:
            return
        self.dossier.mkdir(parents=True, exist_ok=True)
        # Format JSONL : un objet JSON par ligne ; "a" = ajout en fin de fichier.
        # ensure_ascii=False garde les accents lisibles au lieu de é.
        with (self.dossier / f"{datetime.now():%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")

    def tour(self, n: int, patient: str, agent: str, action: str, phase: str, details: dict,
             noms: list[str]) -> None:
        """Journalise un tour de dialogue (textes masqués, noms d'entités seulement)."""
        d = details or {}
        self._ecrire({
            "appel": self.appel_id, "type": "tour", "tour": n,
            "heure": datetime.now().isoformat(timespec="seconds"),
            "phase": phase, "action": action, "raison": d.get("raison"),
            # côté patient, TOUT chiffre restant est masqué (« 40 » donné comme âge, « 22 33 »
            # numéro incomplet) ; côté agent, dates et heures de l'agenda restent lisibles
            "patient": re.sub(r"\d+", "[NUM]", masquer(patient, noms)), "agent": masquer(agent, noms),
            "entites_trouvees": sorted((d.get("entites") or {}).keys()),       # noms seulement
            "entites_rejetees": sorted((d.get("entites_rejetees") or {}).keys()),
            "llm": d.get("llm"), "appel_llm": bool(d.get("appel_api")),
            "jetons": d.get("jetons"), "latence_llm_ms": d.get("latence_llm_ms"),
            "proba_frustration": d.get("proba_frustration"),
            "audio": d.get("audio"),                      # qualité / confiance STT (appel.py)
        })

    def fin(self, issue: str, prestation_id: str | None, patient: dict, categorie: str | None,
            tours: int, appels_llm: int) -> None:
        """Journalise la fin de l'appel : issue, escalade, prestation, tranche d'âge (jamais l'âge exact)."""
        self._ecrire({
            "appel": self.appel_id, "type": "fin", "heure": datetime.now().isoformat(timespec="seconds"),
            "issue": issue, "escalade": categorie, "prestation": prestation_id, "tours": tours,
            "appels_llm": appels_llm, "tranche_age": tranche_age(patient.get("age")),
            "nouveau_patient": patient.get("nouveau_patient"),
            "prise_en_charge": patient.get("prise_en_charge"),
        })
