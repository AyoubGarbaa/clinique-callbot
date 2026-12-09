"""Médecin demandé par son nom (« je veux un rendez-vous avec le Dr Ben Ali »).

Le patient CHOISIT son médecin : ce n'est pas un tri médical (le principe directeur interdit au
système de choisir un spécialiste à partir des symptômes, pas de respecter le choix du patient).

Reconnaissance, après un titre ou « avec / chez » (« Dr », « docteur », « Mme », « madame »,
« monsieur », « tbib ») : le nom de famille propre au médecin (« Ben Ali », « Dridi » ; le préfixe
fictif « Fictif- / Exemple- / Modèle- / Test- » est commun à tous), comparé en flou et sans espaces.
Whisper l'écrit souvent mal : « Mme. Emel. Fictif Benali » pour « Dr Amel Fictif-Ben Ali ». Sans
titre, rien n'est reconnu : « Ben Ali » peut aussi être le nom du patient.

Avant cette reconnaissance, le nom du médecin partait au Bot niveau 1, dont la recherche floue
trouvait « Consultation mémoire » dans « Mme. Emel ».
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from .texte import normaliser

MEDECINS_CSV = Path(__file__).resolve().parents[2] / "data" / "catalogue" / "medecins.csv"
PREFIXES_FICTIFS = {"fictif", "exemple", "modele", "test"}
# Mots après lesquels on s'attend à un nom de médecin.
DECLENCHEURS = {"dr", "docteur", "doctoresse", "docteure", "mme", "madame", "mlle", "m", "mr",
                "monsieur", "pr", "professeur", "tbib", "tbiba", "toubib", "avec", "chez"}
FENETRE = 5            # mots regardés après un déclencheur
SEUIL = 85             # fuzz.ratio minimal sur le nom de famille collé


@dataclass
class MedecinDemande:
    """Un médecin reconnu dans la phrase du patient."""
    id: str
    nom: str               # « Dr Amel Fictif-Ben Ali »
    specialite: str
    mots: tuple[int, int]  # mots [début, fin) de la phrase NORMALISÉE à retirer avant le Bot
    score: float


# lru_cache(maxsize=1) : le CSV n'est lu qu'au premier appel ; les appels suivants
# renvoient la même liste déjà calculée (mémoïsation).
@lru_cache(maxsize=1)
def _medecins() -> list[dict]:
    """Les médecins du catalogue, avec prénom et nom de famille « collé » (« benali »)."""
    rows = []
    for r in pd.read_csv(MEDECINS_CSV).itertuples():
        # \(.*?\) : enlève ce qui est entre parenthèses ; « *? » est non gourmand (s'arrête à la 1re « ) »).
        label = re.sub(r"\(.*?\)", "", r.nom)
        mots = [m for m in normaliser(label).split() if m not in {"dr", "m", "mme"}]
        famille = [m for m in mots[1:] if m not in PREFIXES_FICTIFS]   # mots[0] : prénom
        if not famille:                      # « Laboratoire (biologiste de garde) »
            continue
        # "".join(famille) colle les morceaux : « ben ali » → « benali » ; ainsi « Benali »
        # et « Ben Ali » écrits par Whisper se comparent de la même façon.
        rows.append({"id": r.id, "nom": r.nom.strip(), "specialite": r.specialite_code,
                     "prenom": mots[0], "famille": "".join(famille)})
    return rows


def trouver_medecin(texte: str) -> MedecinDemande | None:
    """Le médecin nommé dans la phrase, ou None (aucun, ou deux médecins aussi probables)."""
    mots = normaliser(texte).split()
    meilleurs: list[MedecinDemande] = []
    for i, m in enumerate(mots):
        # On ne regarde qu'après un déclencheur. mots[i+1:i+2] est une tranche : elle vaut []
        # en fin de phrase au lieu de lever une erreur comme mots[i+1].
        if m not in DECLENCHEURS or (m == "m" and mots[i + 1:i + 2] in (["appelle"], ["appel"])):
            continue                         # « je m'appelle Ali Ben Ali » : le patient, pas « M. »
        # j parcourt les FENETRE mots qui suivent le déclencheur (sans dépasser la fin de phrase).
        for j in range(i + 1, min(len(mots), i + 1 + FENETRE)):
            for n in (1, 2, 3):              # « benali », « ben ali », « fictif ben ali » ; le préfixe fictif est ignoré
                groupe = [x for x in mots[j:j + n] if x not in PREFIXES_FICTIFS]
                if j + n > len(mots) or not groupe:
                    continue
                colle = "".join(groupe)
                for med in _medecins():
                    # Filtre rapide : trop court, ou longueur trop différente → inutile de comparer.
                    if len(colle) < 4 or abs(len(colle) - len(med["famille"])) > 3:
                        continue
                    # fuzz.ratio : similarité 0–100 entre deux chaînes (distance d'édition normalisée).
                    s = fuzz.ratio(colle, med["famille"])
                    if s >= SEUIL:
                        # le prénom juste avant (« Amel », mal écrit « Emel ») départage
                        if j > 0 and fuzz.ratio(mots[j - 1], med["prenom"]) >= 75:
                            s += 5
                        # (i, j + n) : de la position du déclencheur jusqu'à la fin du nom, à retirer ensuite.
                        meilleurs.append(MedecinDemande(med["id"], med["nom"], med["specialite"],
                                                        (i, j + n), s))
    if not meilleurs:
        return None
    meilleurs.sort(key=lambda d: -d.score)   # score décroissant (le signe « - » inverse le tri)
    top = meilleurs[0]
    # Si un AUTRE médecin a un score aussi bon que le meilleur, on ne tranche pas.
    if any(d.id != top.id and d.score >= top.score for d in meilleurs[1:]):
        return None                          # ambigu : on ne choisit pas à la place du patient
    return top


def sans_medecin(texte: str, d: MedecinDemande) -> str:
    """La phrase (normalisée) sans le nom du médecin, pour le Bot niveau 1."""
    mots = normaliser(texte).split()
    # On recolle les mots avant d.mots[0] et après d.mots[1] : le passage « Dr … Ben Ali » disparaît.
    return " ".join(mots[:d.mots[0]] + mots[d.mots[1]:])
