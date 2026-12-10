"""Modèle 4 — Jeu d'entraînement du classifieur de PRESTATION (182 classes) : data/phrases/prestations.csv.

Tâche : phrase du patient → la prestation du catalogue qu'il DEMANDE. Le modèle remplace la recherche
floue (RapidFuzz) du Bot ; la correspondance EXACTE des mots-clés reste devant lui (sûre, instantanée).

Construction : pour chaque prestation, ses mots-clés du catalogue et son nom (sans et avec le texte
entre parenthèses), placés dans des CADRES de phrase ; pour une « première consultation », aussi le
titre du spécialiste (« cardiologue » → consultation cardiologique). Chaque phrase a une variante
avec une faute de transcription (lettre oubliée, doublée ou inversée), graine fixe.

Principe directeur : les mots-clés de type SYMPTÔME (bot.type_mot_cle : « vertiges » chez l'ORL) ne
sont JAMAIS utilisés. Le modèle n'apprend pas à choisir un spécialiste à partir de symptômes ; une
phrase de symptômes est traitée AVANT lui (médecine générale).

Test externe : les phrases « nouveau RDV » de data/phrases/phrases_patient.csv (416), jamais vues. Les
cadres ci-dessous sont différents de ceux des gabarits de ce jeu, et toute phrase trop proche d'une
phrase de test (RapidFuzz ≥ 90 après normalisation) est refusée.

Colonnes : id, texte, prestation_id, specialite, strate (= prestation_id), groupe (prestation + mot-clé
+ cadre : une phrase et sa variante fautive restent du même côté du découpage).
Usage : python scripts/build_prestations.py        Toutes les phrases sont FICTIVES.
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
from rapidfuzz import fuzz, process  # noqa: E402

from clinibot.bot import _TITRE, charger_catalogue, type_mot_cle  # noqa: E402
from clinibot.texte import normaliser  # noqa: E402

OUT = ROOT / "data" / "phrases" / "prestations.csv"
CATALOGUE = ROOT / "data" / "catalogue"
GRAINE = 42
PAR_MOT_CLE = 4          # cadres tirés par mot-clé (au hasard parmi CADRES)

# Cadres de DEMANDE (différents des gabarits du jeu de test : « Est-ce que je peux avoir un créneau
# pour … ? », « On m'a conseillé de faire … », « J'aurais besoin d'un rendez-vous, … »…).
CADRES = [
    "{kw}", "je voudrais {kw}", "je souhaiterais {kw}", "il me faudrait {kw}", "rendez-vous {kw}",
    "un rendez-vous pour {kw} svp", "j'appelle pour {kw}", "est-il possible de faire {kw} chez vous",
    "mon médecin m'a prescrit {kw}", "je dois faire {kw}", "je cherche une date pour {kw}",
    "pouvez-vous me donner une date pour {kw}", "c'est au sujet de {kw}", "j'ai une ordonnance pour {kw}",
    "je veux réserver {kw}", "pour {kw} s'il vous plaît", "vous faites {kw} ?", "je voudrais programmer {kw}",
    "c'est pour mon enfant, {kw}", "ma mère a besoin de {kw}", "quand est-ce que je peux venir pour {kw}",
]
CADRES_TITRE = [
    "je voudrais voir un {t}", "un rendez-vous chez le {t}", "je cherche un {t}", "consulter un {t}",
    "il me faut un {t}", "prendre rendez-vous avec la {t}", "j'aimerais voir le {t} de la clinique",
]


def faute(texte: str, rng: random.Random) -> str:
    """Une faute de transcription sur un mot de 5 lettres ou plus (oubli, doublement, inversion)."""
    mots = texte.split()
    longs = [i for i, m in enumerate(mots) if len(m) >= 5 and m.isalpha()]
    if not longs:
        return texte
    i = rng.choice(longs)
    m = mots[i]
    j = rng.randrange(1, len(m) - 2)        # jamais la 1re lettre ni les deux dernières
    op = rng.choice(("oubli", "double", "inversion"))
    # Conditions ternaires enchaînées : oubli (lettre j retirée), doublement (lettre j répétée),
    # sinon inversion (lettres j et j+1 échangées).
    mots[i] = (m[:j] + m[j + 1:] if op == "oubli" else m[:j] + m[j] + m[j:] if op == "double"
               else m[:j] + m[j + 1] + m[j] + m[j + 2:])
    return " ".join(mots)


def main() -> int:
    """Construit data/phrases/prestations.csv ; affiche le nombre de phrases et de refus."""
    rng = random.Random(GRAINE)
    prestations = charger_catalogue()[0]
    cat = pd.read_csv(CATALOGUE / "catalogue.csv").set_index("id")
    # Titres de spécialistes (specialites.csv) → première consultation de la spécialité, s'il y en a une.
    defaut = {}
    for pid, r in cat.iterrows():
        if r["type"] == "première consultation":
            defaut.setdefault(r["specialite_code"], pid)
    titres = {}
    with open(CATALOGUE / "specialites.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["code"] in defaut:
                for kw in r["mots_cles"].split(";"):
                    if kw and _TITRE.search(normaliser(kw)):
                        titres.setdefault(r["code"], []).append(kw)

    test = pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv")
    test_norm = [normaliser(t) for t in test.texte]

    lignes, refusees = [], 0
    for pid, r in cat.iterrows():
        # Mots-clés du catalogue + nom (« Électrocardiogramme (ECG) » → « Électrocardiogramme », « ECG »).
        nom, _, paren = r["prestation"].partition("(")
        mots = [k for k in str(r["mots_cles"]).split(";") if k.strip()] + [nom.strip()] + (
            [paren.rstrip(")").strip()] if paren else [])
        exemples = []
        for k, kw in enumerate(dict.fromkeys(mots)):
            if type_mot_cle(normaliser(kw), normaliser(kw)) == "symptome":
                continue                                # principe directeur : jamais de symptôme
            # rng.sample : PAR_MOT_CLE cadres DIFFÉRENTS tirés au hasard (graine fixe → toujours les mêmes).
            for c in rng.sample(CADRES, PAR_MOT_CLE):
                exemples.append((c.format(kw=kw), f"{pid}|{k}|{c[:12]}"))
        # Titres du spécialiste (« cardiologue »), seulement pour LA première consultation de la spécialité.
        for t in titres.get(r["specialite_code"], []) if defaut.get(r["specialite_code"]) == pid else []:
            for c in rng.sample(CADRES_TITRE, 3):
                exemples.append((c.format(t=t), f"{pid}|titre|{t}|{c[:12]}"))
        for texte, groupe in exemples:
            for v in (texte, faute(texte, rng)):
                # extractOne avec score_cutoff : None si aucune phrase de test n'atteint 90.
                if process.extractOne(normaliser(v), test_norm, scorer=fuzz.ratio, score_cutoff=90):
                    refusees += 1
                    continue
                lignes.append((v, pid, r["specialite_code"], pid, groupe))
    df = pd.DataFrame(lignes, columns=["texte", "prestation_id", "specialite", "strate", "groupe"]).drop_duplicates("texte")
    df.insert(0, "id", [f"S{i:05d}" for i in range(1, len(df) + 1)])
    df.to_csv(OUT, index=False)
    absentes = sorted(set(cat.index) - set(df.prestation_id))
    print(f"{OUT.relative_to(ROOT)} : {len(df)} phrases, {df.prestation_id.nunique()} prestations ; "
          f"{refusees} refusées (trop proches du test)")
    if absentes:
        print(f"Prestations sans phrase (tous leurs mots-clés sont des symptômes) : {', '.join(absentes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
