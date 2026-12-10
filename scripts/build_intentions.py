"""Modèle 2 — Jeu d'entraînement du classifieur d'INTENTION (qualification en 4 branches).

Sortie : data/phrases/intentions.csv

Tâche : première phrase du patient → une des 4 branches de la qualification (qualification.py) :
    nouveau_rdv    prendre un nouveau rendez-vous
    rdv_existant   reporter, annuler, confirmer, retard sur un rendez-vous déjà pris
    info_generale  horaires, tarifs, CNAM, adresse, préparation, délais…
    autre          question médicale, résultats, demande d'un humain, administratif, hors périmètre

Les 416 phrases annotées (data/phrases/phrases_patient.csv) restent le TEST EXTERNE, jamais vu :
elles ne sont pas reprises ici, et toute phrase trop proche (RapidFuzz ≥ 90 après normalisation)
de ces 416 phrases ou des holdouts est refusée. Elles n'ont pas été relues pour écrire ce jeu.

Sources
    nouveau_rdv    data/phrases/specialites.csv (scripts/build_specialites.py) : 15 phrases tirées par strate
                   (20 spécialités + symptômes seuls), graine fixe
    info_generale  questions de data/faq/faq.csv + catégorie « vie_pratique » de frustration.csv
                   + gabarits ci-dessous
    rdv_existant   gabarits ci-dessous
    autre          catégorie « demande_humain_calme » de frustration.csv + gabarits ci-dessous

Colonnes : id, texte, branche, strate (sous-catégorie : une seule branche par strate),
           source (reprise · gabarit · faq), groupe (un gabarit = un groupe : ses variantes
           restent du même côté du découpage train / val / test).

Usage : python scripts/build_intentions.py        Toutes les phrases sont FICTIVES.
"""
from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
from rapidfuzz import fuzz  # noqa: E402

from clinibot.texte import normaliser  # noqa: E402

OUT = ROOT / "data" / "phrases" / "intentions.csv"
INTERDITS = [ROOT / "data" / "phrases" / f for f in
             ("phrases_patient.csv", "holdout_securite.csv", "holdout_v2.csv")] + [ROOT / "data" / "faq" / "faq_test.csv"]
GRAINE = 42
PAR_GABARIT = 5          # au plus 5 variantes tirées par gabarit (évite qu'un gabarit domine)
PAR_STRATE_SPE = 15      # phrases reprises par strate de specialites.csv

# Valeurs des emplacements {…} des gabarits.
SLOTS = {
    "quand": ["de demain", "de jeudi", "de lundi prochain", "de cet après-midi", "du 12", "de la semaine prochaine",
              "de 10 heures", "de samedi matin"],
    "chez": ["chez le dentiste", "de kiné", "chez le cardiologue", "d'échographie", "chez le pédiatre",
             "de dermatologie", "chez l'ophtalmologue", "de prise de sang"],
    "qui": ["ma mère", "mon fils", "mon mari", "ma fille", "mon père", "ma femme"],
    "plus_tard": ["à la semaine prochaine", "à vendredi", "à plus tard dans le mois", "à un autre jour",
                  "à l'après-midi", "au mois prochain"],
    "symptome": ["des vertiges", "de la fièvre", "des douleurs au genou", "une toux qui ne passe pas",
                 "des boutons sur le bras", "mal à la tête tous les matins", "une tache sur la peau"],
    "acte": ["l'opération", "le vaccin", "la prise de sang", "l'extraction de la dent", "la séance de kiné"],
    "med": ["Doliprane", "paracétamol", "ibuprofène", "sirop pour la toux", "antibiotique"],
    "maladie": ["une infection", "une allergie", "une sinusite", "un ulcère", "une entorse", "de l'anémie"],
    "examen": ["ma prise de sang", "ma radio", "mon IRM", "mon échographie", "mon bilan thyroïdien", "mon analyse d'urine"],
    "duree": ["depuis hier", "depuis trois jours", "depuis une semaine", "depuis ce matin", "depuis un mois"],
    "presc": ["une IRM du genou", "une échographie abdominale", "un bilan sanguin", "une radio des poumons",
              "un électrocardiogramme", "une mammographie", "une coloscopie", "des séances de rééducation"],
    "examen_le": ["la prise de sang", "la radio", "l'IRM", "l'échographie", "le bilan thyroïdien", "l'analyse d'urine"],
    "examen_un": ["une prise de sang", "une radio", "une IRM", "une échographie", "un bilan thyroïdien", "une analyse d'urine"],
    "personne": ["la secrétaire", "l'infirmière", "un conseiller", "quelqu'un de l'accueil", "la responsable",
                 "le service administratif"],
    "objet": ["sac", "parapluie", "téléphone", "porte-monnaie", "écharpe"],
    "papier": ["présence", "paiement", "séjour", "soins pour mon employeur"],
    "jour": ["le samedi", "le dimanche", "les jours fériés", "pendant le ramadan", "le soir"],
    "service": ["le laboratoire", "la radiologie", "l'accueil", "le service de kiné", "la pharmacie de la clinique"],
    "prix": ["une consultation de cardiologie", "un détartrage", "une échographie", "une séance de kiné",
             "un bilan sanguin complet", "une radio du thorax"],
    "assurance": ["la CNAM", "les assurances privées", "les mutuelles", "la carte de soins"],
    "prepa": ["une coloscopie", "une échographie abdominale", "un bilan lipidique", "une IRM", "une mammographie"],
    "transport": ["bus", "métro", "taxi", "voiture"],
}

# (branche, strate, liste de gabarits). Chaque gabarit est un groupe.
GABARITS = [
    # ---------------------------------------------------------------- nouveau_rdv (ajustement)
    # Ajoutés après le 1er test, par familles : symptômes SEULS (sans question de gravité) et
    # prescriptions sans le mot « rendez-vous ». Contraste voulu avec « autre / gravite » plus bas.
    ("nouveau_rdv", "rdv_symptomes_gab", [
        "J'ai {symptome} {duree}",
        "{qui} a {symptome} {duree}",
        "J'ai {symptome}, je voudrais voir un médecin",
        "Bonjour, {qui} a {symptome}, il faudrait le faire examiner",
    ]),
    ("nouveau_rdv", "rdv_prescription", [
        "Mon médecin m'a prescrit {presc}",
        "On m'a demandé de faire {presc}",
        "J'ai une ordonnance pour {presc}",
        "Le docteur veut que {qui} fasse {presc}",
    ]),
    # ---------------------------------------------------------------- rdv_existant
    ("rdv_existant", "annuler", [
        "Je voudrais annuler mon rendez-vous {quand}",
        "Il faut que j'annule le rendez-vous de {qui} {quand}",
        "Pouvez-vous annuler ma consultation {chez} ?",
        "Je dois décommander mon rendez-vous {quand}",
        "Je préfère annuler, je ne viendrai pas {quand}",
        "Merci de supprimer le rendez-vous {chez} de {qui}",
    ]),
    ("rdv_existant", "reporter", [
        "Est-ce possible de déplacer mon rendez-vous {quand} ?",
        "Je voudrais reporter ma séance {chez}",
        "Pouvez-vous décaler mon rendez-vous {plus_tard} ?",
        "Mon rendez-vous {quand} ne m'arrange plus, on peut le changer ?",
        "J'aimerais avancer le rendez-vous {chez} de {qui}",
        "On peut repousser le rendez-vous {quand} {plus_tard} ?",
    ]),
    ("rdv_existant", "confirmer", [
        "Je voulais confirmer mon rendez-vous {quand}",
        "Pouvez-vous me rappeler l'heure de mon rendez-vous {chez} ?",
        "Mon rendez-vous {quand} est toujours maintenu ?",
        "À quelle heure est le rendez-vous {chez} de {qui} ?",
        "J'ai oublié la date de mon rendez-vous {chez}",
        "Je ne retrouve plus le message de confirmation pour mon rendez-vous {quand}",
    ]),
    ("rdv_existant", "empechement", [
        "Je ne pourrai pas venir à mon rendez-vous {quand}",
        "Je vais être en retard à mon rendez-vous {chez}",
        "{qui} ne pourra pas être là pour le rendez-vous {quand}",
        "J'ai un empêchement pour mon rendez-vous {quand}",
    ]),
    # Ajustement : report ou annulation d'un EXAMEN ou d'une séance, sans le mot « rendez-vous ».
    ("rdv_existant", "reporter_examen", [
        "Il faut décaler {examen_le} de {qui} {plus_tard}",
        "Je voudrais déplacer la séance de kiné de {qui} {plus_tard}",
        "On peut remettre {examen_le} de {qui} {plus_tard} ?",
        "Annulez {examen_le} {quand}, s'il vous plaît",
    ]),
    # ---------------------------------------------------------------- info_generale
    ("info_generale", "horaires", [
        "Vous êtes ouverts {jour} ?",
        "Quels sont les horaires de {service} ?",
        "À quelle heure ouvre {service} ?",
        "Est-ce que {service} ferme à midi ?",
    ]),
    ("info_generale", "tarifs", [
        "Combien coûte {prix} ?",
        "Quel est le tarif pour {prix} ?",
        "C'est combien chez vous, {prix} ?",
        "Je peux payer par carte pour {prix} ?",
    ]),
    ("info_generale", "cnam", [
        "Vous acceptez {assurance} ?",
        "Est-ce que {prix} est remboursé par {assurance} ?",
        "Il faut un accord préalable de {assurance} pour {prix} ?",
    ]),
    ("info_generale", "acces", [
        "Comment venir à la clinique en {transport} ?",
        "Il y a une place pour se garer quand on vient en {transport} ?",
        "Quelle est l'adresse exacte, je viens en {transport} ?",
    ]),
    ("info_generale", "preparation", [
        "Faut-il être à jeun pour {prepa} ?",
        "Qu'est-ce que je dois apporter le jour de {prepa} ?",
        "Comment se préparer avant {prepa} ?",
        "Je dois arrêter de manger combien de temps avant {prepa} ?",
        "Je dois venir à jeun pour {examen_un} ?",
    ]),
    ("info_generale", "delais", [
        "Les résultats pour {examen_un} sont prêts en combien de temps ?",
        "Il faut attendre combien de jours pour avoir les résultats après {examen_un} ?",
        "On peut venir sans rendez-vous pour {examen_un} ?",
    ]),
    # ---------------------------------------------------------------- autre
    ("autre", "gravite", [
        "Est-ce que c'est grave d'avoir {symptome} ?",
        "J'ai {symptome}, je dois m'inquiéter ?",
        "Vous pensez que {symptome}, c'est dangereux ?",
        "C'est normal d'avoir {symptome} après {acte} ?",
    ]),
    ("autre", "medicament", [
        "Quel médicament je peux prendre quand j'ai {symptome} ?",
        "Je peux prendre du {med} avec mon traitement ?",
        "Quelle dose de {med} pour un enfant de six ans ?",
        "Est-ce que je dois arrêter mon traitement avant {acte} ?",
    ]),
    ("autre", "diagnostic", [
        "D'après vous, {symptome}, ça vient de quoi ?",
        "Ça peut être {maladie}, à votre avis ?",
        "Mon fils a {symptome}, c'est {maladie} ?",
    ]),
    ("autre", "resultats", [
        "Je voudrais connaître les résultats de {examen}",
        "Pouvez-vous m'expliquer ce que disent les résultats de {examen} ?",
        "Les résultats de {examen} sont bons ?",
    ]),
    ("autre", "humain", [
        "Je voudrais parler à {personne}",
        "Passez-moi {personne} s'il vous plaît",
        "Est-ce que je peux avoir {personne} au téléphone ?",
    ]),
    ("autre", "administratif", [
        "J'ai besoin d'une attestation de {papier}",
        "Je voudrais faire une réclamation au sujet de {qui}",
        "J'ai oublié mon {objet} dans la salle d'attente",
        "Je voudrais prendre des nouvelles de {qui} qui est hospitalisé chez vous",
        "Je vous appelle pour une candidature, vous recrutez {service} ?",
    ]),
]

# Phrases écrites entières (une phrase = un groupe), pour varier les tournures.
LIBRES = [
    ("rdv_existant", "annuler", "Bonjour, finalement je n'aurai pas besoin de mon rendez-vous, vous pouvez le libérer"),
    ("rdv_existant", "reporter", "Je suis en déplacement ce jour-là, il faudrait trouver une autre date pour mon rendez-vous"),
    ("rdv_existant", "confirmer", "J'ai reçu un SMS de rappel mais je ne suis pas sûr du jour, vous pouvez vérifier ?"),
    ("rdv_existant", "empechement", "Ma voiture est en panne, je n'arriverai pas à l'heure ce matin"),
    ("rdv_existant", "reporter", "nheb nbadel el maw3ed mte3i"),
    ("rdv_existant", "annuler", "nheb nalghi el maw3ed mta3 ghodwa"),
    ("info_generale", "acces", "La clinique est près de quelle station ?"),
    ("info_generale", "divers", "Est-ce que les médecins parlent anglais ?"),
    ("info_generale", "divers", "Vous faites les consultations à distance par vidéo ?"),
    ("info_generale", "divers", "Il y a un ascenseur pour les personnes en fauteuil roulant ?"),
    ("info_generale", "divers", "Vous avez un numéro WhatsApp pour vous écrire ?"),
    ("info_generale", "divers", "Les enfants peuvent-ils accompagner les parents dans la salle d'attente ?"),
    ("autre", "humain", "Je ne veux pas parler à un robot, je veux une vraie personne"),
    ("autre", "humain", "n7eb nahki m3a 3abd mel accueil"),
    ("autre", "administratif", "Je suis livreur, je cherche l'entrée de service de la clinique"),
    ("autre", "administratif", "Je voudrais obtenir une copie de mon dossier médical"),
    ("autre", "gravite", "Mon père a de la tension depuis ce matin, ça peut attendre lundi ?"),
    ("autre", "medicament", "Le docteur m'a prescrit un sirop, je le prends avant ou après manger ?"),
]


def _remplir(gabarit: str, rng: random.Random) -> list[str]:
    """Toutes les combinaisons des emplacements du gabarit, puis au plus PAR_GABARIT tirées au hasard."""
    noms = [n for n in SLOTS if "{" + n + "}" in gabarit]
    if not noms:
        return [gabarit]
    combis = list(itertools.product(*(SLOTS[n] for n in noms)))
    rng.shuffle(combis)
    out = []
    for valeurs in combis[:PAR_GABARIT]:
        t = gabarit.format(**dict(zip(noms, valeurs)))
        out.append(t[0].upper() + t[1:])          # « {qui} ne pourra… » commence par une minuscule
    return out


def main() -> int:
    """Assemble les 4 branches, refuse les phrases trop proches du test externe, écrit le CSV."""
    rng = random.Random(GRAINE)
    lignes: list[dict] = []

    def add(texte, branche, strate, source, groupe):
        """Ajoute une phrase étiquetée."""
        lignes.append(dict(texte=texte.strip(), branche=branche, strate=strate, source=source, groupe=groupe))

    # nouveau_rdv : reprise de data/phrases/specialites.csv, 15 phrases par strate (les groupes d'origine sont gardés)
    spe = pd.read_csv(ROOT / "data" / "phrases" / "specialites.csv")
    for strate, d in spe.groupby("strate"):
        # Ajustement (après le 1er test) : TOUTES les phrases de symptômes seuls (60), pas seulement 15.
        # Le modèle confondait « j'ai mal au dos » (demande de consultation) avec une question médicale.
        n = len(d) if strate == "MG_symptomes" else min(PAR_STRATE_SPE, len(d))
        for r in d.sample(n, random_state=GRAINE).itertuples():
            add(r.texte, "nouveau_rdv", "rdv_" + ("symptomes" if strate == "MG_symptomes" else "specialite"),
                "reprise", f"spe_{r.groupe}")

    # info_generale : questions de la FAQ (une fiche = un groupe) et questions de prix de frustration.csv
    for r in pd.read_csv(ROOT / "data" / "faq" / "faq.csv").itertuples():
        add(r.question, "info_generale", "faq_" + r.sujet, "faq", f"faq_{r.id}")
    fr = pd.read_csv(ROOT / "data" / "phrases" / "frustration.csv")
    # « vie_pratique » contient aussi des réponses de dialogue (« Entendu », « Oui c'est moi ») :
    # seules les QUESTIONS (finissant par « ? ») sont des demandes d'information.
    for r in fr[(fr.categorie == "vie_pratique") & fr.texte.str.strip().str.endswith("?")].itertuples():
        add(r.texte, "info_generale", "tarifs", "reprise", f"fru_{r.groupe}")
    for r in fr[fr.categorie == "demande_humain_calme"].itertuples():
        add(r.texte, "autre", "humain", "reprise", f"fru_{r.groupe}")

    # gabarits : un gabarit = un groupe
    for k, (branche, strate, gabs) in enumerate(GABARITS):
        for j, g in enumerate(gabs):
            for t in _remplir(g, rng):
                add(t, branche, strate, "gabarit", f"gab_{k}_{j}")
    for k, (branche, strate, t) in enumerate(LIBRES):
        add(t, branche, strate, "manuel", f"lib_{k}")

    # Une strate (sous-catégorie) ne doit appartenir qu'à une branche : découpage stratifié cohérent.
    df = pd.DataFrame(lignes)
    melange = df.groupby("strate").branche.nunique()
    assert (melange == 1).all(), melange[melange > 1]

    # Anti-fuite : refuser les doublons et les phrases trop proches du test externe / des holdouts.
    interdits = []
    for f in INTERDITS:
        col = "question" if f.name == "faq_test.csv" else "texte"
        interdits += [normaliser(t) for t in pd.read_csv(f)[col].astype(str)]
    gardees, refusees, vus = [], [], set()
    for l in lignes:
        n = normaliser(l["texte"])
        proche = max((fuzz.ratio(n, i) for i in interdits), default=0)
        if n in vus or proche >= 90:
            refusees.append((l["texte"], round(proche)))
            continue
        vus.add(n)
        gardees.append(l)
    df = pd.DataFrame(gardees)
    df.insert(0, "id", [f"I{i:04d}" for i in range(1, len(df) + 1)])
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"{len(df)} phrases → {OUT.relative_to(ROOT)} ({len(refusees)} refusées : doublon ou trop proches du test)")
    print(df.branche.value_counts().to_string())
    for t, p in refusees[:10]:
        print(f"  refusée ({p}) : {t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
