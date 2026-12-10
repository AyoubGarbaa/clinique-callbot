"""Modèle 3 — Jeu d'entraînement du classifieur de RÉPONSES aux questions fermées.

Sorties : data/phrases/reponses.csv (entraînement / validation / test interne)
          data/phrases/reponses_test.csv (TEST EXTERNE, écrit à la main, voir plus bas)

Tâche : la réponse du patient à une question fermée de l'agent (« Je confirme ? », « Êtes-vous
enceinte ? », « S'agit-il bien de ce patient ? »…) → une des 4 classes :
    oui        accord, confirmation          « ça me va », « allez-y », « c'est bien moi »
    non        refus, désaccord              « ça ne m'arrange pas », « laissez comme ça »
    incertain  le patient ne sait pas        « je ne suis pas sûre », « il faudrait que je vérifie »
    autre      pas une réponse oui / non     un nom, un numéro, un choix, une question, « pardon ? »

Pourquoi un modèle ici : les règles (llm.py) reconnaissent une liste de mots (« oui », « d'accord »,
« non », « pas du tout »…). Pendant le dialogue, le patient répond aussi avec des phrases qu'aucune
liste ne prévoit (« ça m'arrange », « laissez tomber, gardez-le », « honnêtement aucune idée »), et
les règles n'ont pas de classe « incertain » : « aucune idée » contient « aucun » et était lu « non ».

Construction : chaque NOYAU (une réponse type) est un groupe ; on lui ajoute des variantes de
forme (hésitation au début, politesse à la fin, ponctuation, majuscule), au plus PAR_NOYAU par
noyau. Les variantes d'un noyau restent du même côté du découpage train / val / test.

Test externe (reponses_test.csv) : réponses plus longues et plus naturelles, écrites à la main
dans un autre style que les noyaux, AVANT l'entraînement, et jamais modifiées ensuite. Toute
phrase d'entraînement trop proche d'une phrase du test (RapidFuzz ≥ 90 après normalisation) est
refusée. Limite honnête : le même auteur a écrit les noyaux et le test ; les règles, elles,
n'ont jamais été ajustées sur ces phrases.

Colonnes : id, texte, classe, strate, groupe.        Usage : python scripts/build_reponses.py
Toutes les phrases sont FICTIVES.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
from rapidfuzz import fuzz  # noqa: E402

from clinibot.texte import normaliser  # noqa: E402

OUT = ROOT / "data" / "phrases" / "reponses.csv"
OUT_TEST = ROOT / "data" / "phrases" / "reponses_test.csv"
GRAINE = 42
PAR_NOYAU = 4

# ------------------------------------------------------------------------------------------------
# Noyaux : {strate: (classe, [réponses types])}. Une strate n'a qu'une classe.
# ------------------------------------------------------------------------------------------------
NOYAUX = {
    "oui_simple": ("oui", [
        "oui", "ouais", "ok", "d'accord", "très bien", "parfait", "exactement", "c'est ça", "absolument",
        "bien sûr", "volontiers", "tout à fait", "carrément", "évidemment", "certainement", "sans problème",
        "ça marche", "entendu", "c'est bon", "je confirme", "c'est exact", "oui oui", "oui merci",
        "affirmatif", "bien entendu", "oui c'est bien ça", "oui exactement", "voilà c'est ça",
    ]),
    "oui_accord": ("oui", [
        "ça me va", "ça me convient", "ça m'arrange", "allez-y", "vous pouvez y aller", "faites-le",
        "je suis d'accord", "on fait comme ça", "validez", "vous pouvez confirmer", "réservez-le",
        "pas de souci", "aucun problème", "pourquoi pas", "c'est noté", "ça me semble bien",
        "c'est parfait pour moi", "go", "c'est bon pour moi", "allez on part là-dessus", "je prends",
        "faites comme ça", "ça roule", "nickel", "c'est top",
    ]),
    "oui_identite": ("oui", [
        "c'est bien moi", "c'est moi", "c'est bien lui", "c'est bien elle", "c'est mon fils oui",
        "c'est la bonne personne", "c'est bien ma fille", "oui c'est mon dossier", "c'est bien ma mère",
        "oui c'est le bon",
    ]),
    "oui_annuler": ("oui", [
        "oui annulez-le", "oui vous pouvez l'annuler", "allez-y annulez", "oui supprimez-le",
        "oui je confirme l'annulation",
    ]),
    "non_simple": ("non", [
        "non", "nan", "non merci", "pas du tout", "absolument pas", "jamais", "surtout pas",
        "certainement pas", "non non", "pas question", "négatif", "non pas du tout", "du tout",
        "non jamais", "non aucun",
    ]),
    "non_desaccord": ("non", [
        "ça ne me va pas", "ça ne m'arrange pas", "ça ne me convient pas", "je préfère pas",
        "pas vraiment", "ce n'est pas possible pour moi", "je ne peux pas", "impossible", "ça tombe mal",
        "non ça ne marche pas", "pas celui-là", "aucun ne me va", "ce n'est pas ça",
        "vous vous trompez", "pas trop", "très peu pour moi", "non ça ne m'intéresse pas",
        "non c'est pas bon", "pas pour moi", "c'est non",
    ]),
    "non_garder": ("non", [
        "ne le faites pas", "n'annulez pas", "laissez comme ça", "gardez-le", "je préfère le garder",
        "ne confirmez pas", "attendez non", "non je le garde", "ne touchez à rien", "non laissez-le",
    ]),
    "non_identite": ("non", [
        "ce n'est pas moi", "c'est quelqu'un d'autre", "pas moi", "ce n'est pas la bonne personne",
        "non c'est mon frère", "non c'est une autre personne", "non ce n'est pas lui", "ce n'est pas elle",
    ]),
    "incertain": ("incertain", [
        "je ne sais pas", "je sais pas", "aucune idée", "peut-être", "je ne suis pas sûr",
        "je ne suis pas sûre", "je crois", "je pense", "probablement", "je ne pense pas",
        "je ne crois pas", "je ne me souviens plus", "je ne me rappelle pas", "il faut que je vérifie",
        "je dois demander à mon médecin", "c'est possible", "bonne question", "difficile à dire",
        "je n'en sais rien", "pas sûr", "faut voir", "je vais réfléchir", "je ne sais plus",
        "il me semble", "il me semble que non", "possiblement", "ça se peut", "je doute",
        "je dois vérifier avec mon mari", "je ne suis pas certaine", "je n'ai aucune idée",
        "je ne sais pas trop", "à vérifier", "je ne me rappelle plus très bien",
    ]),
    "autre_nom": ("autre", []),            # rempli plus bas (noms fictifs)
    "autre_nombre": ("autre", [
        "22 345 678", "45 ans", "mon numéro c'est le 98 765 432", "il a 7 ans", "trente-deux ans",
        "le 50 600 700", "elle a 80 ans", "20 202 020",
    ]),
    "autre_choix": ("autre", [
        "le premier", "le deuxième", "le troisième", "celui de mardi", "mardi à 10 heures",
        "plutôt jeudi matin", "le plus tôt possible", "vous avez l'après-midi ?", "la semaine prochaine",
        "vendredi", "le dernier", "à 15 heures",
    ]),
    "autre_question": ("autre", [
        "c'est combien ?", "vous êtes où exactement ?", "c'est remboursé ?", "ça dure combien de temps ?",
        "je dois venir à jeun ?", "répétez s'il vous plaît", "pardon ?", "vous pouvez répéter ?",
        "comment ?", "quoi ?", "c'est quel médecin ?", "il faut une ordonnance ?", "vous fermez à quelle heure ?",
        "c'est à quel étage ?",
    ]),
    "autre_demande": ("autre", [
        "une échographie", "c'est pour une prise de sang", "en fait je voudrais changer de médecin",
        "CNAM", "assurance privée", "je paie moi-même", "je voudrais aussi un rendez-vous pour ma fille",
        "c'est pour un vaccin", "avec le docteur Ben Ali", "une consultation de cardiologie",
    ]),
    # --- ajoutés APRÈS le premier test externe (version « ajustée », voir reponses_resume_v1_aveugle.md) :
    # familles de réponses absentes des noyaux v1. Le modèle v1 lisait « c'est + un proche » comme un
    # oui (appris sur « c'est bien ma mère ») et « je n'ai pas entendu » comme un doute.
    "autre_proche": ("autre", [
        "c'est pour ma grand-mère", "c'est pour mon mari Sami", "c'est ma fille qui a besoin du rendez-vous",
        "c'est pour mon petit frère", "le rendez-vous est pour ma femme", "c'est mon père qui est malade",
        "c'est pour mes deux enfants",
    ]),
    "incertain_proche": ("incertain", [
        "c'est mon mari qui s'occupe de ça", "il faudrait demander à ma fille", "c'est ma femme qui gère les papiers",
        "mon fils saura mieux que moi", "je dois demander à mon père",
    ]),
    "autre_audition": ("autre", [
        "je n'ai pas bien compris", "parlez plus fort", "ça coupe", "je ne vous entends pas bien",
        "vous avez dit quoi ?", "la ligne est mauvaise", "pouvez-vous parler plus lentement ?",
    ]),
    "autre_en_plus": ("autre", [
        "j'ai besoin d'un autre rendez-vous aussi", "est-ce que ma sœur peut venir avec moi ?",
        "je voudrais en profiter pour un bilan sanguin", "et le vaccin de mon fils, c'est possible ?",
        "vous faites aussi les radios ?", "le troisième si c'est possible", "le premier ça ira",
    ]),
    "autre_attente": ("autre", [
        "euh", "attendez", "un instant", "allô ?", "vous m'entendez ?", "une seconde",
        "je cherche ma carte", "hmm", "laissez-moi regarder",
    ]),
}
PRENOMS = ["Amel", "Karim", "Sonia", "Hedi", "Rim", "Fares", "Nour", "Yassine", "Leila", "Sami", "Ines", "Walid"]
NOMS = ["Bouzid", "Trabelsi", "Gharbi", "Mansour", "Jaziri", "Saidi", "Khelifi", "Riahi", "Ferchichi", "Mzali"]

DEBUTS = ["", "euh ", "alors ", "bon ", "écoutez ", "hmm ", "ah ", "bah "]
FINS = ["", ".", " !", " merci", " s'il vous plaît", " madame", " monsieur"]

# ------------------------------------------------------------------------------------------------
# TEST EXTERNE : écrit à la main, autre style (phrases parlées, plus longues, justifiées).
# ------------------------------------------------------------------------------------------------
TEST = {
    "oui": [
        "oui oui c'est parfait pour moi, merci beaucoup", "ah oui ça m'arrange bien ce jour-là",
        "d'accord je prends ce créneau", "oui allez-y, vous pouvez réserver", "c'est très bien comme ça",
        "parfait, on garde ça", "ok ça marche, je serai là", "oui c'est bien ma mère, elle a un dossier chez vous",
        "c'est bien lui, c'est mon mari", "tout à fait, c'est mon dossier", "oui vous pouvez l'annuler, je ne pourrai pas venir",
        "allez-y annulez, je rappellerai plus tard", "bon d'accord, faites comme ça", "ça me convient parfaitement",
        "avec plaisir", "oui c'est exactement ça", "oui je confirme, c'est bon", "oui j'y suis déjà allé l'année dernière",
        "c'est d'accord, réservez", "oui sans souci", "bien sûr, aucun problème", "ok c'est noté pour moi",
        "oui c'est correct", "c'est bon, validez", "ça me va très bien", "ouais c'est bon", "oui oui allez-y",
        "pas de problème pour moi", "évidemment oui", "oui merci beaucoup c'est gentil", "ça me paraît très bien",
        "on peut partir là-dessus", "je suis partant", "voilà, c'est bien ça", "oui c'est moi qui ai appelé la semaine dernière",
    ],
    "non": [
        "non ça ne va pas être possible, je travaille ce jour-là", "non merci, je préfère garder mon rendez-vous",
        "non non, ne l'annulez pas", "pas du tout, je ne suis pas enceinte", "non je n'ai aucun appareil",
        "non c'est pas elle, c'est sa sœur", "ce n'est pas mon dossier, je n'ai jamais été chez vous",
        "non ça ne m'arrange vraiment pas", "aucun de ces horaires ne me convient", "non, laissez tomber, je le garde",
        "absolument pas, je n'ai jamais eu d'allergie", "non je ne prends aucun traitement", "non attendez, ne confirmez pas",
        "ce jour-là je ne peux pas", "c'est pas possible ce créneau", "ah non, pas mardi", "non, ce n'est pas la bonne personne",
        "jamais de la vie", "non c'est la première fois", "non c'est trop tôt pour moi", "malheureusement non",
        "non désolé", "ça ne m'arrange pas du tout", "non pas celui-ci", "non, c'est une erreur",
        "je ne préfère pas", "hors de question", "non je n'en veux pas", "non vraiment pas", "nan c'est pas ça",
    ],
    "incertain": [
        "honnêtement je ne sais pas, il faudrait que je demande", "je ne suis pas sûre, peut-être",
        "aucune idée, c'est mon mari qui gère ça", "je crois que oui mais je n'en suis pas certain",
        "je ne me souviens pas si j'y suis déjà allée", "il faudrait que je vérifie avec mon médecin",
        "je pense pas mais je ne suis pas sûr", "c'est possible, je ne sais plus", "difficile à dire franchement",
        "je dois regarder mes papiers", "je n'en ai aucune idée", "peut-être bien, je ne sais pas",
        "je ne saurais pas vous dire", "là comme ça je ne sais pas", "il me semble mais je n'en suis pas sûre",
        "je ne me rappelle plus du tout", "faudrait que je demande à ma femme", "j'hésite",
        "je ne sais vraiment pas", "possible mais pas certain", "euh je ne sais pas trop",
        "je ne crois pas mais je vais vérifier", "bonne question, je ne sais pas", "je ne suis pas au courant",
        "c'est ma mère qui sait ça",
    ],
    "autre": [
        "attendez, c'est à quelle heure déjà ?", "vous pouvez répéter les horaires ?", "c'est le docteur qui ?",
        "je m'appelle Nadia Chaabane", "c'est pour mon fils Adam", "mon numéro c'est le 21 456 789",
        "elle a soixante-deux ans", "plutôt le jeudi si possible", "le deuxième créneau",
        "vous n'avez rien le samedi ?", "il faut apporter quoi ?", "combien ça coûte la consultation ?",
        "excusez-moi, je n'ai pas entendu", "une minute, je prends un stylo", "c'est remboursé par la CNAM ?",
        "je voudrais aussi prendre rendez-vous chez le dentiste", "c'est où la clinique exactement ?",
        "allô, vous êtes toujours là ?", "je préfère avec une femme médecin", "et pour ma fille aussi c'est possible ?",
        "j'ai une assurance privée", "le plus tard possible dans la journée", "mardi après-midi",
        "ça va durer longtemps ?", "je vous entends mal", "le troisième s'il vous plaît", "c'est quoi l'adresse ?",
        "attendez je cherche ma carte vitale", "après 17 heures", "Mohamed Ali Ben Salem",
    ],
}


def variantes(noyau: str, rng: random.Random, n: int) -> list[str]:
    """Le noyau lui-même, puis jusqu'à n−1 variantes de forme (début, fin, majuscule) distinctes."""
    sortie = [noyau]
    essais = 0
    while len(sortie) < n and essais < 50:
        essais += 1
        t = rng.choice(DEBUTS) + noyau + rng.choice(FINS)
        if rng.random() < 0.5:
            t = t[:1].upper() + t[1:]
        if t not in sortie:
            sortie.append(t)
    return sortie


def main() -> int:
    """Construit les deux fichiers ; refuse les phrases d'entraînement trop proches du test."""
    rng = random.Random(GRAINE)
    noms = [f"{p} {n}" for p in PRENOMS for n in NOMS]
    rng.shuffle(noms)
    NOYAUX["autre_nom"] = ("autre", noms[:14] + [f"je m'appelle {x}" for x in noms[14:20]]
                           + [f"c'est pour {x}" for x in noms[20:24]])
    test = pd.DataFrame([(t, c) for c, ts in TEST.items() for t in ts], columns=["texte", "classe"])
    test.insert(0, "id", [f"T{i:03d}" for i in range(1, len(test) + 1)])
    tests_norm = [normaliser(t) for t in test.texte]

    lignes, refusees = [], 0
    for strate, (classe, noyaux) in NOYAUX.items():
        for k, noyau in enumerate(noyaux):
            groupe = f"{strate}_{k:02d}"
            for t in variantes(noyau, rng, PAR_NOYAU):
                tn = normaliser(t)
                if any(fuzz.ratio(tn, x) >= 90 for x in tests_norm):
                    refusees += 1
                    continue
                lignes.append((t, classe, strate, groupe))
    df = pd.DataFrame(lignes, columns=["texte", "classe", "strate", "groupe"]).drop_duplicates("texte")
    df.insert(0, "id", [f"R{i:04d}" for i in range(1, len(df) + 1)])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    test.to_csv(OUT_TEST, index=False)
    print(f"{OUT.relative_to(ROOT)} : {len(df)} réponses ({df.groupe.nunique()} noyaux) ; "
          f"{refusees} variantes refusées (trop proches du test)")
    print(df.classe.value_counts().to_string())
    print(f"{OUT_TEST.relative_to(ROOT)} : {len(test)} réponses\n{test.classe.value_counts().to_string()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
