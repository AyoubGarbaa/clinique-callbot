"""Phrases de DEMANDE de rendez-vous par spécialité : data/phrases/specialites.csv.

Écrit à l'origine pour un classifieur de spécialité (« classifieur de spécialité »), essayé puis RETIRÉ du projet :
il n'apportait presque rien au gazetteer (+2 points sur son test, 0 sur les 416 phrases) et, seul,
envoyait des symptômes vers un spécialiste (docs/rapport.md, § 7.6). Le jeu de phrases reste utile :
scripts/build_intentions.py y prend les exemples de la branche « nouveau_rdv » du modèle 2.

Contenu : phrase du patient → la spécialité de ce qu'il DEMANDE (20 codes de specialites.csv).
Principe directeur : une phrase qui ne décrit QUE des symptômes (même avec un organe :
« j'ai mal au genou ») est étiquetée MG. Le modèle n'apprend jamais à choisir un spécialiste à
partir de symptômes ; il apprend à reconnaître une DEMANDE (un acte, un suivi, un spécialiste
décrit sans être nommé, un document…).

Colonnes
    id, texte, specialite (code), strate (code, ou MG_symptomes pour les symptômes seuls),
    langue      fr · darija (dialecte tunisien en lettres latines) · mixte
    source      manuel (phrase écrite entière) · gabarit (cadre + objet) · gabarit+fautes
                (même phrase avec une faute de transcription simulée, graine fixe)
    groupe      toutes les variantes d'un même objet ont le même groupe et restent du même
                côté du découpage train / val / test
    gazetteer   1 si le Bot de l'étape 5 trouve DÉJÀ la bonne spécialité sans le modèle
                (calculé, pas écrit à la main) : sert à rapporter les scores séparément

Les phrases de data/phrases/phrases_patient.csv (416) et des deux holdouts ne sont PAS reprises :
une phrase trop proche (RapidFuzz ≥ 90 après normalisation) est refusée.

Usage : python scripts/build_specialites.py        Toutes les phrases sont FICTIVES.
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
from rapidfuzz import fuzz  # noqa: E402

from clinibot.texte import normaliser  # noqa: E402

OUT = ROOT / "data" / "phrases" / "specialites.csv"
INTERDITS = [ROOT / "data" / "phrases" / f for f in
             ("phrases_patient.csv", "holdout_securite.csv", "holdout_v2.csv")]
GRAINE = 42

# Cadres français : « {o} » = objet de la demande, introduit par « pour ».
CADRES_FR = [
    "Je voudrais un rendez-vous pour {o}",
    "Bonjour, c'est pour {o}",
    "Est-ce que je peux venir pour {o} ?",
    "J'appelle pour {o}, s'il vous plaît",
    "Je cherche un créneau pour {o}",
    "Il me faudrait un rendez-vous pour {o}",
    "Bonjour, je souhaite prendre rendez-vous pour {o}",
    "C'est possible cette semaine pour {o} ?",
]

# ---------------------------------------------------------------------------------------------
# Par spécialité :
#   objets  : complément de « pour … » (FR) ; chacun donne 2 phrases gabarit (même groupe)
#   fr      : phrases françaises écrites entières
#   dia     : phrases en dialecte (« |mixte » à la fin si mélange FR / dialecte marqué)
# Beaucoup d'objets DÉCRIVENT la demande sans le mot du catalogue (« vérifier si j'ai besoin de
# nouveaux verres ») : c'est là que le gazetteer échoue et que le modèle doit aider.
# ---------------------------------------------------------------------------------------------
DONNEES: dict[str, dict[str, list[str]]] = {
    "MG": {
        "objets": [
            "un certificat pour inscrire mon fils au club de foot",
            "renouveler le traitement que je prends tous les mois",
            "un bilan de santé général, je n'en ai pas fait depuis des années",
            "le vaccin contre la grippe avant l'hiver",
            "un certificat d'aptitude demandé par mon nouvel employeur",
            "les vaccins avant de partir faire la omra",
            "de l'aide pour arrêter la cigarette",
            "voir un médecin de famille, je viens de déménager",
            "un rappel du vaccin contre le tétanos",
            "une consultation en vidéo, je ne peux pas me déplacer",
            "un médecin qui me suive de façon régulière",
            "faire le point sur ma santé avec un médecin",
        ],
        "fr": [
            "Je voudrais voir le généraliste, rien de spécial, juste un contrôle",
            "Mon médecin traitant est parti à la retraite, je cherche quelqu'un",
            "Il me faut un papier du médecin pour la salle de sport",
            "Je n'ai plus de comprimés, il me faut une nouvelle prescription",
        ],
        "dia": [
            "n7eb nchouf tbib 3am, 3andi barcha ma 3maltech check-up",
            "nheb certificat lel 5edma jdida",
            "lazemni wasfa jdida, kmelt eddwe|mixte",
            "n7eb nwa9ef edokhan, fama chkoun y3awenni ?",
            "bech nemchi lel 7aj, lazemni vaccins|mixte",
            "n7eb maw3ed m3a tbib el 3ayla",
            "n7eb na3mel vaccin grippe 9bal echte|mixte",
            "certificat medical lel club mta3 weldi|mixte",
        ],
    },
    "PED": {
        "objets": [
            "la visite du premier mois de mon bébé",
            "les vaccins de ma fille de deux mois",
            "un médecin pour enfants, mon fils a cinq ans",
            "faire suivre la croissance de mon garçon, il est petit pour son âge",
            "le contrôle des neuf mois du petit",
            "un certificat pour l'école de mon fils",
            "le suivi de mon nouveau-né qui sort de la maternité",
            "un médecin spécialisé dans les enfants, pour ma fille de trois ans",
            "vérifier si mon fils est allergique à certains aliments",
            "le suivi de l'asthme de ma petite",
            "peser et mesurer mon bébé comme chaque mois",
            "le rappel de vaccin de mon enfant de six ans",
        ],
        "fr": [
            "Je cherche un médecin pour mon bébé de quatre mois",
            "Ma fille a ses vaccins à faire, c'est avec qui ?",
            "Mon fils doit avoir sa visite de contrôle d'enfant",
            "Le carnet de santé dit qu'il faut la visite du neuvième mois",
        ],
        "dia": [
            "n7eb maw3ed l binti esghira, 3andha 3am",
            "weldi lazmou tal9i7 mta3 4 chhour",
            "n7eb tbib s8ar l weldi",
            "binti lazmha certificat lel 9raya|mixte",
            "nheb nchouf tbib atfal l bébé|mixte",
            "el bébé lazmou contrôle mta3 chhar|mixte",
            "weldi s8ir 3la 3omrou, n7eb nchouf el croissance mte3ou|mixte",
            "n7eb maw3ed lel s8ir mta3i, 3andou 9 chhour",
        ],
    },
    "GYN": {
        "objets": [
            "le suivi de ma grossesse, je suis à deux mois",
            "le frottis de contrôle que je fais tous les trois ans",
            "me faire poser un stérilet",
            "enlever mon stérilet",
            "parler de contraception avec une spécialiste",
            "l'échographie des douze semaines",
            "l'écho morphologique du deuxième trimestre",
            "la visite après mon accouchement",
            "un bilan parce qu'on n'arrive pas à avoir un bébé",
            "parler de la ménopause avec un médecin",
            "la dernière échographie avant l'accouchement",
            "un médecin pour femmes, c'est mon contrôle annuel",
        ],
        "fr": [
            "Je suis enceinte, je voudrais être suivie chez vous",
            "J'ai accouché il y a six semaines, je dois faire ma visite",
            "Je voudrais changer de moyen de contraception",
            "Il faut que je fasse mon frottis cette année",
        ],
        "dia": [
            "ena 7amel fi chhar el theleth, n7eb na3mel suivi|mixte",
            "n7eb nna77i el stérilet|mixte",
            "nheb maw3ed 3and tbiba nsa",
            "n7eb na3mel écho mta3 el 7mal|mixte",
            "ba3d ma weldt, lazemni contrôle|mixte",
            "n7eb n7ot stérilet|mixte",
            "mrti 7amel, n7ebou nchoufou tbib",
            "n7eb na3mel frottis|mixte",
        ],
    },
    "CAR": {
        "objets": [
            "un électrocardiogramme demandé par mon médecin",
            "une échographie du cœur",
            "porter l'appareil qui enregistre le rythme du cœur pendant 24 heures",
            "mesurer ma tension pendant une journée entière avec un boîtier",
            "un test d'effort sur vélo",
            "faire vérifier mon pacemaker",
            "le bilan du cœur avant mon opération",
            "un certificat du cœur pour faire du sport en compétition",
            "un doppler des artères du cou",
            "mon contrôle annuel chez le spécialiste du cœur",
            "faire contrôler mon cœur, mon père a eu des problèmes cardiaques",
            "le suivi de mon cœur après mon infarctus de l'an dernier",
        ],
        "fr": [
            "Le chirurgien veut un avis du spécialiste du cœur avant l'opération",
            "Il faut que je fasse vérifier ma pile cardiaque",
            "On m'a demandé un tracé du cœur pour mon dossier",
            "Je voudrais un rendez-vous avec le médecin du cœur",
        ],
        "dia": [
            "n7eb na3mel électro mta3 el galb|mixte",
            "nheb nchouf tbib el 9alb",
            "lazemni écho 3al galb|mixte",
            "bouya 3andou pacemaker, lazmou contrôle|mixte",
            "n7eb na3mel test d'effort|mixte",
            "nheb maw3ed m3a docteur mta3 el galb",
            "ommi lazemha holter|mixte",
            "9bal el opération lazemni bilan galb|mixte",
        ],
    },
    "DER": {
        "objets": [
            "faire examiner mes grains de beauté",
            "un traitement contre l'acné de mon fils",
            "brûler une verrue sous le pied",
            "une épilation définitive au laser",
            "un peeling du visage",
            "une injection pour les rides",
            "ma chute de cheveux",
            "mon eczéma qui revient chaque hiver",
            "le suivi de mon psoriasis",
            "un médecin de la peau",
            "faire contrôler une tache qui a changé de couleur",
            "un prélèvement de peau demandé par mon médecin",
        ],
        "fr": [
            "Je voudrais voir un spécialiste de la peau",
            "Je perds mes cheveux par poignées, je voudrais consulter",
            "Je voudrais faire enlever mes poils au laser",
            "Mon médecin veut qu'un spécialiste regarde mes grains de beauté",
        ],
        "dia": [
            "n7eb nchouf tbib jeld",
            "cha3ri tay7 barcha, n7eb nchouf tbib",
            "n7eb na3mel laser lel chi3r|mixte",
            "weldi 3andou boutons fi wejhou, n7eb traitement|mixte",
            "nheb nna77i verrue|mixte",
            "n7eb maw3ed lel peeling|mixte",
            "3andi grains de beauté n7eb n9assarhom|mixte",
            "tbib el jeld mawjoud ?",
        ],
    },
    "ORL": {
        "objets": [
            "un test d'audition pour mon grand-père",
            "enlever un bouchon de cire dans l'oreille",
            "faire regarder mes amygdales, elles reviennent tout le temps",
            "les végétations de mon fils",
            "un examen du nez avec une petite caméra",
            "mon ronflement, ma femme ne dort plus",
            "un médecin des oreilles, du nez et de la gorge",
            "mesurer mon audition pour un appareil auditif",
            "le suivi de ma sinusite chronique",
            "un examen du tympan de ma fille",
            "faire déboucher mes oreilles",
            "un bilan des sifflements que j'entends en permanence",
        ],
        "fr": [
            "Je voudrais faire tester mon audition",
            "Mon médecin m'envoie chez le spécialiste des oreilles",
            "Il faudrait opérer les amygdales de mon fils, je voudrais un avis",
            "Je voudrais un lavage d'oreilles",
        ],
        "dia": [
            "n7eb na3mel test lel sam3|mixte",
            "nheb nchouf tbib wdhen",
            "jeddi mayesma3ch mli7, n7eb test|mixte",
            "weldi lazmou na77i el amygdales|mixte",
            "n7eb nna77i bouchon mel wdhen|mixte",
            "nchakhar barcha fi elil, n7eb nchouf tbib",
            "tbib el wdhnin w el 7a9 mawjoud ?",
            "n7eb maw3ed ORL lel sinus|mixte",
        ],
    },
    "OPH": {
        "objets": [
            "vérifier si j'ai besoin de nouveaux verres",
            "un fond d'œil, je suis diabétique",
            "mesurer la pression dans mes yeux",
            "le champ visuel demandé par mon médecin",
            "un examen de la rétine",
            "ma cataracte, je voudrais un avis pour l'opération",
            "mon fils qui louche un peu",
            "des lentilles de contact",
            "une opération des yeux au laser pour ne plus porter de lunettes",
            "un médecin des yeux",
            "contrôler la vue de ma fille avant la rentrée",
            "le suivi de mon glaucome",
        ],
        "fr": [
            "Mes lunettes ne sont plus adaptées, je voudrais refaire ma correction",
            "Je voudrais un rendez-vous chez le spécialiste des yeux",
            "Ma mère doit faire contrôler sa cataracte",
            "Je voudrais passer aux lentilles",
        ],
        "dia": [
            "n7eb nchouf tbib 3inin",
            "lazemni nbadel les lunettes, n7eb n9is na9ri|mixte",
            "ommi 3andha cataracte, n7eb maw3ed|mixte",
            "binti lazemha contrôle 3inin 9bal el 9raya",
            "n7eb na3mel fond d'oeil|mixte",
            "n7eb na3mel lentilles|mixte",
            "weldi y5azer m3awej, n7eb tbib 3inin",
            "n7eb na3mel laser lel 3inin bech nna77i el nadharat",
        ],
    },
    "ORT": {
        "objets": [
            "enlever le plâtre de mon fils",
            "un avis sur une prothèse de hanche",
            "une infiltration dans l'épaule",
            "le contrôle après mon opération du genou",
            "le suivi de ma fracture du poignet",
            "un spécialiste des os et des articulations",
            "un avis chirurgical pour ma hernie discale",
            "mon canal carpien, on m'a parlé d'opération",
            "ma cheville après l'entorse du mois dernier",
            "mon ménisque déchiré",
            "une prothèse du genou pour ma mère",
            "la consultation de contrôle de ma fracture",
        ],
        "fr": [
            "On doit m'enlever le plâtre la semaine prochaine",
            "Le généraliste m'envoie chez l'orthopédiste pour mon ménisque",
            "Je voudrais un rendez-vous chez le chirurgien des os",
            "Je dois revoir le chirurgien après ma prothèse",
        ],
        "dia": [
            "n7eb nna77i el jebira|mixte",
            "weldi tkasret yeddou, n7eb contrôle|mixte",
            "ommi lazemha prothèse fi rokbetha|mixte",
            "n7eb nchouf tbib el 3dham",
            "ba3d el opération mta3 rokbti, lazemni contrôle|mixte",
            "n7eb infiltration fi ktfi|mixte",
            "n7eb maw3ed m3a orthopédiste|mixte",
            "el ménisque mta3i ma9tou3, n7eb ra2y tbib|mixte",
        ],
    },
    "GAS": {
        "objets": [
            "une fibroscopie de l'estomac",
            "une coloscopie de dépistage, j'ai cinquante ans",
            "le test du souffle pour la bactérie de l'estomac",
            "le suivi de mon hépatite",
            "un spécialiste du foie",
            "mon reflux qui ne passe pas malgré le traitement",
            "mes hémorroïdes",
            "un régime sans gluten, on soupçonne une maladie cœliaque",
            "un spécialiste de la digestion",
            "le contrôle après l'ablation de mes polypes",
            "la caméra dans l'estomac prescrite par mon médecin",
            "un examen de l'intestin",
        ],
        "fr": [
            "On m'a prescrit une coloscopie, je voudrais une date",
            "Je voudrais voir un gastro-entérologue",
            "Je dois faire un examen de l'estomac par la bouche",
            "Mon médecin m'envoie chez le spécialiste du ventre",
        ],
        "dia": [
            "n7eb na3mel fibroscopie|mixte",
            "nheb nchouf tbib el kerch",
            "lazemni coloscopie|mixte",
            "3andi hépatite, n7eb suivi m3a tbib kebda|mixte",
            "n7eb na3mel test helicobacter|mixte",
            "n7eb maw3ed m3a gastro|mixte",
            "tbib el ma3da mawjoud ?",
            "bouya lazmou fibroscopie mta3 el ma3da|mixte",
        ],
    },
    "END": {
        "objets": [
            "le suivi de mon diabète",
            "un spécialiste de la thyroïde",
            "une échographie de la thyroïde",
            "apprendre à faire mes injections d'insuline",
            "un capteur pour mesurer mon sucre en continu",
            "un programme pour perdre du poids",
            "un régime avec une diététicienne",
            "un médecin des hormones",
            "mon goitre",
            "le contrôle de mon diabète tous les trois mois",
            "un suivi nutritionnel pour mon fils en surpoids",
            "équilibrer mon sucre, mes chiffres sont trop hauts",
        ],
        "fr": [
            "Je suis diabétique, je voudrais un suivi",
            "Je voudrais voir un endocrinologue",
            "Mon médecin veut qu'un spécialiste regarde ma thyroïde",
            "Je voudrais un rendez-vous avec la nutritionniste",
        ],
        "dia": [
            "3andi sokkor, n7eb suivi|mixte",
            "n7eb nchouf tbib sokkor",
            "lazemni capteur lel sokkor|mixte",
            "n7eb ne5ou régime bech nna9es el miz|mixte",
            "3andi thyroïde, n7eb maw3ed|mixte",
            "n7eb nta3allem nedhreb el insuline|mixte",
            "ommi 3andha sokkor, lazemha contrôle|mixte",
            "n7eb maw3ed m3a diététicienne|mixte",
        ],
    },
    "NEU": {
        "objets": [
            "un électroencéphalogramme",
            "un examen des nerfs du bras",
            "le suivi de mes migraines",
            "ma mère qui perd la mémoire",
            "le suivi de l'épilepsie de mon fils",
            "le suivi de ma sclérose en plaques",
            "un médecin des nerfs",
            "un avis spécialisé, mon père a des troubles de mémoire",
            "l'enregistrement de l'activité du cerveau",
            "un bilan de la mémoire",
            "un spécialiste du cerveau",
            "un électromyogramme prescrit par mon médecin",
        ],
        "fr": [
            "Je voudrais voir un neurologue",
            "Mon fils doit faire un EEG",
            "Mon père oublie tout, on voudrait un bilan",
            "Je suis suivie pour une sclérose en plaques, je viens d'arriver dans la région",
        ],
        "dia": [
            "n7eb nchouf tbib a3sab",
            "weldi 3andou épilepsie, n7eb suivi|mixte",
            "ommi wallet tensa barcha, n7eb bilan mémoire|mixte",
            "lazemni EEG|mixte",
            "n7eb na3mel EMG lel yed|mixte",
            "n7eb maw3ed m3a neurologue|mixte",
            "bouya ynassa barcha, n7ebou nchoufou tbib",
            "3andi migraine, n7eb suivi m3a spécialiste|mixte",
        ],
    },
    "PNE": {
        "objets": [
            "un test de souffle",
            "mon asthme",
            "un enregistrement de ma respiration pendant la nuit",
            "des tests d'allergie au pollen",
            "ma bronchite chronique de fumeur",
            "un spécialiste des poumons",
            "une spirométrie",
            "le suivi de ma BPCO",
            "les tests cutanés pour les allergies respiratoires",
            "un médecin des poumons, j'ai fumé pendant trente ans",
            "un contrôle de mes poumons",
            "l'examen du sommeil prescrit par mon médecin",
        ],
        "fr": [
            "Je voudrais voir un pneumologue",
            "Je suis asthmatique, je voudrais un suivi",
            "Mon médecin m'a demandé des explorations respiratoires",
            "Je voudrais faire des tests d'allergie pour les pollens",
        ],
        "dia": [
            "n7eb nchouf tbib ri2a",
            "3andi asthme, n7eb suivi|mixte",
            "n7eb na3mel test allergie|mixte",
            "lazemni spirométrie|mixte",
            "n7eb maw3ed m3a pneumologue|mixte",
            "bouya 3andou BPCO, lazmou contrôle|mixte",
            "n7eb na3mel test souffle|mixte",
            "tbib el sadr w el ri2a mawjoud ?",
        ],
    },
    "URO": {
        "objets": [
            "une échographie de la prostate",
            "mes calculs aux reins",
            "un spermogramme",
            "une débitmétrie",
            "une cystoscopie",
            "un spécialiste des voies urinaires",
            "le suivi de ma prostate",
            "un bilan d'infertilité pour mon mari",
            "un examen de la vessie par caméra",
            "un médecin pour la prostate de mon père",
            "le contrôle après mes coliques néphrétiques",
            "une échographie de la vessie",
        ],
        "fr": [
            "Je voudrais voir un urologue",
            "Mon mari doit faire un spermogramme",
            "On m'a trouvé des calculs, je voudrais un suivi",
            "Mon père doit faire contrôler sa prostate",
        ],
        "dia": [
            "n7eb nchouf urologue|mixte",
            "3andi hsat fel kelwa, n7eb suivi",
            "bouya lazmou contrôle mta3 el prostate|mixte",
            "rajli lazmou spermogramme|mixte",
            "n7eb na3mel écho prostate|mixte",
            "n7eb maw3ed m3a tbib el kla",
            "lazemni cystoscopie|mixte",
            "tbib el boul mawjoud ?",
        ],
    },
    "DEN": {
        "objets": [
            "un détartrage",
            "soigner une carie",
            "arracher une dent de sagesse",
            "une dévitalisation",
            "un blanchiment des dents",
            "un appareil dentaire pour ma fille",
            "une couronne",
            "un implant",
            "une radio panoramique des dents",
            "un dentiste pour enfants",
            "changer un plombage qui est tombé",
            "un nettoyage des dents",
        ],
        "fr": [
            "Je voudrais un rendez-vous chez le dentiste",
            "Mon plombage est tombé, il faut le refaire",
            "Je voudrais me faire blanchir les dents",
            "Ma fille a besoin de bagues",
        ],
        "dia": [
            "n7eb nchouf tbib snan",
            "lazemni n9alla3 dhers el 39al",
            "n7eb na3mel détartrage|mixte",
            "binti lazemha appareil lel snan|mixte",
            "n7eb nsalla7 dhers",
            "n7eb na3mel blanchiment|mixte",
            "n7eb implant|mixte",
            "weldi lazmou tbib snan lel s8ar",
        ],
    },
    "KIN": {
        "objets": [
            "des séances de rééducation du genou",
            "la rééducation de mon dos",
            "la rééducation de l'épaule après mon opération",
            "la rééducation après mon plâtre",
            "la rééducation du périnée après mon accouchement",
            "la kiné respiratoire de mon bébé",
            "un premier bilan chez le kiné",
            "dix séances de kiné prescrites par mon médecin",
            "retrouver de la mobilité après ma fracture",
            "un kinésithérapeute",
            "remuscler ma jambe après l'opération",
            "les séances de rééducation de mon père après sa prothèse",
        ],
        "fr": [
            "J'ai une ordonnance pour des séances de kinésithérapie",
            "Je voudrais un kiné pour ma rééducation",
            "Mon bébé doit faire de la kiné respiratoire",
            "Après mon accouchement on m'a prescrit une rééducation périnéale",
        ],
        "dia": [
            "n7eb na3mel séances kiné|mixte",
            "lazemni rééducation lel rokba|mixte",
            "ba3d el jebira lazemni kiné|mixte",
            "el bébé lazmou kiné respiratoire|mixte",
            "n7eb maw3ed m3a kiné lel dhar|mixte",
            "3andi wasfa mta3 10 séances kiné|mixte",
            "bouya lazmou rééducation ba3d el opération|mixte",
            "n7eb na3mel rééducation lel ktef|mixte",
        ],
    },
    "LAB": {
        "objets": [
            "une prise de sang",
            "une analyse du cholestérol",
            "un dosage de la TSH",
            "l'hémoglobine glyquée",
            "un test de grossesse par prise de sang",
            "une analyse d'urine",
            "un bilan du foie",
            "un bilan des reins",
            "une sérologie",
            "une prise de sang à domicile pour ma grand-mère",
            "connaître mon groupe sanguin",
            "un test PCR",
        ],
        "fr": [
            "Je voudrais faire des analyses de sang",
            "Mon médecin m'a prescrit un bilan sanguin complet",
            "Est-ce qu'une infirmière peut venir faire la prise de sang à la maison ?",
            "Je dois faire l'hyperglycémie provoquée, je suis enceinte",
        ],
        "dia": [
            "n7eb na3mel ta7lil dam",
            "lazemni ta7lil cholestérol|mixte",
            "n7eb na3mel ta7lil boul",
            "n7eb na3mel ta7lil grossesse|mixte",
            "jedda mta3i ma tnajemch tji, fama prise de sang fel dar ?|mixte",
            "n7eb na3ref groupe sanguin mte3i|mixte",
            "lazemni test PCR bech nsafer|mixte",
            "tbib kteb li ta7alil, n7eb na3melhom",
        ],
    },
    "IMG": {
        "objets": [
            "une radio des poumons",
            "une mammographie de dépistage",
            "une échographie des seins",
            "un scanner de la tête",
            "une IRM du genou",
            "une IRM du dos",
            "une ostéodensitométrie",
            "un doppler des veines des jambes",
            "un scanner de l'abdomen",
            "une échographie abdominale",
            "une radio de la main",
            "une IRM du cerveau",
        ],
        "fr": [
            "On m'a prescrit une IRM, je voudrais une date",
            "Je dois faire ma mammographie de dépistage",
            "Il me faut une radio du thorax pour le travail",
            "Mon médecin a demandé un scanner",
        ],
        "dia": [
            "n7eb na3mel radio lel sadr|mixte",
            "lazemni IRM fel rokba|mixte",
            "n7eb na3mel scanner|mixte",
            "ommi lazemha mammographie|mixte",
            "n7eb na3mel écho lel kerch|mixte",
            "tbib kteb li IRM lel dhar|mixte",
            "n7eb na3mel doppler lel sa9in|mixte",
            "n7eb na3mel radio lel yed|mixte",
        ],
    },
    "PSY": {
        "objets": [
            "voir un psychologue",
            "une thérapie, je traverse une période difficile",
            "un psychiatre pour mon frère",
            "un psychologue pour mon fils de douze ans",
            "un bilan d'orthophonie pour ma fille qui parle peu",
            "des séances d'orthophonie",
            "parler à quelqu'un, je ne vais pas bien moralement",
            "un suivi psychologique après un deuil",
            "le suivi de mon traitement chez le psychiatre",
            "une psychothérapie",
            "le retard de langage de mon garçon",
            "un soutien psychologique pour mon couple",
        ],
        "fr": [
            "Je voudrais consulter un psychologue",
            "Mon fils bégaie, on nous a conseillé une orthophoniste",
            "Je voudrais être suivi par un psychiatre",
            "Je cherche quelqu'un à qui parler, un psy",
        ],
        "dia": [
            "n7eb nchouf psychologue|mixte",
            "weldi ma yetkallemch mli7, n7eb orthophoniste|mixte",
            "n7eb na7ki m3a 7ad, 7ali mouch mli7",
            "n7eb maw3ed m3a psychiatre|mixte",
            "binti lazemha suivi psychologique|mixte",
            "n7eb séances thérapie|mixte",
            "5ouya lazmou tbib nafsani",
            "n7eb nchouf tbib nafsani",
        ],
    },
    "RHU": {
        "objets": [
            "mon arthrose",
            "le suivi de ma polyarthrite",
            "mon ostéoporose",
            "un rhumatologue",
            "un spécialiste des rhumatismes",
            "le suivi du traitement de ma polyarthrite",
            "un avis sur mon ostéoporose après la densitométrie",
            "l'arthrose de ma mère",
            "un médecin des rhumatismes",
            "le suivi de mes rhumatismes",
            "mon traitement contre l'ostéoporose",
            "le contrôle de ma polyarthrite rhumatoïde",
        ],
        "fr": [
            "Je voudrais voir un rhumatologue",
            "Je suis suivie pour une polyarthrite, je voudrais un rendez-vous",
            "Ma densitométrie montre une ostéoporose, je dois voir un spécialiste",
            "Ma mère a de l'arthrose, elle a besoin d'un suivi",
        ],
        "dia": [
            "n7eb nchouf rhumatologue|mixte",
            "ommi 3andha arthrose, n7eb suivi|mixte",
            "3andi polyarthrite, n7eb maw3ed|mixte",
            "n7eb tbib rhumatisme|mixte",
            "3andi ostéoporose, n7eb suivi|mixte",
            "bouya lazmou rhumato|mixte",
            "n7eb maw3ed m3a tbib el rhumatisme|mixte",
            "jedda 3andha ostéoporose, lazemha tbib|mixte",
        ],
    },
    "CHI": {
        "objets": [
            "ma hernie inguinale",
            "enlever un kyste dans le dos",
            "un lipome sur le bras",
            "la consultation d'anesthésie avant mon opération",
            "enlever mes points de suture",
            "refaire mon pansement",
            "un avis pour l'opération de ma vésicule",
            "un chirurgien",
            "un avis chirurgical pour ma hernie",
            "la consultation avec l'anesthésiste",
            "faire enlever une petite boule sous la peau",
            "le contrôle après mon opération de la vésicule",
        ],
        "fr": [
            "Je dois voir l'anesthésiste avant mon intervention",
            "Il faut m'enlever les fils de ma cicatrice",
            "Je voudrais un rendez-vous avec un chirurgien pour ma hernie",
            "J'ai des calculs dans la vésicule, on m'a parlé d'opération",
        ],
        "dia": [
            "n7eb nchouf chirurgien|mixte",
            "lazemni nna77i el 5ayt mel ja77",
            "n7eb na3mel pansement|mixte",
            "3andi hernie, n7eb ra2y chirurgien|mixte",
            "9bal el opération lazemni anesthésiste|mixte",
            "n7eb nna77i kyste|mixte",
            "3andi 7jar fel vésicule, n7eb maw3ed|mixte",
            "n7eb maw3ed m3a tbib el 3amaliyet",
        ],
    },
}

# Symptômes SEULS → MG (strate MG_symptomes). Organes compris : « j'ai mal au genou » n'est pas
# une demande d'orthopédie. Le modèle doit apprendre que ces phrases vont chez le généraliste.
SYMPTOMES = [
    "J'ai très mal au genou depuis une semaine|fr",
    "Je vois de plus en plus flou de loin|fr",
    "J'ai des douleurs dans la poitrine quand je monte les escaliers|fr",
    "J'ai mal aux dents depuis hier|fr",
    "Ma peau gratte partout depuis quelques jours|fr",
    "J'ai la tête qui tourne quand je me lève|fr",
    "J'ai des maux de tête tous les matins|fr",
    "Je tousse beaucoup la nuit|fr",
    "J'ai des brûlures d'estomac après les repas|fr",
    "Je suis essoufflé au moindre effort|fr",
    "J'ai une douleur dans le bas du dos|fr",
    "J'ai les jambes lourdes le soir|fr",
    "Mon fils a mal au ventre tous les matins|fr",
    "J'ai mal à l'épaule quand je lève le bras|fr",
    "J'entends un sifflement dans l'oreille|fr",
    "J'ai le nez bouché depuis un mois|fr",
    "Ma fille a des boutons rouges sur le visage|fr",
    "J'ai souvent envie d'uriner la nuit|fr",
    "Je perds du poids sans raison|fr",
    "J'ai mal aux articulations des mains le matin|fr",
    "J'ai des fourmillements dans les pieds|fr",
    "J'ai les yeux rouges et qui piquent|fr",
    "J'ai mal à la gorge quand j'avale|fr",
    "Je suis tout le temps fatiguée ces derniers temps|fr",
    "J'ai des palpitations le soir|fr",
    "Mon père a du mal à uriner|fr",
    "J'ai une boule sous l'aisselle|fr",
    "J'ai des règles très douloureuses|fr",
    "Je n'arrive plus à dormir la nuit|fr",
    "Mon bébé pleure beaucoup et ne mange pas bien|fr",
    "J'ai mal à la cheville depuis que je suis tombé|fr",
    "J'ai des diarrhées depuis trois jours|fr",
    "J'ai soif tout le temps et je bois beaucoup|fr",
    "Ma mère oublie souvent ce qu'elle a fait la veille|fr",
    "J'ai mal au poignet quand j'écris|fr",
    "J'ai une tache sur la peau qui gratte|fr",
    "3andi wji3a fi rokbti|darija",
    "na9ri wallet tetsakker 3liya|darija",
    "rasi youja3ni kol sbe7|darija",
    "nekko7 barcha fel lil|darija",
    "kerchi youja3ni ba3d el makla|darija",
    "dhari youja3ni barcha|darija",
    "snani youj3ouni|darija",
    "jeldi yekelni|darija",
    "nod5el fel toilette barcha fel lil|darija",
    "3inaya 7amrin w y7ar9ou|darija",
    "7al9i youja3ni ki nbla3|darija",
    "ra9ba mta3i tou3a w ma nar9odch|darija",
    "weldi s5oun w ma yekelch|darija",
    "3andi wji3a fi ktfi ki narfa3 yeddi|darija",
    "nod5ol nta3ab ki nmchi chwaya|darija",
    "rjliya t9al fel 3chiya|darija",
    "wdhni tsaffer|darija",
    "binti 3andha 7boub fi wejhha|darija",
    "j'ai mal au ventre, kerchi youja3ni barcha|mixte",
    "3andi des vertiges ki n9oum|mixte",
    "je tousse barcha w 3andi s5ana|mixte",
    "3andi douleur fi dhari|mixte",
    "nhess b fatigue kbira|mixte",
    "3andi des brûlures ki nboul|mixte",
]


def _faute(texte: str, rng: random.Random) -> str:
    """Une faute de transcription simulée dans un mot d'au moins 5 lettres (comme à l'étape 5)."""
    mots = texte.split()
    idx = [i for i, m in enumerate(mots) if len(m) >= 5 and m.isalpha()]
    if not idx:
        return texte
    i = rng.choice(idx)
    m, j = mots[i], rng.randrange(1, len(mots[i]) - 1)
    op = rng.choice(["supprimer", "doubler", "inverser"])
    mots[i] = (m[:j] + m[j + 1:] if op == "supprimer" else
               m[:j] + m[j] + m[j:] if op == "doubler" else
               m[:j - 1] + m[j] + m[j - 1] + m[j + 1:])
    return " ".join(mots)


def _texte_langue(s: str, defaut: str) -> tuple[str, str]:
    """« texte|langue » → (texte, langue) ; sans « | », la langue par défaut."""
    if "|" in s:
        t, l = s.rsplit("|", 1)
        return t, l
    return s, defaut


def main() -> int:
    """Assemble le jeu du classifieur de spécialité (≈ 800 phrases, 20 spécialités) et l'écrit en CSV."""
    rng = random.Random(GRAINE)
    lignes: list[dict] = []

    def add(texte, code, strate, langue, source, groupe):
        """Ajoute une phrase étiquetée (texte, code de spécialité, strate, langue, source, groupe)."""
        lignes.append(dict(texte=texte, specialite=code, strate=strate, langue=langue,
                           source=source, groupe=groupe))

    g = 0
    for code, d in DONNEES.items():
        for o in d["objets"]:
            g += 1
            cadres = rng.sample(CADRES_FR, 2)
            add(cadres[0].format(o=o), code, code, "fr", "gabarit", f"G{g:04d}")
            p2 = cadres[1].format(o=o)
            if rng.random() < 0.5:
                add(_faute(p2, rng), code, code, "fr", "gabarit+fautes", f"G{g:04d}")
            else:
                add(p2, code, code, "fr", "gabarit", f"G{g:04d}")
        for s in d["fr"]:
            g += 1
            add(s, code, code, "fr", "manuel", f"M{g:04d}")
        for s in d["dia"]:
            g += 1
            t, l = _texte_langue(s, "darija")
            add(t, code, code, l, "manuel", f"M{g:04d}")
    for s in SYMPTOMES:
        g += 1
        t, l = _texte_langue(s, "fr")
        add(t, "MG", "MG_symptomes", l, "manuel", f"M{g:04d}")

    # --- aucune phrase des jeux d'évaluation (416, holdouts), ni doublon interne
    import pandas as pd
    interdits = [normaliser(t) for f in INTERDITS for t in pd.read_csv(f).texte.astype(str)]
    vus, gardees, refusees = set(), [], []
    for l in lignes:
        n = normaliser(l["texte"])
        proche = max((fuzz.ratio(n, i) for i in interdits), default=0)
        if n in vus or proche >= 90:
            refusees.append((l["texte"], round(proche)))
            continue
        vus.add(n)
        gardees.append(l)

    # --- le gazetteer (Bot de l'étape 5) trouve-t-il déjà la bonne spécialité ?
    from clinibot.bot import Bot
    bot = Bot()
    for l in gardees:
        r = bot.identifier(l["texte"])
        spec = "MG" if r.action == "proposer_MG" else (
            bot.prestations[r.candidats[0].prestation_id].specialite if r.candidats else None)
        l["gazetteer"] = int(spec == l["specialite"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "texte", "specialite", "strate", "langue", "source",
                                          "groupe", "gazetteer"])
        w.writeheader()
        for i, l in enumerate(gardees, 1):
            w.writerow({"id": f"S{i:04d}", **l})

    df = pd.DataFrame(gardees)
    print(f"{len(df)} phrases → {OUT.relative_to(ROOT)} ({len(refusees)} refusées : trop proches "
          "d'un jeu d'évaluation ou doublons)")
    for t, p in refusees:
        print(f"  refusée ({p}) : {t}")
    print(df.groupby("specialite").size().to_string())
    print(df.groupby(["langue", "source"]).size().to_string())
    print(f"gazetteer déjà correct : {df.gazetteer.mean():.0%}  "
          f"(MG symptômes {df[df.strate == 'MG_symptomes'].gazetteer.mean():.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
