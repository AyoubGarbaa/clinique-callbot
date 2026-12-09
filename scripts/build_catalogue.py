"""Génère le catalogue fictif de la clinique (WP1).

Sorties (data/catalogue/) :
  - catalogue.csv   : ~180 prestations (spécialité → type → prestation)
  - specialites.csv : spécialités + mots-clés (filtre A du bot)
  - medecins.csv    : médecins fictifs et jours de consultation
  - confusions.csv  : paires de prestations confondables

Usage : python scripts/build_catalogue.py
Toutes les données sont FICTIVES (aucune donnée réelle de patient ni de médecin).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "catalogue"

TYPES = {
    "C1": "première consultation",
    "CT": "consultation de contrôle",
    "AT": "acte technique",
    "AN": "analyse",
    "VA": "vaccination",
    "BI": "bilan / certificat",
    "SE": "séance",
}
# Drapeaux : J = à jeun · O = ordonnance requise · S = questions de sécurité fixes
# (grossesse, stimulateur cardiaque, allergie, anticoagulants) → toute réponse
# positive est transmise à un humain.

# Chaque spécialité : code, nom, mots-clés (FR | dialecte latin | arabe),
# contraintes (age_min, age_max, sexe), liste de prestations
# "Nom|TYPE|durée_min|drapeaux|mots-clés séparés par ;"
SPECIALITES = [
    ("MG", "Médecine générale", "généraliste;médecin traitant;médecin de famille;tbib;docteur;طبيب عام", (None, None, None), [
        "Consultation de médecine générale|C1|20||consultation;voir un médecin;tbib 3am",
        "Consultation de contrôle en médecine générale|CT|15||contrôle;revoir le médecin",
        "Certificat médical d'aptitude sportive|BI|15||certificat sport;certificat salle de sport;certificat club",
        "Certificat médical pour le travail|BI|15||certificat travail;certificat médical employeur",
        "Renouvellement d'ordonnance|CT|15||renouveler ordonnance;ordonnance;wasfa",
        "Consultation pré-voyage|C1|20||voyage;vaccins voyage;omra;hajj",
        "Bilan de santé annuel|BI|40|J|check-up;bilan complet;bilan de santé",
        "Consultation d'aide au sevrage tabagique|C1|30||arrêter de fumer;tabac;cigarette;dokhan",
        "Téléconsultation de médecine générale|C1|15||téléconsultation;consultation vidéo;à distance",
        "Vaccination antigrippale adulte|VA|10||vaccin grippe;grippe;vaccin anti-grippe",
        "Rappel de vaccin antitétanique|VA|10||tétanos;vaccin tétanos;rappel vaccin",
    ]),
    ("PED", "Pédiatrie", "pédiatre;enfant;bébé;nourrisson;sghir;صغير;طبيب أطفال", (0, 15, None), [
        "Première consultation pédiatrique|C1|30||pédiatre;consultation enfant;consultation bébé",
        "Consultation pédiatrique de contrôle|CT|20||contrôle pédiatre;revoir le pédiatre",
        "Examen du nourrisson du premier mois|BI|30||visite premier mois;bébé un mois",
        "Examen du neuvième mois|BI|30||visite neuf mois;bébé 9 mois",
        "Vaccination de l'enfant (calendrier national)|VA|15||vaccin bébé;vaccin enfant;tal9i7;تلقيح",
        "Certificat d'aptitude scolaire ou sportif pour enfant|BI|15||certificat école;certificat sport enfant",
        "Consultation asthme de l'enfant|C1|30||asthme enfant;bronchiolite",
        "Bilan de croissance|BI|30||croissance;taille enfant;poids enfant",
        "Consultation de sortie de maternité|C1|30||nouveau-né;sortie maternité",
        "Consultation allergie alimentaire de l'enfant|C1|30||allergie enfant;allergie alimentaire",
    ]),
    ("GYN", "Gynécologie-obstétrique", "gynécologue;gynéco;gyné;femme;grossesse;enceinte;طبيب نساء", (12, None, "F"), [
        "Consultation gynécologique|C1|30||consultation gynéco;gynécologue",
        "Suivi de grossesse (consultation prénatale)|CT|30||suivi grossesse;enceinte;prénatal;7amel",
        "Échographie obstétricale du premier trimestre|AT|30||écho datation;écho premier trimestre;écho 12 semaines",
        "Échographie morphologique du deuxième trimestre|AT|45||écho morphologique;écho 22 semaines",
        "Échographie du troisième trimestre|AT|30||écho troisième trimestre;écho 32 semaines",
        "Frottis cervico-vaginal|AT|20||frottis;dépistage col",
        "Pose de stérilet|AT|30|S|stérilet;DIU;pose stérilet",
        "Retrait de stérilet|AT|20||enlever stérilet;retrait DIU",
        "Consultation contraception|C1|20||contraception;pilule;implant",
        "Échographie pelvienne|AT|20||écho pelvienne;écho utérus;écho ovaires",
        "Consultation infertilité féminine|C1|45||infertilité;avoir un enfant;PMA",
        "Consultation post-natale|CT|30||après accouchement;post-partum",
        "Consultation ménopause|C1|30||ménopause",
    ]),
    ("CAR", "Cardiologie", "cardiologue;cardio;cœur;coeur;galb;9alb;قلب", (None, None, None), [
        "Consultation cardiologique|C1|30||cardiologue;consultation cardio",
        "Consultation de contrôle cardiologique|CT|20||contrôle cardio;revoir cardiologue",
        "Électrocardiogramme (ECG)|AT|15||ECG;électro;électrocardiogramme",
        "Échographie cardiaque|AT|30||écho cœur;échocardiographie;écho cardiaque;ETT",
        "Pose d'un Holter ECG 24 heures|AT|20||holter;holter cardiaque;holter rythmique",
        "Pose d'un Holter tensionnel (MAPA)|AT|20||MAPA;holter tension;tension 24 heures",
        "Épreuve d'effort|AT|45|S|test d'effort;épreuve d'effort;vélo cardio",
        "Contrôle de stimulateur cardiaque|CT|30||contrôle pacemaker;pacemaker;pile cardiaque",
        "Bilan cardiologique pré-opératoire|BI|30||bilan avant opération cardio;pré-op cardio",
        "Certificat cardiologique pour le sport|BI|30||certificat cardio sport",
        "Échographie doppler des artères du cou|AT|30||doppler carotides;écho doppler cou",
    ]),
    ("DER", "Dermatologie", "dermatologue;dermato;peau;jeld;جلد", (None, None, None), [
        "Consultation dermatologique|C1|20||dermatologue;dermato;problème de peau",
        "Contrôle des grains de beauté (dermatoscopie)|AT|30||grains de beauté;naevus;dermatoscopie;taches",
        "Consultation acné|C1|20||acné;boutons",
        "Cryothérapie des verrues|AT|15||verrues;azote;brûler verrue",
        "Biopsie cutanée|AT|30|S|biopsie peau",
        "Consultation chute de cheveux|C1|20||chute cheveux;alopécie;cheveux",
        "Consultation eczéma ou allergie cutanée|C1|20||eczéma;allergie peau;démangeaisons",
        "Peeling (dermatologie esthétique)|SE|45||peeling;esthétique visage",
        "Séance d'épilation laser|SE|30||épilation laser;laser poils",
        "Injection d'acide hyaluronique|AT|30|S|acide hyaluronique;injection rides;filler",
        "Consultation psoriasis|C1|20||psoriasis",
    ]),
    ("ORL", "ORL", "ORL;oreille;nez;gorge;wdhen;أنف أذن حنجرة", (None, None, None), [
        "Consultation ORL|C1|20||ORL;oreilles;gorge",
        "Audiogramme|AT|30||audiogramme;test audition;entendre;sam3",
        "Lavage d'oreille (bouchon de cérumen)|AT|15||bouchon oreille;lavage oreille;cérumen",
        "Nasofibroscopie|AT|20||fibroscopie nasale;nasofibroscopie",
        "Consultation vertiges|C1|30||vertiges;tête qui tourne",
        "Consultation sinusite|C1|20||sinusite;sinus",
        "Bilan des acouphènes|BI|30||acouphènes;sifflements oreille",
        "Tympanométrie|AT|15||tympanométrie;tympan",
        "Consultation ronflement et apnée du sommeil|C1|30||ronflement;apnée sommeil",
        "Consultation ORL de l'enfant (amygdales, végétations)|C1|20||amygdales;végétations;ORL enfant",
    ]),
    ("OPH", "Ophtalmologie", "ophtalmologue;ophtalmo;ophtalmologiste;yeux;œil;oeil;3inin;عيون", (None, None, None), [
        "Consultation ophtalmologique|C1|20||ophtalmo;consultation yeux",
        "Mesure de la vue (réfraction)|AT|15||mesure vue;lunettes;réfraction;voir flou",
        "Fond d'œil|AT|30||fond d'œil;fond d'oeil;dilatation",
        "Mesure de la tension oculaire|AT|15||tension oculaire;tension œil;glaucome",
        "Champ visuel|AT|30||champ visuel",
        "Tomographie rétinienne (OCT)|AT|20||OCT;rétine",
        "Consultation cataracte|C1|30||cataracte",
        "Consultation ophtalmologique de l'enfant (strabisme)|C1|30||strabisme;yeux enfant;loucher",
        "Adaptation de lentilles de contact|AT|30||lentilles;lentilles de contact",
        "Bilan pré-opératoire de chirurgie réfractive (laser)|BI|45||laser yeux;lasik;opération myopie",
    ]),
    ("ORT", "Orthopédie-traumatologie", "orthopédiste;orthopédie;traumato;os;articulation;3dham;عظام", (None, None, None), [
        "Consultation orthopédique|C1|20||orthopédiste;consultation os",
        "Consultation genou|C1|20||genou;ménisque;ligaments",
        "Consultation épaule|C1|20||épaule",
        "Consultation rachis (dos)|C1|20||dos;rachis;hernie discale;mal de dos",
        "Consultation main et poignet|C1|20||main;poignet;canal carpien",
        "Consultation pied et cheville|C1|20||pied;cheville;entorse",
        "Infiltration articulaire|AT|20|S|infiltration;piqûre genou;piqûre épaule",
        "Retrait de plâtre|AT|15||enlever plâtre;plâtre;jebira",
        "Contrôle post-opératoire orthopédique|CT|15||contrôle après opération;post-op",
        "Consultation pré-opératoire de prothèse|BI|30||prothèse genou;prothèse hanche",
    ]),
    ("GAS", "Gastro-entérologie", "gastro-entérologue;gastro;estomac;ventre;kerch;معدة", (None, None, None), [
        "Consultation gastro-entérologique|C1|30||gastro;consultation ventre",
        "Fibroscopie œso-gastro-duodénale|AT|30|J;O;S|fibroscopie;fibro estomac;gastroscopie",
        "Coloscopie|AT|45|J;O;S|coloscopie;colonoscopie",
        "Consultation hépatologie (foie)|C1|30||foie;hépatite;kebda",
        "Test respiratoire Helicobacter pylori|AT|30|J|helicobacter;test souffle estomac",
        "Consultation reflux gastro-œsophagien|C1|20||reflux;brûlures estomac",
        "Consultation proctologie|C1|20||hémorroïdes;proctologie",
        "Consultation maladie cœliaque|C1|30||cœliaque;gluten",
    ]),
    ("END", "Endocrinologie-diabétologie", "endocrinologue;endocrino;diabétologue;diabète;sokkor;thyroïde;سكري", (None, None, None), [
        "Consultation endocrinologique|C1|30||endocrino;hormones",
        "Consultation de diabétologie|C1|30||diabétologue;diabète;sokkor",
        "Consultation de suivi du diabète|CT|20||suivi diabète;contrôle diabète",
        "Éducation thérapeutique du diabète|SE|45||apprendre insuline;éducation diabète",
        "Consultation thyroïde|C1|30||thyroïde;goitre",
        "Échographie thyroïdienne|AT|20||écho thyroïde",
        "Consultation obésité|C1|45||obésité;perdre du poids;surpoids",
        "Consultation diététique|C1|45||diététicien;nutritionniste;régime",
        "Pose de capteur de glycémie|AT|30||capteur glycémie;freestyle;capteur diabète",
    ]),
    ("NEU", "Neurologie", "neurologue;neuro;nerfs;cerveau;أعصاب", (None, None, None), [
        "Consultation neurologique|C1|30||neurologue;neuro",
        "Électroencéphalogramme (EEG)|AT|45||EEG;électroencéphalogramme",
        "Électromyogramme (EMG)|AT|45||EMG;électromyogramme;nerfs bras",
        "Consultation migraine|C1|30||migraine;maux de tête",
        "Consultation mémoire|C1|45||mémoire;oublis;alzheimer",
        "Consultation épilepsie|C1|30||épilepsie;crises",
        "Consultation de suivi sclérose en plaques|CT|30||sclérose en plaques;SEP",
    ]),
    ("PNE", "Pneumologie", "pneumologue;pneumo;poumons;respiration;ria;رئة", (None, None, None), [
        "Consultation pneumologique|C1|30||pneumologue;pneumo",
        "Explorations fonctionnelles respiratoires (spirométrie)|AT|30||EFR;spirométrie;souffle",
        "Consultation asthme de l'adulte|C1|30||asthme",
        "Polygraphie du sommeil|AT|30||polygraphie;enregistrement sommeil",
        "Tests allergologiques respiratoires (prick-tests)|AT|45|S|tests allergie;prick test;allergie pollen",
        "Consultation BPCO|C1|30||BPCO;bronchite chronique",
    ]),
    ("URO", "Urologie", "urologue;uro;prostate;reins;vessie;مسالك بولية", (None, None, None), [
        "Consultation urologique|C1|20||urologue;uro",
        "Échographie vésico-prostatique|AT|20||écho prostate;écho vessie",
        "Consultation calculs rénaux|C1|20||calculs;coliques néphrétiques;hsat",
        "Débitmétrie urinaire|AT|20||débitmétrie",
        "Consultation infertilité masculine|C1|30||infertilité homme;spermogramme",
        "Cystoscopie|AT|30|S|cystoscopie;fibroscopie vessie",
    ]),
    ("DEN", "Médecine dentaire", "dentiste;dentaire;dents;snan;أسنان", (None, None, None), [
        "Consultation dentaire|C1|20||dentiste;mal aux dents;dents",
        "Détartrage|AT|30||détartrage;nettoyage dents",
        "Soin de carie|AT|30||carie;plombage;soin dent",
        "Extraction dentaire|AT|30|S|arracher dent;extraction;dent de sagesse;9la3 sna",
        "Traitement de canal (dévitalisation)|AT|60||dévitalisation;canal;nerf dent",
        "Blanchiment dentaire|AT|60||blanchiment;dents blanches",
        "Consultation orthodontie|C1|30||orthodontie;appareil dentaire;bagues",
        "Pose de couronne dentaire|AT|60||couronne;bridge",
        "Consultation implantologie|C1|30||implant;implant dentaire",
        "Radiographie panoramique dentaire|AT|15|S|panoramique;radio dents",
        "Consultation dentaire de l'enfant|C1|20||dentiste enfant;pédodontie",
    ]),
    ("KIN", "Kinésithérapie-rééducation", "kiné;kinésithérapeute;kinésithérapie;rééducation;علاج طبيعي", (None, None, None), [
        "Séance de rééducation du genou|SE|45|O|rééducation genou;kiné genou",
        "Séance de rééducation du dos|SE|45|O|rééducation dos;kiné dos",
        "Séance de rééducation de l'épaule|SE|45|O|rééducation épaule;kiné épaule",
        "Rééducation après fracture|SE|45|O|rééducation fracture;après plâtre",
        "Rééducation périnéale|SE|30|O|rééducation périnée;périnée",
        "Kinésithérapie respiratoire de l'enfant|SE|30|O|kiné respiratoire;bronchiolite kiné",
        "Bilan kinésithérapique initial|BI|45|O|bilan kiné;première séance kiné",
    ]),
    ("LAB", "Laboratoire d'analyses", "laboratoire;labo;analyses;prise de sang;ta7lil;تحاليل", (None, None, None), [
        "Numération formule sanguine (NFS)|AN|10||NFS;numération;hémogramme",
        "Glycémie à jeun|AN|10|J|glycémie;sucre dans le sang;ta7lil sokkor;sokkor",
        "Bilan lipidique|AN|10|J|cholestérol;triglycérides;bilan lipidique",
        "Bilan thyroïdien (TSH)|AN|10||TSH;bilan thyroïde",
        "Hémoglobine glyquée (HbA1c)|AN|10||HbA1c;hémoglobine glyquée",
        "Test de grossesse sanguin (bêta-HCG)|AN|10||test grossesse;bêta HCG",
        "Examen cytobactériologique des urines (ECBU)|AN|10||ECBU;analyse urine",
        "Bilan hépatique|AN|10|J|bilan foie;transaminases",
        "Bilan rénal (créatinine)|AN|10||créatinine;bilan rein",
        "Sérologies infectieuses|AN|10||sérologie;hépatite B;HIV",
        "Hyperglycémie provoquée par voie orale|AN|120|J|HGPO;test sucre grossesse",
        "Prélèvement sanguin à domicile|AN|15||prise de sang à domicile;infirmier domicile",
        "Test PCR (infections respiratoires)|AN|10||PCR;test covid",
        "Groupe sanguin|AN|10||groupe sanguin;rhésus",
    ]),
    ("IMG", "Imagerie médicale", "radiologie;imagerie;radio;scanner;IRM;échographie;أشعة", (None, None, None), [
        "Radiographie thoracique|AT|15|S|radio thorax;radio poumons",
        "Radiographie osseuse|AT|15|S|radio os;radio genou;radio main",
        "Échographie abdominale|AT|20|J|écho abdomen;écho ventre;écho foie",
        "Échographie mammaire|AT|20||écho seins;écho mammaire",
        "Mammographie|AT|20|S|mammographie;mammo",
        "Scanner cérébral|AT|20|S;O|scanner tête;scanner cérébral",
        "Scanner thoraco-abdomino-pelvien|AT|30|J;S;O|scanner TAP;scanner abdomen",
        "IRM cérébrale|AT|30|S;O|IRM tête;IRM cérébrale",
        "IRM du genou|AT|30|S;O|IRM genou",
        "IRM lombaire|AT|30|S;O|IRM dos;IRM lombaire",
        "Ostéodensitométrie|AT|20||densitométrie;ostéodensitométrie",
        "Échographie doppler veineux des membres inférieurs|AT|30||doppler jambes;doppler veineux;varices",
    ]),
    ("PSY", "Psychiatrie-psychologie", "psychiatre;psychologue;psy;stress;طبيب نفسي", (None, None, None), [
        "Consultation psychiatrique|C1|45||psychiatre",
        "Consultation psychologique|C1|45||psychologue;psy",
        "Séance de psychothérapie|SE|45||psychothérapie;thérapie",
        "Consultation psychologique de l'enfant|C1|45||psychologue enfant",
        "Bilan orthophonique|BI|45||orthophoniste;bilan orthophonie;retard de langage",
        "Séance d'orthophonie|SE|30||séance orthophonie",
    ]),
    ("RHU", "Rhumatologie", "rhumatologue;rhumato;rhumatisme;articulations;روماتيزم", (None, None, None), [
        "Consultation rhumatologique|C1|30||rhumatologue;rhumato",
        "Consultation ostéoporose|C1|30||ostéoporose",
        "Consultation arthrose|C1|30||arthrose",
        "Consultation de suivi polyarthrite|CT|30||polyarthrite",
    ]),
    ("CHI", "Chirurgie générale et anesthésie", "chirurgien;chirurgie;opération;anesthésie;جراحة", (None, None, None), [
        "Consultation de chirurgie générale|C1|20||chirurgien;chirurgie",
        "Consultation hernie|C1|20||hernie;hernie inguinale",
        "Consultation vésicule biliaire|C1|20||vésicule;calculs vésicule",
        "Consultation d'anesthésie pré-opératoire|BI|20||anesthésiste;consultation anesthésie",
        "Pansement et ablation de fils|AT|15||pansement;enlever les fils;points de suture",
        "Petite chirurgie (kyste, lipome)|AT|30|S|kyste;lipome;petite chirurgie",
    ]),
]

# Paires confondables (noms exacts des prestations) → le score de confiance est déclassé.
CONFUSIONS = [
    ("Consultation cardiologique", "Électrocardiogramme (ECG)", "« voir le cardiologue » vs « faire un électro »"),
    ("Électrocardiogramme (ECG)", "Échographie cardiaque", "« électro » vs « écho » (proches à l'oral)"),
    ("Pose d'un Holter ECG 24 heures", "Pose d'un Holter tensionnel (MAPA)", "deux « Holter » différents"),
    ("Consultation dermatologique", "Peeling (dermatologie esthétique)", "médical vs esthétique"),
    ("Consultation gynécologique", "Suivi de grossesse (consultation prénatale)", "gynéco vs suivi de grossesse"),
    ("Échographie obstétricale du premier trimestre", "Échographie pelvienne", "écho « du ventre » chez une femme"),
    ("Consultation endocrinologique", "Consultation de diabétologie", "endocrino vs diabéto"),
    ("Consultation genou", "Séance de rééducation du genou", "orthopédiste vs kiné"),
    ("Consultation rachis (dos)", "Séance de rééducation du dos", "orthopédiste vs kiné"),
    ("Glycémie à jeun", "Hémoglobine glyquée (HbA1c)", "deux analyses « du sucre »"),
    ("Première consultation pédiatrique", "Consultation de médecine générale", "enfant : pédiatre ou généraliste"),
    ("Mesure de la vue (réfraction)", "Consultation ophtalmologique", "« pour des lunettes » vs consultation complète"),
    ("Échographie abdominale", "Consultation gastro-entérologique", "« pour le ventre »"),
    ("Fibroscopie œso-gastro-duodénale", "Coloscopie", "deux endoscopies"),
    ("Fibroscopie œso-gastro-duodénale", "Nasofibroscopie", "deux « fibroscopies »"),
    ("Test de grossesse sanguin (bêta-HCG)", "Échographie obstétricale du premier trimestre", "confirmer une grossesse"),
    ("Consultation psychiatrique", "Consultation psychologique", "psychiatre vs psychologue"),
    ("Consultation thyroïde", "Échographie thyroïdienne", "consultation vs examen"),
    ("Radiographie osseuse", "IRM du genou", "« une radio du genou »"),
    ("Scanner cérébral", "IRM cérébrale", "scanner vs IRM"),
    ("Consultation rhumatologique", "Consultation orthopédique", "rhumato vs ortho pour les articulations"),
    ("Consultation arthrose", "Consultation genou", "douleur au genou"),
    ("Audiogramme", "Lavage d'oreille (bouchon de cérumen)", "« je n'entends plus bien »"),
    ("Consultation dentaire", "Détartrage", "« nettoyage » chez le dentiste"),
    ("Consultation orthodontie", "Consultation implantologie", "deux spécialités dentaires"),
    ("Consultation infertilité féminine", "Consultation infertilité masculine", "bilan d'infertilité du couple"),
    ("Consultation asthme de l'adulte", "Explorations fonctionnelles respiratoires (spirométrie)", "consultation vs examen du souffle"),
    ("Consultation ronflement et apnée du sommeil", "Polygraphie du sommeil", "consultation vs examen du sommeil"),
    ("Consultation obésité", "Consultation diététique", "médecin vs diététicien"),
    ("Consultation d'anesthésie pré-opératoire", "Bilan cardiologique pré-opératoire", "deux bilans « avant opération »"),
]

# Médecins fictifs : (spécialité, nom, jours de consultation, langues)
MEDECINS = [
    ("MG", "Dr Amel Fictif-Ben Ali", "lun;mar;mer;jeu;ven;sam", "fr;ar"),
    ("MG", "Dr Karim Exemple-Trabelsi", "lun;mer;ven;sam", "fr;ar;en"),
    ("PED", "Dr Sonia Modèle-Gharbi", "lun;mar;jeu;sam", "fr;ar"),
    ("PED", "Dr Walid Test-Jaziri", "mer;ven", "fr;ar"),
    ("GYN", "Dr Leila Fictif-Mansour", "lun;mar;jeu", "fr;ar"),
    ("GYN", "Dr Rim Exemple-Haddad", "mer;ven;sam", "fr;ar;en"),
    ("CAR", "Dr Hichem Modèle-Bouzid", "lun;mer;ven", "fr;ar"),
    ("DER", "Dr Ines Test-Chaabane", "mar;jeu;sam", "fr;ar;en"),
    ("ORL", "Dr Mehdi Fictif-Sassi", "lun;jeu", "fr;ar"),
    ("OPH", "Dr Nadia Exemple-Karoui", "mar;mer;ven", "fr;ar"),
    ("ORT", "Dr Sami Modèle-Hammami", "lun;mer;jeu", "fr;ar"),
    ("GAS", "Dr Olfa Test-Jemli", "mar;jeu", "fr;ar"),
    ("END", "Dr Youssef Fictif-Mejri", "lun;mer;sam", "fr;ar"),
    ("NEU", "Dr Faten Exemple-Dridi", "mar;ven", "fr;ar"),
    ("PNE", "Dr Anis Modèle-Rekik", "mer;jeu", "fr;ar"),
    ("URO", "Dr Riadh Test-Ayari", "lun;ven", "fr;ar"),
    ("DEN", "Dr Salma Fictif-Kefi", "lun;mar;mer;jeu;ven;sam", "fr;ar;en"),
    ("DEN", "Dr Bilel Exemple-Ouni", "mar;jeu;sam", "fr;ar"),
    ("KIN", "M. Hatem Modèle-Zouari (kinésithérapeute)", "lun;mar;mer;jeu;ven;sam", "fr;ar"),
    ("LAB", "Laboratoire (biologiste de garde)", "lun;mar;mer;jeu;ven;sam", "fr;ar"),
    ("IMG", "Dr Mouna Test-Belhaj", "lun;mar;mer;jeu;ven", "fr;ar"),
    ("PSY", "Dr Ahmed Fictif-Toumi", "mar;jeu", "fr;ar;en"),
    ("PSY", "Mme Emna Exemple-Brahmi (psychologue)", "lun;mer;sam", "fr;ar"),
    ("RHU", "Dr Hela Modèle-Chtioui", "mer;ven", "fr;ar"),
    ("CHI", "Dr Tarek Test-Masmoudi", "lun;jeu", "fr;ar"),
]


def main() -> int:
    """Construit les 4 CSV du catalogue fictif (prestations, spécialités, médecins, paires confondables)."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows, specs = [], []
    name_to_id: dict[str, str] = {}

    for code, nom, kw, (amin, amax, sexe), prestations in SPECIALITES:
        specs.append({"code": code, "specialite": nom, "mots_cles": kw})
        for i, line in enumerate(prestations, 1):
            p_nom, t, duree, flags, p_kw = line.split("|")
            pid = f"{code}-{i:02d}"
            if p_nom in name_to_id:
                raise ValueError(f"prestation en double : {p_nom}")
            name_to_id[p_nom] = pid
            f = set(flags.split(";")) if flags else set()
            rows.append({
                "id": pid,
                "specialite_code": code,
                "specialite": nom,
                "type": TYPES[t],
                "prestation": p_nom,
                "mots_cles": p_kw,
                "duree_min": int(duree),
                "a_jeun": int("J" in f),
                "ordonnance_requise": int("O" in f),
                "questions_securite": int("S" in f),
                "age_min": "" if amin is None else amin,
                "age_max": "" if amax is None else amax,
                "sexe": sexe or "",
            })

    conf_rows = []
    for a, b, raison in CONFUSIONS:
        missing = [n for n in (a, b) if n not in name_to_id]
        if missing:
            raise KeyError(f"confusion inconnue : {missing}")
        conf_rows.append({"id_a": name_to_id[a], "id_b": name_to_id[b],
                          "prestation_a": a, "prestation_b": b, "raison": raison})

    spec_codes = {s["code"] for s in specs}
    med_rows = []
    for i, (code, nom, jours, langues) in enumerate(MEDECINS, 1):
        assert code in spec_codes, code
        med_rows.append({"id": f"M{i:02d}", "specialite_code": code, "nom": nom,
                         "jours": jours, "langues": langues})

    def write(name, data):
        """Écrit la liste de dicts `data` dans data/catalogue/<name> (en-tête = clés du 1er dict)."""
        with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    write("catalogue.csv", rows)
    write("specialites.csv", specs)
    write("medecins.csv", med_rows)
    write("confusions.csv", conf_rows)
    print(f"{len(rows)} prestations · {len(specs)} spécialités · "
          f"{len(med_rows)} médecins · {len(conf_rows)} paires confondables → {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
