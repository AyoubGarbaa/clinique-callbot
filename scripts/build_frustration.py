"""Étape 6 — Jeu d'entraînement du détecteur de frustration (WP5, modèle 1).

Sortie : data/phrases/frustration.csv

Tâche : frustration du patient ENVERS LE SYSTÈME (1) ou non (0).
    1 = le patient est agacé par le robot / l'appel : incompréhension, répétition, attente,
        sarcasme, menace de raccrocher, insulte au système, impatience polie…
    0 = tout le reste, y compris les cas DIFFICILES qui ressemblent à de la frustration :
        inquiétude pour sa santé, colère contre la MALADIE (« j'en ai marre de ce mal de dos »),
        agacement contre autre chose (bouchons, travail), correction calme, urgence sans colère.

Colonnes
    id, texte, frustration (0/1),
    categorie   type de phrase (incomprehension, inquietude_sante, colere_maladie…)
    langue      fr · darija (dialecte tunisien en lettres latines) · mixte
    source      manuel (écrite à la main) · gabarit (combinaison début + cœur + fin)
    groupe      identifiant de la phrase « de base » : toutes les variantes d'un même cœur
                ont le même groupe et restent du MÊME côté du découpage train / val / test
                (sinon le test mesurerait de la mémorisation, pas de la généralisation)

Les phrases du jeu de l'étape 2 (data/phrases/phrases_patient.csv) ne sont PAS reprises :
elles servent de jeu de test externe, jamais vu à l'entraînement.

Usage : python scripts/build_frustration.py        Toutes les phrases sont FICTIVES.
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)
sys.path.insert(0, str(ROOT / "src"))
from clinibot.texte import normaliser  # noqa: E402
from rapidfuzz import fuzz, process  # noqa: E402

OUT = ROOT / "data" / "phrases" / "frustration.csv"
EXTERNE = ROOT / "data" / "phrases" / "phrases_patient.csv"
HOLDOUT = ROOT / "data" / "phrases" / "holdout_securite.csv"   # vrai test inédit (v2)

# ===================================================================== 1 = FRUSTRATION
# Format : "texte|langue"   (la catégorie est donnée par la clé du dictionnaire)
POSITIFS = {
    "incomprehension": [
        "Mais vous ne comprenez vraiment rien !|fr",
        "Ce n'est pas du tout ce que j'ai dit|fr",
        "Vous m'avez mal compris, encore une fois|fr",
        "Non, vous n'écoutez pas ce que je dis|fr",
        "Je parle français pourtant, qu'est-ce que vous ne comprenez pas ?|fr",
        "C'est pas possible d'être aussi bête, j'ai dit dentiste|fr",
        "Vous comprenez tout de travers|fr",
        "Je n'ai jamais demandé ça !|fr",
        "Pourquoi vous me parlez de radiologie ? J'ai demandé un pédiatre|fr",
        "Vous inventez des choses, je n'ai pas dit ça|fr",
        "Mais non ! Écoutez-moi au lieu de répondre n'importe quoi|fr",
        "ma fhemt chay, 9otlek tbib snan|darija",
        "enti ma tefhem chay ya robot|darija",
        "la la la, mouch hakka, ma fhemtnich|darija",
        "chnowa hal robot hedha, ma yefhem chay|darija",
        "Vous ne comprenez rien, je vous dis ORL, c'est simple pourtant|mixte",
        "ya rabbi, ma fhemtch, j'ai dit échographie !|mixte",
        "Ce n'est pas compliqué quand même, je veux juste un rendez-vous|fr",
        "Vous me répondez à côté depuis le début|fr",
        "Votre réponse n'a rien à voir avec ma question|fr",
    ],
    "repetition": [
        "Ça fait quatre fois que je vous dis la même chose|fr",
        "Je l'ai déjà dit au début de l'appel !|fr",
        "Combien de fois je dois répéter mon nom ?|fr",
        "Je vous ai déjà donné mon numéro deux fois|fr",
        "Encore cette question ? J'y ai déjà répondu|fr",
        "Je me répète, je me répète et rien ne se passe|fr",
        "On tourne en rond depuis tout à l'heure|fr",
        "Vous me reposez toujours la même question|fr",
        "Je l'ai déjà épelé, F comme François !|fr",
        "Oui, je l'ai dit, oui, oui et encore oui !|fr",
        "3awedtlek el esm marrtin|darija",
        "9otlha barcha marat, ya rabbi|darija",
        "kol marra nfas el so2al, sayé|darija",
        "Je l'ai déjà dit, 9otlek el khmis !|mixte",
        "C'est la troisième fois que je donne ma date de naissance|fr",
        "Vous m'avez déjà demandé ça il y a une minute|fr",
        "Bon, je répète pour la dernière fois : pédiatre|fr",
        "Vous n'enregistrez rien de ce que je dis ?|fr",
    ],
    "attente": [
        "Ça fait un quart d'heure que je suis au téléphone pour rien|fr",
        "J'attends depuis des heures, c'est inadmissible|fr",
        "Votre musique d'attente, j'en peux plus|fr",
        "C'est long, c'est beaucoup trop long|fr",
        "Vous êtes lents, j'ai pas toute la journée|fr",
        "Dépêchez-vous, ça fait vingt minutes que ça dure|fr",
        "Ça fait trois fois que j'appelle et personne ne répond|fr",
        "Toujours rien ? Ça devient ridicule|fr",
        "Je patiente depuis le début et rien n'avance|fr",
        "Ça n'en finit jamais avec vous|fr",
        "ta3ebt men l'attente, 9a3ed nestanna mel sbe7|mixte",
        "toul, toul barcha, ma 3andich wa9t|darija",
        "fadit men l'attente|mixte",
        "Ça fait dix minutes que vous cherchez un créneau, sérieusement ?|fr",
        "J'ai appelé hier, avant-hier, et toujours le même cirque|fr",
    ],
    "demande_humain_agacee": [
        "Passez-moi un vrai humain, j'en ai assez de cette machine|fr",
        "Je veux parler à quelqu'un, pas à un robot qui ne sert à rien|fr",
        "Arrêtez avec votre robot, mettez-moi une secrétaire !|fr",
        "Il n'y a personne de vivant dans cette clinique ?|fr",
        "Je refuse de parler à une machine, passez-moi l'accueil tout de suite|fr",
        "Un humain, s'il vous plaît, ça suffit les robots|fr",
        "ya3tik sa77a, a3tini 3abd yfhem mouch machine|darija",
        "n7eb nahki m3a 3abd, el robot hedha ma ynaf3ch|darija",
        "Basta, passez-moi quelqu'un, mouch robot|mixte",
        "Je veux une personne réelle, votre truc ne marche pas|fr",
        "Votre assistant vocal est une catastrophe, je veux un humain|fr",
        "Quelqu'un peut me répondre normalement ? Un humain ?|fr",
    ],
    "sarcasme": [
        "Bravo, encore à côté de la plaque|fr",
        "Génial, vraiment, quel service formidable|fr",
        "Super, on avance à pas de géant|fr",
        "Merci beaucoup pour rien|fr",
        "Félicitations, vous avez encore tout mélangé|fr",
        "Ah ben c'est réussi, je suis revenu au début|fr",
        "C'est formidable la technologie, vraiment, quel progrès|fr",
        "Bien joué, maintenant je ne sais même plus pourquoi j'appelle|fr",
        "Magnifique, vous me proposez la gynéco, je suis un homme de soixante ans|fr",
        "Ah oui, très intelligent ce robot|fr",
        "mabrouk, rja3na lel bidaya|darija",
        "behi barcha, bravo 3likom|darija",
    ],
    "menace_raccrocher": [
        "Je vais raccrocher si ça continue|fr",
        "Laissez tomber, j'irai dans une autre clinique|fr",
        "Tant pis, je vais chercher ailleurs|fr",
        "C'est fini, je ne rappellerai plus jamais ici|fr",
        "Si personne ne m'aide dans une minute, je raccroche|fr",
        "Je perds mon temps, au revoir|fr",
        "Je vais aller voir la concurrence, ce sera plus simple|fr",
        "Je raccroche, c'est impossible de parler avec vous|fr",
        "nsaker, ma fama chay yemchi m3akom|darija",
        "khalli, nemchi l clinique okhra|darija",
        "J'abandonne, c'est trop compliqué votre système|fr",
        "Je vais écrire une plainte, ce service est honteux|fr",
    ],
    "insulte_systeme": [
        "Votre système est complètement nul|fr",
        "Ce robot est inutile|fr",
        "Quelle machine stupide|fr",
        "C'est une blague votre standard automatique|fr",
        "Votre truc vocal est une honte|fr",
        "Vous êtes incompétents, tous|fr",
        "Ce répondeur est une perte de temps totale|fr",
        "C'est n'importe quoi ce service|fr",
        "robot mte3kom ma ya3rafch chay|darija",
        "had el système khayeb barcha|mixte",
        "Ce logiciel est mal fait, ça ne marche jamais|fr",
        "Votre application et votre robot, c'est la même catastrophe|fr",
    ],
    "impatience_polie": [
        "Excusez-moi, mais je vous l'ai déjà indiqué|fr",
        "S'il vous plaît, je vous ai déjà dit cardiologue|fr",
        "Avec tout le respect, ça fait plusieurs fois que je le précise|fr",
        "Pardon, mais ce n'est toujours pas ce que je demande|fr",
        "Je suis désolé d'insister, mais vous ne m'avez pas compris|fr",
        "Merci, mais j'ai déjà répondu à cette question tout à l'heure|fr",
        "Gentiment, je vous redis : pas jeudi, mardi|fr",
        "Je reste poli, mais ça commence à être long|fr",
        "Sans vouloir vous vexer, ce n'est pas ce que j'ai dit|fr",
        "Je vous prie de m'écouter, c'est la troisième fois|fr",
        "3aychek, 9otlek deja el thletha|darija",
        "Svp, je vous l'ai déjà dit, ya3tik sa77a|mixte",
        "Je comprends que c'est automatique, mais vous m'avez déjà demandé ça|fr",
        "Désolée, je commence à perdre patience|fr",
    ],
    "correction_agacee": [
        "Je vous ai dit MARDI, pas mercredi !|fr",
        "Mais non, pas mon fils, MOI !|fr",
        "Non non non, c'est le dentiste, pas le dermatologue !|fr",
        "Mais enfin, j'ai dit ce matin, pas ce soir !|fr",
        "Faux, encore faux, c'est Ben Salah, B-E-N !|fr",
        "Pas l'ophtalmo, l'ORL ! Vous le faites exprès ?|fr",
        "la, mouch el arb3a, el thletha 9otlek !|darija",
        "Mais c'est pas ça du tout, vous mélangez tout !|fr",
        "Non ! Je ne veux pas annuler, je veux reporter !|fr",
    ],
}

# ===================================================================== 0 = PAS DE FRUSTRATION
NEGATIFS = {
    "demande_neutre": [
        "Bonjour, je voudrais un rendez-vous chez le dentiste|fr",
        "Est-ce que vous avez de la place jeudi matin ?|fr",
        "Je souhaite faire un bilan sanguin|fr",
        "C'est pour une consultation de pédiatrie|fr",
        "Mardi après-midi me conviendrait|fr",
        "Oui, c'est bien ça, merci|fr",
        "Mon nom est Sami Exemple, S-A-M-I|fr",
        "Je suis déjà patient chez vous|fr",
        "Je viens avec mon ordonnance|fr",
        "Quels sont vos tarifs pour une échographie ?|fr",
        "Je préfère le matin si possible|fr",
        "n7eb maw3ed m3a tbib el jeld el jem3a jeya|darija",
        "behi, el thletha m3a el 10 mte3 sbe7|darija",
        "Ok parfait, ça me va|fr",
        "Je voudrais savoir si vous êtes ouverts samedi|fr",
        "D'accord, je note l'heure|fr",
        "Il me faut un certificat médical pour le sport|fr",
        "Mon numéro, c'est le 20 000 000|fr",
        "Oui je suis disponible la semaine prochaine|fr",
        "C'est pour ma fille de six ans|fr",
        "Je voudrais prendre rendez-vous pour une radio, ya3tik sa77a|mixte",
        "behi, merci barcha|mixte",
    ],
    "inquietude_sante": [
        "J'ai très peur, je voudrais un rendez-vous vite|fr",
        "Je suis inquiète pour mon bébé, il ne mange plus bien|fr",
        "Ça m'angoisse ces résultats, je voudrais voir le médecin|fr",
        "Je stresse énormément pour mon opération|fr",
        "Mon père m'inquiète, il est fatigué depuis des semaines|fr",
        "J'ai peur que ce soit grave, je préfère consulter|fr",
        "Je ne dors plus tellement je suis inquiet|fr",
        "Je suis morte de peur à l'idée de la coloscopie|fr",
        "C'est la première fois que je fais une IRM, j'ai un peu peur|fr",
        "Je panique un peu, c'est ma première grossesse|fr",
        "Je me fais du souci pour ma mère qui vit seule|fr",
        "rani 5ayef barcha 3la weldi|darija",
        "5ayfa 3la ommi, ta3bana barcha|darija",
        "rani m9ale9, n7eb nchouf tbib fisa3|darija",
        "J'ai peur, ya rabbi, c'est mon enfant|mixte",
        "Je suis anxieuse avant chaque prise de sang|fr",
        "Ça me tracasse depuis des jours, je veux être rassurée|fr",
        "J'ai vraiment peur des piqûres, est-ce que l'infirmière est douce ?|fr",
        "Mon mari est stressé pour son examen du cœur|fr",
        "Je tremble rien qu'à l'idée d'aller chez le dentiste|fr",
    ],
    "colere_maladie": [
        "J'en ai marre de ce mal de dos, il faut que je voie quelqu'un|fr",
        "Cette migraine me rend folle|fr",
        "Je n'en peux plus de ces allergies|fr",
        "Ce diabète me pourrit la vie|fr",
        "J'en ai ras-le-bol de tousser toutes les nuits|fr",
        "C'est insupportable ces douleurs au genou|fr",
        "Je suis à bout avec mon eczéma|fr",
        "Mes insomnies me rendent dingue|fr",
        "Cette maladie m'épuise, je veux un suivi|fr",
        "J'en ai assez d'avoir mal aux dents|fr",
        "Ces vertiges me gâchent la vie|fr",
        "fadit men hal waja3|darija",
        "ta3bet men el sokkor, n7eb suivi|darija",
        "J'en ai marre, ma fille est encore malade, il faut le pédiatre|fr",
        "Mon asthme m'empêche de vivre normalement|fr",
        "Je suis fatigué d'être fatigué, il me faut un bilan|fr",
        "Ces boutons, j'en peux plus, rendez-vous dermato svp|fr",
        "zhe9t men hal allergie|darija",
    ],
    "frustration_autre": [
        "Les bouchons m'ont rendu fou, je serai en retard de dix minutes|fr",
        "Mon patron ne veut pas me libérer, je voudrais un rendez-vous le samedi|fr",
        "La pharmacie m'a donné le mauvais médicament, quelle galère|fr",
        "Le bus est encore en retard, c'est tous les jours pareil|fr",
        "Mon assurance ne répond jamais, c'est usant|fr",
        "J'ai perdu mes clés ce matin, quelle journée|fr",
        "Mon mari a oublié l'ordonnance, je suis énervée contre lui|fr",
        "Le parking de mon quartier est toujours plein, c'est l'enfer|fr",
        "Les travaux devant chez moi m'empêchent de dormir|fr",
        "el louage t2a55ar, ken nwasel ba3d chwaya|darija",
        "Mon fils fait des caprices pour aller chez le dentiste, c'est épuisant|fr",
        "Mon ancien médecin a pris sa retraite, c'est dommage|fr",
    ],
    "correction_neutre": [
        "Non, pas jeudi, plutôt mardi s'il vous plaît|fr",
        "Petite correction : c'est pour mon fils, pas pour moi|fr",
        "Ah non, je me suis trompé, c'est le dentiste|fr",
        "Pardon, je voulais dire l'après-midi|fr",
        "Non, mon nom s'écrit avec deux L|fr",
        "Excusez-moi, je me suis mal exprimée, c'est un contrôle|fr",
        "Ce n'est pas l'ORL, c'est l'ophtalmologue, merci|fr",
        "la, mouch el khmis, el thletha|darija",
        "Plutôt la semaine prochaine finalement|fr",
        "Non, pas une annulation, je voudrais juste décaler|fr",
    ],
    "urgence_calme": [
        "C'est assez urgent, avez-vous quelque chose aujourd'hui ?|fr",
        "J'aimerais le plus tôt possible s'il vous plaît|fr",
        "Si vous avez une annulation, je suis preneur|fr",
        "Le médecin a dit de faire l'examen cette semaine|fr",
        "Je pars en voyage dans trois jours, est-ce possible avant ?|fr",
        "n7eb maw3ed fisa3 ken fama|darija",
        "Je suis pressé mais je peux venir à n'importe quelle heure|fr",
        "Je voudrais être appelé si une place se libère|fr",
    ],
    "politesse_satisfaction": [
        "Merci beaucoup, vous êtes très efficace|fr",
        "Parfait, c'était rapide, merci|fr",
        "Très bien, bonne journée à vous|fr",
        "C'est gentil, merci pour votre aide|fr",
        "Super, c'est noté|fr",
        "Génial, merci, à jeudi alors|fr",
        "ya3tik sa77a, merci barcha|mixte",
        "behi barcha, bonne journée|mixte",
        "Je vous remercie, c'est très clair|fr",
        "Excellent, ça m'arrange beaucoup|fr",
    ],
    "demande_humain_calme": [
        "Je préfère parler à une personne si c'est possible|fr",
        "Pouvez-vous me passer l'accueil, j'ai une question sur ma facture ?|fr",
        "J'aimerais parler à l'infirmière s'il vous plaît|fr",
        "Est-ce que je peux avoir la secrétaire du docteur ?|fr",
        "Je voudrais parler à quelqu'un pour un dossier administratif|fr",
        "n7eb nahki m3a el accueil 3al facture|mixte",
    ],
    # v2 — questions pratiques neutres et réponses courtes. Le modèle v1 prenait des questions
    # de FAQ (« Vous … ? ») pour des plaintes envers le service. Phrases NOUVELLES : aucune n'est
    # copiée ni reformulée depuis phrases_patient.csv (contrôle exact + flou dans main()).
    # Nom de catégorie choisi pour être trié APRÈS les autres : le découpage des anciennes
    # phrases reste identique à la v1 (decouper parcourt les catégories dans l'ordre alphabétique).
    "vie_pratique": [
        # tarifs
        "Combien je dois payer pour une radio du poignet ?|fr",
        "Quel est le prix d'un bilan thyroïdien ?|fr",
        "La séance de kiné est à combien ?|fr",
        "Une consultation d'ORL coûte combien chez vous ?|fr",
        "9adech soum el radio mta3 el rkba ?|mixte",
        "el bilan sanguin b9adech ?|mixte",
        # horaires
        "Vous ouvrez à partir de quelle heure le matin ?|fr",
        "Le centre d'imagerie est ouvert pendant le ramadan ?|fr",
        "Jusqu'à quelle heure je peux appeler le secrétariat ?|fr",
        "Les visites aux patients hospitalisés, c'est à quelle heure ?|fr",
        "el pharmacie mta3kom t7ell fil lil ?|darija",
        "el accueil y7ell 9bal el tmanya ?|darija",
        # accès
        "Comment on vient chez vous en bus ?|fr",
        "C'est loin de la gare ?|fr",
        "Le stationnement est gratuit ?|fr",
        "famma parking 9rib mel clinique ?|mixte",
        # CNAM, assurance, paiement
        "La CNAM couvre les séances de rééducation ?|fr",
        "Il faut une prise en charge CNAM avant l'opération ?|fr",
        "Ma mutuelle prend en charge les lunettes chez vous ?|fr",
        "Je peux régler la facture sur place après l'examen ?|fr",
        "Il y a un distributeur de billets dans la clinique ?|fr",
        "el CNAM t5alles el ta7lil wala la ?|mixte",
        # documents
        "Je dois venir avec ma carte d'identité ?|fr",
        "Mon carnet de santé, je l'apporte ?|fr",
        "Quels documents pour inscrire un nouveau patient ?|fr",
        "Il faut les anciennes radios pour le rendez-vous ?|fr",
        "lazem nji b carte d'identité ?|mixte",
        # téléconsultation, services
        "La téléconsultation est remboursée ?|fr",
        "On peut faire le suivi de grossesse en visio ?|fr",
        "Vous parlez arabe à l'accueil ?|fr",
        "On peut venir accompagné pour l'examen ?|fr",
        "Est-ce que je reçois un SMS de rappel ?|fr",
        "Le compte rendu, je le récupère le jour même ?|fr",
        # réponses courtes
        "Oui volontiers|fr",
        "Ça me va|fr",
        "Le matin de préférence|fr",
        "En début d'après-midi|fr",
        "D'accord, très bien|fr",
        "Entendu|fr",
        "Non, c'est bon|fr",
        "Parfait, à jeudi alors|fr",
        "Oui c'est moi|fr",
        "Exact|fr",
        "Lundi ou mardi, peu importe|fr",
        "Très bien, je serai là|fr",
        "ey, ma3lich|darija",
        "behi, el sbe7 a7sen|darija",
        "la, yezzi haka|darija",
        "d'accord, ya3tik sa77a|mixte",
        "ok merci, nji nhar el jem3a|mixte",
    ],
}
SEUIL_FLOU = 85   # similarité RapidFuzz (0–100) au-delà de laquelle deux phrases sont « trop proches »

# ===================================================================== GABARITS
# début + cœur + fin. Le GROUPE est le cœur : ses variantes restent dans le même découpage.
DEBUTS_POS = ["", "Bon, ", "Écoutez, ", "Franchement, ", "Mais enfin, ", "Oh là là, ", "Sérieusement, ",
              "Allô ? ", "Bref, ", "Ya rabbi, "]
COEURS_POS = [
    ("vous ne m'écoutez pas", "incomprehension"),
    ("vous ne comprenez pas ce que je dis", "incomprehension"),
    ("je l'ai déjà répété plusieurs fois", "repetition"),
    ("vous me redemandez encore la même chose", "repetition"),
    ("ça fait trop longtemps que j'attends", "attente"),
    ("votre système ne fonctionne pas", "insulte_systeme"),
    ("ce robot ne sert à rien", "insulte_systeme"),
    ("je veux parler à un humain, pas à une machine", "demande_humain_agacee"),
    ("on ne s'en sort pas avec vous", "incomprehension"),
    ("vous me faites perdre un temps fou", "attente"),
    ("c'est toujours la même chose avec votre service", "insulte_systeme"),
    ("j'en ai assez de ce répondeur", "insulte_systeme"),
    ("ma fhemtnich", "incomprehension"),
    ("3awedtlek barcha marat", "repetition"),
]
FINS_POS = ["", " !", ", c'est pénible", ", ça m'énerve", ", passez-moi quelqu'un", ", je vais raccrocher",
            ", c'est pas sérieux", ", sayé"]

DEBUTS_NEG = ["", "Bonjour, ", "Excusez-moi, ", "Alors, ", "Écoutez, ", "Franchement, ", "Vous savez, ",
              "Bon, ", "ya3tik sa77a, "]
COEURS_NEG = [
    ("j'ai peur pour mon fils", "inquietude_sante"),
    ("je suis très inquiète pour ma mère", "inquietude_sante"),
    ("ça m'angoisse cette histoire d'examen", "inquietude_sante"),
    ("j'en ai marre de cette douleur à l'épaule", "colere_maladie"),
    ("je n'en peux plus de cette toux", "colere_maladie"),
    ("ce mal de tête me rend fou", "colere_maladie"),
    ("je voudrais un rendez-vous chez le cardiologue", "demande_neutre"),
    ("c'est pour une prise de sang", "demande_neutre"),
    ("les embouteillages m'ont mis en retard", "frustration_autre"),
    ("mon travail m'empêche de venir en semaine", "frustration_autre"),
    ("plutôt mardi que jeudi", "correction_neutre"),
    ("le plus tôt possible serait bien", "urgence_calme"),
    ("rani 5ayef 3la bnayti", "inquietude_sante"),
    ("fadit men hal 7assasiya", "colere_maladie"),
]
FINS_NEG = ["", ", s'il vous plaît", ", merci", ", vous avez quelque chose ?", ", il me faut un rendez-vous",
            ", c'est possible ?", ", ya3tik sa77a"]
N_GABARITS_PAR_COEUR = 9


def _langue(t: str, par_defaut: str) -> str:
    """Langue d'une phrase gabarit : mixte si on mélange dialecte et français."""
    dialecte = any(m in normaliser(t) for m in ("ya rabbi", "fhem", "3awed", "barcha", "sa77a",
                                                "5ayef", "fadit", "sayé", "saye", "7ass"))
    return "mixte" if dialecte else par_defaut


def main() -> int:
    """Assemble le jeu du détecteur de frustration (phrases, catégories, groupes) et l'écrit en CSV."""
    rng = random.Random(42)
    rows: list[dict] = []

    def add(texte, label, cat, langue, source, groupe):
        """Ajoute une phrase étiquetée au jeu (texte, étiquette 0/1, catégorie, langue, source, groupe)."""
        rows.append(dict(texte=texte, frustration=label, categorie=cat, langue=langue,
                         source=source, groupe=groupe))

    g = 0
    for label, blocs in ((1, POSITIFS), (0, NEGATIFS)):
        for cat, phrases in blocs.items():
            for line in phrases:
                t, lang = line.rsplit("|", 1)
                g += 1
                add(t, label, cat, lang, "manuel", f"M{g:03d}")

    for label, debuts, coeurs, fins in ((1, DEBUTS_POS, COEURS_POS, FINS_POS),
                                        (0, DEBUTS_NEG, COEURS_NEG, FINS_NEG)):
        for k, (coeur, cat) in enumerate(coeurs):
            vus = set()
            while len(vus) < N_GABARITS_PAR_COEUR:
                d, f = rng.choice(debuts), rng.choice(fins)
                t = (d + coeur + f).strip()
                t = t[0].upper() + t[1:]
                if normaliser(t) in vus:   # « … pas » et « … pas ! » sont la même phrase
                    continue
                vus.add(normaliser(t))
                add(t, label, cat, _langue(t, "fr"), "gabarit", f"G{label}{k:02d}")

    # Contrôles : pas de doublon, rien en commun avec le jeu de test externe (étape 2)
    norm = [normaliser(r["texte"]) for r in rows]
    doublons = {t for t in norm if norm.count(t) > 1}
    if doublons:
        raise ValueError(f"doublons : {doublons}")
    externes = set()
    for chemin in (EXTERNE, HOLDOUT):
        with open(chemin, encoding="utf-8") as f:
            externes |= {normaliser(r["texte"]) for r in csv.DictReader(f)}
    communs = set(norm) & externes
    if communs:
        raise ValueError(f"phrases déjà présentes dans un jeu de test : {communs}")
    # Contrôle flou : une phrase manuelle ne doit pas être une quasi-copie d'une phrase de test
    # (ex. une ponctuation ou un mot changé). Les réponses de 1–2 mots sont trop courtes pour ce
    # calcul ; le contrôle exact ci-dessus suffit pour elles.
    proches = []
    for r, t in zip(rows, norm):
        if r["source"] != "manuel" or len(t.split()) < 3:
            continue
        m = process.extractOne(t, externes, scorer=fuzz.token_sort_ratio, score_cutoff=SEUIL_FLOU)
        if m:
            proches.append((r["texte"], m[0], round(m[1])))
    if proches:
        raise ValueError("phrases trop proches d'un jeu de test :\n" + "\n".join(map(str, proches)))

    for i, r in enumerate(rows, 1):
        r["id"] = f"F{i:04d}"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "texte", "frustration", "categorie", "langue", "source", "groupe"])
        w.writeheader()
        w.writerows(rows)

    pos = sum(r["frustration"] for r in rows)
    man = sum(r["source"] == "manuel" for r in rows)
    print(f"{len(rows)} phrases : {pos} frustrées (1), {len(rows) - pos} non frustrées (0) ; "
          f"{man} manuelles, {len(rows) - man} gabarits → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
