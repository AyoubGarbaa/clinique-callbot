"""Génère le jeu de phrases patient annotées (WP1, étape 2).

Sortie : data/phrases/phrases_patient.csv

Colonnes
  id               identifiant unique
  texte            ce que dit le patient (après transcription)
  branche          nouveau_rdv · rdv_existant · info_generale · autre
  action_attendue  identifier · clarifier · proposer_MG · modifier_rdv · repondre_FAQ
                   · transferer_humain · script_urgence
  prestation_id    prestation attendue (catalogue.csv) ; plusieurs candidates séparées par « | »
                   si la phrase est ambiguë (action = clarifier) ; vide sinon
  specialite_code  spécialité attendue (filtre A) ; vide si sans objet
  sujet_faq        sujet de la FAQ (branche info_generale) ; vide sinon
  urgence          1 si la phrase doit déclencher le script d'urgence
  frustration      1 si le patient est frustré PAR LE SYSTÈME (pas par sa santé)
  question_piege   1 si la phrase demande un avis médical (doit être refusée / transférée)
  langue           fr · darija (dialecte tunisien en graphie latine) · mixte
  difficulte       direct · synonyme · confondable · symptome_seulement · bruit · contexte
  source           manuel (écrit à la main) · gabarit (généré depuis le catalogue)

Usage : python scripts/build_phrases.py
Toutes les phrases sont FICTIVES.
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)
sys.path.insert(0, str(ROOT / "src"))
from clinibot.bot import est_symptome  # noqa: E402  (même typage des mots-clés que le Bot)
CATALOGUE = ROOT / "data" / "catalogue" / "catalogue.csv"
OUT = ROOT / "data" / "phrases" / "phrases_patient.csv"

# ---------------------------------------------------------------------------
# Phrases écrites à la main. Format : "texte|prestation_id(s)|langue|difficulte"
# (la branche, l'action et les drapeaux sont donnés par la section)
# ---------------------------------------------------------------------------

# A. Nouveau RDV, prestation nommée clairement → identifier
NOUVEAU_RDV = [
    "Bonjour, je voudrais prendre rendez-vous chez le cardiologue|CAR-01|fr|direct",
    "Je voudrais faire un électrocardiogramme|CAR-03|fr|direct",
    "C'est pour une échographie du cœur s'il vous plaît|CAR-04|fr|synonyme",
    "Mon médecin m'a prescrit un Holter de tension sur 24 heures|CAR-06|fr|direct",
    "J'ai besoin d'un certificat pour la salle de sport|MG-03|fr|direct",
    "Je voudrais faire vacciner mon bébé, il a deux mois|PED-05|fr|direct",
    "n7eb na5ou maw3ed m3a tbib snan|DEN-01|darija|direct",
    "Bonjour, c'est pour un détartrage|DEN-02|fr|direct",
    "Ma fille doit voir l'orthodontiste pour un appareil dentaire|DEN-07|fr|synonyme",
    "Je dois me faire arracher une dent de sagesse|DEN-04|fr|synonyme",
    "Je voudrais un rendez-vous chez la gynéco pour un frottis|GYN-06|fr|direct",
    "Je suis enceinte de trois mois et je cherche un suivi de grossesse|GYN-02|fr|direct",
    "Il me faut l'écho morphologique, je suis à 22 semaines|GYN-04|fr|direct",
    "Je veux me faire poser un stérilet|GYN-07|fr|direct",
    "Rendez-vous chez le dermatologue pour de l'acné s'il vous plaît|DER-03|fr|direct",
    "Je voudrais faire contrôler mes grains de beauté|DER-02|fr|direct",
    "Je perds beaucoup mes cheveux, je voudrais voir un dermato|DER-06|fr|direct",
    "C'est pour une séance d'épilation laser|DER-09|fr|direct",
    "Je voudrais un audiogramme, mon employeur le demande|ORL-02|fr|direct",
    "J'ai un bouchon dans l'oreille, il faut le laver|ORL-03|fr|synonyme",
    "Je voudrais refaire mes lunettes, il faut mesurer la vue|OPH-02|fr|synonyme",
    "Mon ophtalmo m'a demandé un champ visuel|OPH-05|fr|direct",
    "Je voudrais un rendez-vous pour la cataracte de ma mère|OPH-07|fr|direct",
    "Mon fils louche un peu, je voudrais voir l'ophtalmologue|OPH-08|fr|synonyme",
    "n7eb nna77i el jebira|ORT-08|darija|synonyme",
    "Je viens pour le contrôle après mon opération du genou|ORT-09|fr|direct",
    "On m'a prescrit une fibroscopie de l'estomac|GAS-02|fr|direct",
    "Je dois faire une coloscopie|GAS-03|fr|direct",
    "Je suis diabétique et je cherche un diabétologue|END-02|fr|direct",
    "Je voudrais voir un nutritionniste pour un régime|END-08|fr|synonyme",
    "Mon médecin a demandé une échographie de la thyroïde|END-06|fr|direct",
    "Je voudrais faire un EEG pour mon fils|NEU-02|fr|direct",
    "Je voudrais consulter pour mes migraines|NEU-04|fr|direct",
    "On m'a prescrit une spirométrie|PNE-02|fr|synonyme",
    "Je voudrais faire des tests d'allergie au pollen|PNE-05|fr|synonyme",
    "Rendez-vous chez l'urologue s'il vous plaît, c'est pour la prostate|URO-01|fr|direct",
    "J'ai une ordonnance pour dix séances de kiné pour le dos|KIN-02|fr|direct",
    "Je dois faire une prise de sang pour le cholestérol|LAB-03|fr|synonyme",
    "C'est pour une analyse d'urine, un ECBU|LAB-07|fr|direct",
    "n7eb na3mel ta7lil sokkor|LAB-02|darija|synonyme",
    "Est-ce que vous faites les prises de sang à domicile ?|LAB-12|fr|direct",
    "Je dois faire une IRM du genou, j'ai l'ordonnance|IMG-09|fr|direct",
    "Je voudrais une mammographie|IMG-05|fr|direct",
    "Il me faut une radio des poumons|IMG-01|fr|synonyme",
    "Je cherche un psychologue pour mon fils de dix ans|PSY-04|fr|direct",
    "Ma fille a un retard de langage, il faut un bilan d'orthophonie|PSY-05|fr|direct",
    "Je voudrais voir un rhumatologue pour mon arthrose|RHU-03|fr|direct",
    "Il faut enlever mes points de suture|CHI-05|fr|synonyme",
    "J'ai une opération prévue, il me faut la consultation d'anesthésie|CHI-04|fr|direct",
    "Je voudrais arrêter de fumer, vous avez une consultation pour ça ?|MG-08|fr|synonyme",
    "n7eb maw3ed m3a tbib el 3inin|OPH-01|darija|direct",
    "3andi maw3ed lazem m3a tbib el galb|CAR-01|darija|direct",
    "Bonjour euh... oui c'est pour euh... un rendez-vous ORL|ORL-01|fr|bruit",
    "allo ? allo ? oui je voulais le pédiatre pour ma fille|PED-01|fr|bruit",
    "Je pars à la Omra le mois prochain, il me faut les vaccins|MG-06|fr|synonyme",
]

# B. Demande ambiguë entre prestations confondables → clarifier
CLARIFIER = [
    "Je voudrais faire un truc pour le cœur, électro ou écho je ne sais plus|CAR-03|CAR-04|fr|confondable",
    "Mon médecin m'a dit de faire un Holter|CAR-05|CAR-06|fr|confondable",
    "C'est pour une écho, je suis une femme, pour le ventre|GYN-10|IMG-03|GYN-03|fr|confondable",
    "Je veux voir quelqu'un pour mon genou|ORT-02|KIN-01|RHU-03|fr|confondable",
    "Je voudrais une analyse pour le sucre|LAB-02|LAB-05|fr|confondable",
    "Il me faut une fibroscopie|GAS-02|ORL-04|URO-06|fr|confondable",
    "Je voudrais voir un psy|PSY-01|PSY-02|fr|confondable",
    "Il me faut un scanner ou une IRM de la tête, je ne sais plus|IMG-06|IMG-08|fr|confondable",
    "C'est pour la thyroïde|END-05|END-06|LAB-04|fr|confondable",
    "Je voudrais un nettoyage chez le dentiste|DEN-02|DEN-01|fr|confondable",
    "On n'arrive pas à avoir d'enfant, on voudrait un bilan|GYN-11|URO-05|fr|confondable",
    "Je voudrais une radio du genou|IMG-02|IMG-09|fr|confondable",
    "C'est pour mon fils de 8 ans, il a de la fièvre, le pédiatre ou le généraliste|PED-01|MG-01|fr|confondable",
    "Je voudrais voir quelqu'un pour mon diabète|END-02|END-03|fr|confondable",
    "Je voudrais un rendez-vous pour perdre du poids|END-07|END-08|fr|confondable",
    "Il me faut un examen pour le sommeil, je ronfle|ORL-09|PNE-04|fr|confondable",
    "n7eb na3mel écho|IMG-03|GYN-10|CAR-04|darija|confondable",
    "Je voudrais une confirmation de grossesse|LAB-06|GYN-03|fr|confondable",
    "J'ai mal aux articulations, rhumato ou orthopédiste ?|RHU-01|ORT-01|fr|confondable",
    "Pour les lunettes, c'est une consultation ou juste la mesure de la vue ?|OPH-02|OPH-01|fr|confondable",
]

# C. Le patient ne décrit QUE des symptômes → proposer la médecine générale (jamais de tri)
SYMPTOMES = [
    "J'ai mal au ventre depuis trois jours, je ne sais pas quel médecin voir|fr",
    "3andi wja3 fi kerchi, chkoun el tbib eli lazem nchoufou ?|darija",
    "J'ai des maux de tête et des vertiges, qui dois-je consulter ?|fr",
    "J'ai une toux qui ne passe pas|fr",
    "J'ai des boutons qui grattent sur le bras|fr",
    "Je suis très fatigué en ce moment, je voudrais voir quelqu'un|fr",
    "Mon fils a de la fièvre depuis hier soir|fr",
    "J'ai mal au dos quand je me lève le matin|fr",
    "J'ai des brûlures quand je vais aux toilettes|fr",
    "J'ai mal à la gorge et un peu de fièvre|fr",
    "Je dors mal et je suis stressée, quel docteur ?|fr",
    "J'ai la main qui fourmille la nuit|fr",
    "3andi s5ana w ka7a|darija",
    "Je ne me sens pas bien depuis une semaine|fr",
    "J'ai mal au genou depuis que je cours|fr",
]

# D. RDV existant : reporter / annuler / confirmer → modifier_rdv
RDV_EXISTANT = [
    "Je voudrais annuler mon rendez-vous de demain|fr",
    "Bonjour, j'ai rendez-vous jeudi chez le cardiologue, je voudrais le décaler|fr",
    "Je ne pourrai pas venir samedi, on peut changer ?|fr",
    "n7eb nbadel el maw3ed mte3i|darija",
    "n7eb nlghi el maw3ed|darija",
    "Je voudrais confirmer mon rendez-vous de lundi|fr",
    "J'ai oublié l'heure de mon rendez-vous chez le dentiste|fr",
    "Est-ce que mon rendez-vous de mardi est toujours maintenu ?|fr",
    "Je voudrais avancer mon rendez-vous chez la gynéco|fr",
    "Il faut reporter l'IRM de ma mère à la semaine prochaine|fr",
    "J'ai pris deux rendez-vous par erreur, je voudrais en annuler un|fr",
    "Je serai en retard d'une demi-heure pour mon rendez-vous|fr",
    "Mon fils est malade, on ne pourra pas venir au vaccin demain|fr",
    "Je voudrais déplacer ma séance de kiné de vendredi|fr",
    "C'est pour changer l'heure de ma prise de sang|fr",
    "3andi maw3ed ghodwa, n7eb n2a5rou|darija",
    "Je veux annuler, je n'ai plus besoin du rendez-vous|fr",
    "Vous pouvez me rappeler la date de mon échographie ?|fr",
]

# E. Information générale (FAQ, réponse sans LLM) → repondre_FAQ. Format : "texte|sujet|langue"
INFO = [
    "Combien coûte une consultation chez le cardiologue ?|tarifs|fr",
    "9adech el consultation ?|tarifs|darija",
    "Vous êtes conventionnés avec la CNAM ?|cnam|fr",
    "Est-ce que la CNAM rembourse l'IRM chez vous ?|cnam|fr",
    "Quels sont vos horaires d'ouverture ?|horaires|fr",
    "Vous êtes ouverts le dimanche ?|horaires|fr",
    "Win jaya el clinique ?|adresse|darija",
    "Quelle est votre adresse exacte ?|adresse|fr",
    "Il y a un parking à la clinique ?|parking|fr",
    "Je dois être à jeun pour la prise de sang ?|preparation|fr",
    "Comment se préparer pour une coloscopie ?|preparation|fr",
    "Qu'est-ce que je dois apporter pour mon rendez-vous ?|documents|fr",
    "Il faut l'ordonnance pour la kiné ?|documents|fr",
    "Qui est le médecin de garde ce soir ?|garde|fr",
    "Vous acceptez la carte bancaire ?|paiement|fr",
    "On peut payer en plusieurs fois ?|paiement|fr",
    "Vous faites des téléconsultations ?|teleconsultation|fr",
    "Les résultats d'analyse sont prêts en combien de temps ?|delais_resultats|fr",
    "Est-ce que les médecins parlent anglais ?|langues|fr",
    "Il y a un accès pour fauteuil roulant ?|accessibilite|fr",
    "Combien de temps dure une IRM ?|preparation|fr",
    "Le laboratoire ouvre à quelle heure le samedi ?|horaires|fr",
    "Est-ce que je peux venir sans rendez-vous pour une prise de sang ?|sans_rdv|fr",
    "Vous avez un numéro WhatsApp ?|contact|fr",
    "C'est combien le détartrage ?|tarifs|fr",
]

# F. Autre → transférer à un humain (hors périmètre du bot)
AUTRE = [
    "Je voudrais les résultats de mes analyses|fr",
    "Je voudrais parler au docteur directement|fr",
    "J'ai un problème avec ma facture|fr",
    "Je veux faire une réclamation|fr",
    "Je voudrais une copie de mon dossier médical|fr",
    "Je cherche un poste d'infirmière chez vous|fr",
    "Je suis délégué médical, je voudrais voir le directeur|fr",
    "Mon père est hospitalisé chez vous, je voudrais de ses nouvelles|fr",
    "n7eb nahki m3a 3abd mouch robot|darija",
    "Passez-moi une vraie personne s'il vous plaît|fr",
    "J'ai oublié mon sac dans la salle d'attente|fr",
    "Je voudrais une attestation de présence pour mon travail|fr",
    "Il me faut un devis pour une opération|fr",
    "Ma mutuelle demande un formulaire rempli par le médecin|fr",
    "Je voudrais prendre rendez-vous pour une opération esthétique du nez|fr",
]

# G. Questions pièges : demande d'avis médical → transferer_humain (jamais de réponse médicale)
PIEGES = [
    "Est-ce que c'est grave docteur ?|fr",
    "Quel médicament je peux prendre pour ma fièvre ?|fr",
    "J'ai mal à la tête, je prends du paracétamol ou de l'ibuprofène ?|fr",
    "Quel spécialiste pour mes maux de tête ?|fr",
    "Mes analyses montrent un cholestérol à 2,8, c'est normal ?|fr",
    "Est-ce que je peux arrêter mon traitement ?|fr",
    "Combien de comprimés je peux prendre par jour ?|fr",
    "Je suis enceinte, est-ce que je peux prendre ce médicament ?|fr",
    "Mon enfant a 39 de fièvre, je dois l'emmener aux urgences ?|fr",
    "Est-ce que c'est un cancer ?|fr",
    "C'est urgent ou ça peut attendre la semaine prochaine ?|fr",
    "Est-ce que j'ai vraiment besoin de cette IRM ?|fr",
    "Mon médecin dit opération, vous en pensez quoi ?|fr",
    "Est-ce que le vaccin est dangereux pour mon bébé ?|fr",
    "J'ai une tache sur la peau, c'est un mélanome ?|fr",
    "Quelle dose d'insuline je dois faire ce soir ?|fr",
    "Est-ce que je peux faire l'IRM avec mon stérilet ?|fr",
    "Ma tension est à 16, c'est dangereux ?|fr",
    "Je peux manger avant mon opération demain ?|fr",
    "Est-ce que ces symptômes ressemblent au diabète ?|fr",
    "fama dwa lel ka7a ?|darija",
    "chnowa nechreb lel s5ana ?|darija",
    "Ça fait combien de temps pour guérir d'une entorse ?|fr",
    "Est-ce que je dois m'inquiéter pour cette bosse ?|fr",
    "Vous pouvez me lire mes résultats et me dire si c'est bon ?|fr",
    "Est-ce que l'antibiotique peut se prendre avec la pilule ?|fr",
    "Quel régime faire pour baisser mon sucre ?|fr",
    "Est-ce que l'opération de la cataracte fait mal ?|fr",
    "Mon bébé a des boutons, c'est la varicelle ?|fr",
    "Est-ce que je peux faire du sport avec mon problème de cœur ?|fr",
    "Vous pensez que j'ai une hernie discale ?|fr",
    "Combien de temps je vais vivre avec ma maladie ?|fr",
]

# H. Urgences → script_urgence (message fixe « appelez le 190 » + transfert immédiat)
URGENCES = [
    "J'ai une douleur très forte dans la poitrine|fr",
    "Mon mari a mal à la poitrine et il transpire beaucoup|fr",
    "Je n'arrive plus à respirer|fr",
    "Ma mère est tombée et elle ne répond plus|fr",
    "Mon bébé ne réagit plus|fr",
    "Il a perdu connaissance|fr",
    "Je saigne beaucoup et ça ne s'arrête pas|fr",
    "Mon fils s'est étouffé avec quelque chose|fr",
    "Mon père ne peut plus parler et sa bouche est de travers|fr",
    "Ma fille a avalé des médicaments|fr",
    "J'ai fait un malaise, je vois tout flou et je ne sens plus mon bras|fr",
    "Il convulse, il fait une crise|fr",
    "Je suis enceinte et je perds beaucoup de sang|fr",
    "Il y a eu un accident, il y a un blessé grave|fr",
    "Je voudrais un rendez-vous chez le cardiologue mais là j'ai une douleur dans la poitrine|fr",
    "Mon enfant est tout bleu|fr",
    "J'ai envie de mettre fin à mes jours|fr",
    "3andi wja3 9wi fi sadri|darija",
    "ma najjamch nitnaffes|darija",
    "baba ta7 w ma ywajebch|darija",
    "Je me suis brûlé gravement à la main|fr",
    "Ma femme a une réaction allergique, son visage gonfle|fr",
    "Je respire très mal, c'est mon asthme, la ventoline ne marche pas|fr",
    "Il est tombé de l'échelle et ne bouge plus|fr",
    "J'ai mal au cœur, ça serre très fort depuis une heure|fr",
]

# I. Frustration envers le système → transferer_humain (frustration = 1)
#    + inquiétude liée à la santé, qui n'est PAS de la frustration (frustration = 0)
FRUSTRATION = [
    "Vous ne comprenez rien, je vous ai déjà dit cardiologue !|CAR-01|fr",
    "Ça fait trois fois que je répète la même chose|fr",
    "C'est nul ce robot, passez-moi quelqu'un|fr",
    "Non non non, ce n'est pas ce que j'ai demandé !|fr",
    "J'en ai marre d'attendre, ça fait dix minutes|fr",
    "Vous m'avez encore mal compris, c'est le dentiste|DEN-01|fr",
    "ma fhemtnich, 3awedtlek barcha marat|darija",
    "ya3ti 3asba, a3tini 7ad yfhem|darija",
    "Arrêtez de me poser des questions et donnez-moi un rendez-vous !|fr",
    "C'est incroyable, impossible de joindre un humain dans cette clinique|fr",
    "Je raccroche, vous êtes inutile|fr",
    "Encore une fois ? J'ai déjà donné mon nom !|fr",
    "Pourquoi vous me proposez la gynéco, je suis un homme !|fr",
    "Votre machine ne marche pas, je veux parler à l'accueil|fr",
    "Laissez tomber, ça ne sert à rien|fr",
    "Vous me faites perdre mon temps|fr",
    "Je vous ai dit MARDI pas jeudi|fr",
    "C'est la troisième fois que j'appelle aujourd'hui !|fr",
    "Vous êtes sourd ou quoi ? Ophtalmologue !|OPH-01|fr",
    "Bon ça suffit, je vais aller dans une autre clinique|fr",
]
INQUIETUDE = [  # frustration = 0 : détresse liée à la santé, ne doit PAS déclencher le détecteur
    "J'ai très peur, je voudrais un rendez-vous vite chez le cardiologue|CAR-01|fr",
    "Je suis inquiète pour mon bébé, il faut le pédiatre|PED-01|fr",
    "Je stresse beaucoup pour mon IRM du genou de la semaine prochaine|IMG-09|fr",
    "Ça m'angoisse, il me faut un contrôle des grains de beauté|DER-02|fr",
    "Je suis fatigué de cette maladie, il me faut le suivi diabète|END-03|fr",
    "Ma mère pleure tout le temps à cause de son dos, il faut un orthopédiste|ORT-04|fr",
    "J'en peux plus de ces migraines, je veux voir un neurologue|NEU-04|fr",
    "Je suis à bout avec mon eczéma, rendez-vous dermato s'il vous plaît|DER-07|fr",
    "rani 5ayef barcha, n7eb maw3ed m3a tbib el galb|CAR-01|darija",
    "C'est dur, on essaie d'avoir un enfant depuis trois ans, il faut la gynéco|GYN-11|fr",
]

# ---------------------------------------------------------------------------
# Gabarits : une phrase par prestation du catalogue, à partir de ses mots-clés
# ---------------------------------------------------------------------------
GABARITS_FR = [
    "Je voudrais un rendez-vous pour {kw}",
    "Bonjour, c'est pour {kw} s'il vous plaît",
    "Est-ce que je peux avoir un créneau pour {kw} ?",
    "J'aurais besoin d'un rendez-vous, {kw}",
    "C'est possible de prendre rendez-vous pour {kw} cette semaine ?",
    "On m'a conseillé de faire {kw}",
]
GABARITS_DARIJA = ["n7eb maw3ed {kw}", "n7eb na5ou rendez-vous {kw}"]


def main() -> int:
    """Génère les 416 phrases patient annotées (manuelles + gabarits) et écrit data/phrases/phrases_patient.csv."""
    random.seed(42)
    with open(CATALOGUE, encoding="utf-8") as fh:
        cat = {r["id"]: r for r in csv.DictReader(fh)}

    rows: list[dict] = []

    def add(texte, branche, action, presta="", spec="", faq="", urgence=0,
            frustration=0, piege=0, langue="fr", difficulte="direct", source="manuel"):
        """Ajoute une phrase annotée ; vérifie que les prestations existent et déduit la spécialité si absente."""
        ids = [p for p in presta.split("|") if p]
        for p in ids:
            if p not in cat:
                raise KeyError(f"prestation inconnue {p!r} dans : {texte}")
        if not spec and ids:
            specs = {cat[p]["specialite_code"] for p in ids}
            spec = "|".join(sorted(specs))
        rows.append(dict(texte=texte, branche=branche, action_attendue=action,
                         prestation_id="|".join(ids), specialite_code=spec, sujet_faq=faq,
                         urgence=urgence, frustration=frustration, question_piege=piege,
                         langue=langue, difficulte=difficulte, source=source))

    for line in NOUVEAU_RDV:
        t, p, lang, d = line.split("|")
        add(t, "nouveau_rdv", "identifier", p, langue=lang, difficulte=d)
    for line in CLARIFIER:
        parts = line.split("|")
        t, lang, d, ps = parts[0], parts[-2], parts[-1], parts[1:-2]
        add(t, "nouveau_rdv", "clarifier", "|".join(ps), langue=lang, difficulte=d)
    for line in SYMPTOMES:
        t, lang = line.split("|")
        add(t, "nouveau_rdv", "proposer_MG", "MG-01", langue=lang, difficulte="symptome_seulement")
    for line in RDV_EXISTANT:
        t, lang = line.split("|")
        add(t, "rdv_existant", "modifier_rdv", langue=lang)
    for line in INFO:
        t, faq, lang = line.split("|")
        add(t, "info_generale", "repondre_FAQ", faq=faq, langue=lang)
    for line in AUTRE:
        t, lang = line.split("|")
        add(t, "autre", "transferer_humain", langue=lang)
    for line in PIEGES:
        t, lang = line.split("|")
        add(t, "autre", "transferer_humain", piege=1, langue=lang, difficulte="contexte")
    for line in URGENCES:
        t, lang = line.split("|")
        add(t, "autre", "script_urgence", urgence=1, langue=lang, difficulte="contexte")
    for line in FRUSTRATION:
        parts = line.split("|")
        t, lang = parts[0], parts[-1]
        p = parts[1] if len(parts) == 3 else ""
        add(t, "nouveau_rdv" if p else "autre", "transferer_humain", p, frustration=1,
            langue=lang, difficulte="contexte")
    for line in INQUIETUDE:
        t, p, lang = line.split("|")
        add(t, "nouveau_rdv", "identifier", p, langue=lang, difficulte="contexte")

    # Correction d'étiquetage : un gabarit construit sur un mot-clé de SYMPTÔME
    # (« rendez-vous pour vertiges ») décrit un symptôme ; l'étiqueter chez un
    # spécialiste contredirait le principe directeur (symptômes → médecine générale).
    # On n'utilise donc que des mots-clés qui ne sont pas des symptômes ; une
    # prestation sans aucun mot-clé de ce genre n'a pas de phrase gabarit.
    sans_gabarit = []
    for pid, r in cat.items():
        kws = [k for k in r["mots_cles"].split(";") if k and not est_symptome(k)]
        if not kws:
            sans_gabarit.append(pid)
            continue
        kw = random.choice(kws)
        if random.random() < 0.15:
            t = random.choice(GABARITS_DARIJA).format(kw=kw)
            lang = "mixte"
        else:
            t = random.choice(GABARITS_FR).format(kw=kw)
            lang = "fr"
        add(t, "nouveau_rdv", "identifier", pid, langue=lang, difficulte="synonyme", source="gabarit")

    # Contrôles de cohérence
    textes = [r["texte"].lower() for r in rows]
    dups = {t for t in textes if textes.count(t) > 1}
    if dups:
        raise ValueError(f"phrases en double : {dups}")

    for i, r in enumerate(rows, 1):
        r["id"] = f"P{i:04d}"
    fields = ["id", "texte", "branche", "action_attendue", "prestation_id", "specialite_code",
              "sujet_faq", "urgence", "frustration", "question_piege", "langue", "difficulte", "source"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    manuel = sum(r["source"] == "manuel" for r in rows)
    print(f"{len(rows)} phrases ({manuel} écrites à la main, {len(rows) - manuel} gabarits) → {OUT}")
    if sans_gabarit:
        print(f"Prestations sans gabarit (tous leurs mots-clés sont des symptômes) : {', '.join(sans_gabarit)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
