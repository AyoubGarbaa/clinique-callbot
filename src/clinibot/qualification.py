"""WP3 — Qualification de l'appel en 4 branches, par RÈGLES (aucun LLM).

    nouveau_rdv    prendre un nouveau rendez-vous              → Bot niveau 1 (WP4)
    rdv_existant   reporter, annuler, confirmer un rendez-vous → agent (WP6)
    info_generale  tarifs, CNAM, horaires, adresse, préparation… → RAG sur la FAQ
    autre          résultats d'analyses, question médicale,
                   demande d'un humain, hors périmètre         → transfert humain

Comment ça marche (« score par mots-clés ») :
1. le texte est normalisé (minuscules, sans accents) ;
2. chaque branche a une liste de motifs pondérés :
       poids 3 = indice FORT  (« annuler », « est-ce grave », « résultats »)
       poids 2 = indice moyen (« combien coûte », « horaires », « CNAM »)
       poids 1 = indice faible (« rendez-vous », un nom de spécialité)
3. on additionne les poids trouvés pour chaque branche ; la plus haute gagne ;
4. égalité → ordre de priorité de sécurité : autre > rdv_existant > info > nouveau ;
   aucun indice → « inconnue » : l'agent repose la question fermée.

Pourquoi des règles et pas un modèle ?
- le cahier des charges demande un « filtrage rapide sans LLM » ;
- < 1 ms par phrase, aucun coût, chaque décision s'explique par les motifs trouvés ;
- 4 branches avec des indices très marqués : les règles suffisent.

Sécurité : une question médicale (« est-ce grave ? », « quel médicament ? »)
l'emporte sur tout le reste — même si le patient parle aussi de rendez-vous —
car l'agent ne doit jamais y répondre (principe directeur). Le script d'urgence
(urgence.py) est vérifié AVANT cette étape.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from clinibot.texte import compiler, normaliser

ROOT = Path(__file__).resolve().parents[2]
BRANCHES = ("nouveau_rdv", "rdv_existant", "info_generale", "autre")
PRIORITE = ("autre", "rdv_existant", "info_generale", "nouveau_rdv")  # départage

QUESTION_FERMEE = ("Souhaitez-vous : un, prendre un nouveau rendez-vous ; deux, modifier ou "
                   "annuler un rendez-vous ; trois, une information sur la clinique ; "
                   "ou quatre, autre chose ?")

_ = r"(?:\w+ ){0,3}"  # jusqu'à 3 mots quelconques

# (motif, poids) — motifs écrits sans accents, le texte étant normalisé
REGLES: dict[str, list[tuple[str, int]]] = {
    # Les verbes de modification sont DÉCISIFS (poids 5) : « déplacer ma séance de
    # kiné vendredi » contient beaucoup d'indices faibles de nouveau RDV (séance,
    # kiné, vendredi) mais c'est bien un rendez-vous existant.
    "rdv_existant": [
        (r"annul\w*", 5), (r"report\w*", 5), (r"decal\w*", 5), (r"deplac\w*", 5),
        (r"repousser|avancer|reprogramm\w*", 5),
        (rf"(?:changer|modifier|change|modifie|confirmer|verifier) {_}(?:rendez vous|rdv|heure|date|creneau)", 5),
        (rf"(?:rappeler|oublie|connaitre|savoir|redonner) {_}(?:date|heure|jour) {_}(?:mon|ma|mes)", 5),
        (r"(?:est|reste) (?:toujours )?maintenu\w*", 5),
        (r"(?:mon|ma|notre|son) (?:prochain |premier )?(?:rendez vous|rdv)(?! pour)", 2),
        (r"j ai (?:deja )?(?:un |mon )?(?:rendez vous|rdv)", 2),
        (rf"(?:ne|n) (?:pourrai|pourra|pourrons|pourrais|peux|peut|vais|va) (?:pas|plus) {_}(?:venir|etre la|y aller|passer)", 4),
        (r"(?:serai|suis|serons) en retard", 3), (r"a quelle heure (?:est|c est) mon", 5),
        (r"empech\w*", 2),
        # dialecte / arabe : nbadel (changer), nlghi (annuler), n2a5rou (reporter)
        (r"nbadd?el\w*|nbadl\w*|nfasa[kh]\w*|n[ae]?l[a]?ghi\w*|n2?a?(?:5|kh)h?[e]?r\w*|nwa(?:5|kh)[e]?r\w*", 5),
        (r"\w*الغاء\w*|\w*الغي\w*|\w*تاجيل\w*|\w*اجل\w*|\w*تغيير\w* \w*موعد\w*", 5),
        # darija en lettres arabes (extension dialecte) : changer / annuler / reporter / avancer,
        # PRÈS de « موعد » (« نبدل المناظر » = changer de lunettes, pas de rendez-vous)
        (rf"\w*(?:نبدل|تبدل|نفسخ|تفسخ|نبطل|تبطل|نلغي|تلغي|ناخر|تاخر|نوخر|توخر|نقدم|تقدم)\w* {_}(?:ال)?(?:موعد|رونديفو|rendez vous|rdv)\w*", 5),
        (rf"(?:ال)?(?:موعد|رونديفو|rendez vous|rdv)\w* {_}\w*(?:نبدل|تبدل|نفسخ|تفسخ|نبطل|تبطل|نلغي|تلغي|ناخر|تاخر|نوخر|توخر|نقدم|تقدم)\w*", 5),
        (r"\w*(?:نفسخ|نبطل|نلغي|تفسخلي|تبطللي|تلغيلي)\w*", 4),
    ],
    "info_generale": [
        (r"combien (?:coute|ca coute|coutent|je (?:dois|vais) payer|ca fait)|c est combien", 3),
        (r"prix|tarifs?|couts?|coute|payer|paiement|cheques?|carte bancaire|especes", 2),
        (r"cnam|conventionn\w*|rembours\w*|mutuelle|assurance|prise en charge|tiers payant|accord prealable", 3),
        (r"horaires?|ouvert\w*|ferme\w*|ouvrez|ouvre|heures? d ouverture", 3),
        (r"samedi|dimanche|week end|jours? feries?", 1),
        (r"de garde|permanence", 3),
        (r"adresse|ou (?:se trouve|etes vous|vous trouvez|est situe)\w*|situe\w*|parking|garer|stationnement|bus|metro|transport", 3),
        (r"telephone|numero|joindre|contacter|email", 2),
        # « à jeun » seul est souvent le NOM d'un examen (« glycémie à jeun ») :
        # on ne le compte que dans une tournure de question
        (rf"(?:etre|venir|rester|faut il|dois je|faut|jeuner) {_}a jeun|jeuner|preparer|preparation|se prepare|avant (?:l |la |le |une |un )?(?:examen|irm|echo\w*|scanner|prise|bilan|analyse|coloscopie|mammographie)", 3),
        (rf"(?:faut il|dois je|je dois|est ce qu il faut|il faut|faut) {_}(?:apporter|ramener|venir|boire)", 4),
        (r"(?:faut il|il faut|faut) (?:\w+ )?(?:l |une |un )?ordonnance", 3),
        (r"documents?|papiers?|apporter|ramener", 2),
        (r"sans rendez vous", 4),
        (r"delai|attendre combien|combien de temps|en combien|dure\w*|en plusieurs fois", 3),
        # délai des résultats = information (≠ demander SES résultats → humain)
        (r"(?:prets?|disponibles?) en combien|delai\w* (?:des |de |pour les )?resultats", 5),
        (r"whatsapp|site internet|en ligne", 2),
        (r"parlent? (?:arabe|anglais|francais)|ascenseur|fauteuil roulant|pharmacie|cafeteria|domicile|teleconsultation", 2),
        (r"est ce que vous|vous faites|vous avez|vous acceptez|y a t il|il y a", 1),
        # dialecte / arabe
        (r"9add?ech|bkadd?ech|9addech|soum|wa9tech|wakteh|waktech|win (?:jaya|tjiw|el)|mfat?h?ou?\w*|mfatha", 3),
        (r"\w*سعر\w*|\w*بقداش\w*|\w*عنوان\w*|\w*وين\w*|\w*وقت\w*|\w*مواعيد العمل\w*|\w*الكنام\w*|\w*تعويض\w*", 3),
        # darija en lettres arabes (extension dialecte)
        (r"\w*(?:قداش|وقتاش|تحلو|تسكرو|تخدمو|تقبلو|كنام|نخلص|تخلص|كارطه|كرهبه)\w*", 3),
        (rf"(?:لازم|نجيب|نهز)\w* {_}معايا|\w*اوراق\w*|ما كليتش|ما ناكلش|على الريق|صايم|نصوم", 4),
        # délai des résultats = information (≠ « نتيجه التحليل متاعي » = mes résultats → humain)
        (r"قداش (?:\w+ )?(?:يلزم|ياخذ|تاخذ|من وقت)|وقتاش (?:\w+ )?تخرج|تخرج (?:ال)?نتيجه", 5),
    ],
    "autre": [
        # résultats d'examens (mais « prêts en combien de temps ? » = délai → info)
        (r"resultats?|compte rendu|mes analyses sont pretes", 4),
        # --- questions médicales (jamais traitées par l'agent, poids 4) ---
        # demande de jugement sur la gravité / l'état de santé
        (rf"(?:est ce que c est|c est|est ce) {_}(?:grave|normal|dangereux|inquietant|serieux)", 4),
        (r"dangereu\w*|grave docteur|ca peut attendre|c est urgent ou", 4),
        (r"(?:dois je|je dois|faut il) (?:\w+ ){0,2}inquieter|m inquieter pour", 4),
        # demande de diagnostic : « c'est un mélanome ? », « vous pensez que j'ai… »
        (r"(?:est ce que c est|c est) (?:un|une|la|le|du) (?:cancer|tumeur|melanome|varicelle|hernie|infection|allergie|diabete|grippe|covid)\w*", 4),
        (r"cancer|tumeur|melanome|varicelle|hernie discale", 3),
        (r"vous (?:en )?pensez (?:quoi|que)|qu en pensez vous|ressembl\w*", 4),
        # médicaments, doses, traitements
        (r"(?:quel|quels|quelle|quoi comme) (?:medicament|traitement|cachet|antibiotique|dose|sirop|regime)\w*", 4),
        # (« pilule » et « insuline » seuls sont aussi des actes du catalogue :
        #  consultation contraception, éducation à l'insuline → pas dans cette liste)
        (r"medicament\w*|paracetamol|ibuprofene|doliprane|antibiotique\w*|comprimes?|cachets?|posologie", 4),
        (rf"(?:je|il|elle) (?:dois|doit|peux|peut) (?:prendre|arreter) {_}(?:medicament|traitement|doliprane|paracetamol|antibiotique|cachet|sirop)\w*", 4),
        (r"arreter (?:mon|ma|mes|le|son) traitement", 4),
        # conseils de santé : besoin réel d'un examen, sport, manger avant une opération…
        (r"vraiment besoin|ai je besoin", 4),
        (r"(?:je peux|puis je|est ce que je peux) (?:manger|boire|faire du sport|conduire|faire l irm avec)", 4),
        (r"avec (?:mon|ma|mes) (?:sterilet|pacemaker|stimulateur|probleme|maladie|traitement)", 4),
        (r"guerir|guerison|vivre avec|fait (?:t (?:il|elle) )?mal\b", 4),
        (rf"(?:quel|quelle) (?:\w+ )?(?:specialiste|medecin|docteur) {_}(?:pour|si|quand|consulter)", 4),
        (r"diagnostic|effets? secondaires?|ordonnance a renouveler|renouveler (?:mon |l )?ordonnance", 3),
        (rf"(?:qu est ce que|qu est ce qu|c est quoi|j ai quoi|ca peut etre quoi) {_}(?:j ai|il a|elle a|ca)", 3),
        (r"aux urgences", 4),
        # --- demande explicite d'un humain / hors périmètre ---
        (rf"(?:parl\w*|pass\w*|joindre) {_}(?:humain|personne|quelqu un|secretaire|conseiller|standard|accueil|infirmi\w*|un medecin|le medecin|docteur|directeur)", 4),
        (r"vraie personne|un humain|robot", 4),
        (r"reclamation|plainte|facture|attestation|dossier medical|devis|formulaire", 3),
        (r"poste d|candidature|stage|emploi|recrut\w*|livraison|delegue|directeur", 3),
        (r"hospitalise\w*|de ses nouvelles|nouvelles de", 4),
        (r"(?:oublie|perdu) (?:mon|ma|mes) (?:sac|telephone|cles|portefeuille|lunettes|parapluie)|objets? perdus?", 4),
        (r"(?:operation|chirurgie) esthetique", 3),
        # dialecte / arabe
        (r"khatir|5atir|chnowa? (?:nechreb|nakhou|na5ou|nesta3mel)|dwa|dawa|nata2ij|natija|tahlil (?:mte3i|wjed)", 4),
        (r"nahki|n7ki|nkallem|3abd", 4),
        (r"\w*نتائج\w*|\w*نتيجه\w*|\w*خطير\w*|\w*دواء\w*|\w*دوا\w*", 4),
        # darija en lettres arabes (extension dialecte) : quel médecin pour mes symptômes,
        # combien de comprimés, parler à un humain
        (r"شكون (?:ال)?(?:طبيب|دكتور) (?:\w+ ){0,2}(?:لازم|نمشي|نمشيلو|نشوف)\w*", 4),
        (r"\w*حب(?:ه|ات) (?:\w+ )?\w*نشرب\w*|\w*نشرب\w* (?:\w+ )?\w*حب(?:ه|ات)", 4),
        (r"(?:نحكي|نتكلم|نهدر)\w* مع (?:عبد|انسان|بنادم|حد|واحد|شخص)", 4),
    ],
    "nouveau_rdv": [
        (r"rendez vous|rdv|rendezvous|rendez", 1),
        (rf"(?:prendre|avoir|fixer|reserver|obtenir|caler|programmer) {_}(?:rendez vous|rdv|consultation|seance|creneau|place)", 3),
        (r"(?:je voudrais|j aimerais|je veux|je souhaite|il me faut|j ai besoin|je cherche|je dois) (?:\w+ ){0,4}(?:faire|passer|voir|consulter|prendre|une?|un rendez|consultation|seance|bilan|examen|analyse)\w*", 2),
        (r"consultation|consulter|seance|bilan|examen|depistage|vaccin\w*|controle|visite|echographie|echo|irm|scanner|radio\w*|ecg|electrocardiogramme|mammographie|analyses?|prise de sang|fibroscopie|coloscopie|frottis|audiogramme|spirometrie|kine\w*|detartrage|plombage", 1),
        (r"(?:est ce que|est il possible|pouvez vous|vous pouvez|je peux|on peut) (?:\w+ ){0,3}(?:avoir|me donner|me trouver|prendre|voir|caler|venir)", 1),
        (r"dispo\w*|libre|creneau|cette semaine|semaine prochaine|demain|aujourd hui|lundi|mardi|mercredi|jeudi|vendredi", 1),
        (r"ordonnance|prescrit|m a envoye|m a demande|conseille de faire|c est pour", 1),
        # symptômes SEULS → nouveau RDV (le Bot proposera la médecine générale,
        # sans jamais juger la gravité). Poids faible : une question médicale
        # (« … c'est grave ? ») ou une urgence l'emporte toujours.
        (r"j ai mal|mal (?:au|a la|a l|aux)|douleurs?|fievre|toux|tousse|boutons?|fatigue\w*|vertiges?|"
         r"brulures?|me sens pas bien|malade|fourmill\w*|gratte\w*|s5ana|ka7a|wja3|waja3|mridh", 1),
        # dialecte / arabe
        (r"n7?h?eb|nheb|n7eb|nebghi|nest7a9|n7ab|na3mel|n3adi|nchouf|maw3ed|maw3id|randevou|randivou|rondevou", 2),
        (r"\w*موعد\w*|\w*نحب\w*|\w*حجز\w*|\w*اريد\w*", 2),
        # darija en lettres arabes (extension dialecte) : médecin, examen, symptôme (poids faible)
        (r"\w*(?:طبيب|طبيبه|دكتور|تحليل|اكو|ايكو|راديو|سكانير|كشف|فحص|رونديفو)\w*", 1),
        (r"\w*(?:وجيع|وجع|يوجع|توجع|كحه|سخان)\w*|(?:ياكل|تاكل) فيا", 1),
    ],
}
_REGEX = {b: [(compiler([m]), p) for m, p in regles] for b, regles in REGLES.items()}


def _charger_gazetteer() -> list[str]:
    """Noms de spécialités et mots-clés du catalogue : indice faible de nouveau RDV.

    (Ce n'est PAS l'identification de la prestation — ça, c'est le Bot de l'étape 5.
    Ici on note seulement que le patient parle d'un service de la clinique.)
    """
    mots: set[str] = set()
    d = ROOT / "data" / "catalogue"
    try:
        for fichier, col in (("specialites.csv", "mots_cles"), ("catalogue.csv", "mots_cles")):
            with open(d / fichier, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    mots.update(normaliser(m) for m in r[col].split(";"))
    except FileNotFoundError:
        pass
    # on garde les sigles de 3 lettres (IRM, ECG, OCT, DIU, psy) mais pas les mots
    # trop généraux qui apparaissent aussi hors demande de rendez-vous
    return sorted(m for m in mots if len(m) >= 3 and m not in {"femme", "enfant", "consultation"})


_MOTS_CATALOGUE = _charger_gazetteer()
_GAZETTEER = compiler([m.replace(" ", r"\s") for m in _MOTS_CATALOGUE]) if _MOTS_CATALOGUE else None

# Réponses courtes à la question fermée (« un », « le deuxième », « info »…)
_CHOIX_FERME = {
    "nouveau_rdv": compiler([r"1|un|une|premier|premiere|le premier|nouveau|nouveau rendez vous|wa7ed|wahed"]),
    "rdv_existant": compiler([r"2|deux|deuxieme|second|seconde|modifier|annuler|zouz|zouj"]),
    "info_generale": compiler([r"3|trois|troisieme|information|info|renseignement|tletha|thletha"]),
    "autre": compiler([r"4|quatre|quatrieme|autre|autre chose|arb3a|arba"]),
}


@dataclass
class Qualification:
    branche: str                               # une des BRANCHES, ou "inconnue"
    scores: dict[str, int]
    indices: dict[str, list[str]] = field(default_factory=dict)  # motifs trouvés (explication)
    ambigu: bool = False                       # deux branches à égalité


def qualifier(texte: str) -> Qualification:
    t = normaliser(texte)

    # 1) réponse courte à la question fermée (≤ 3 mots)
    if len(t.split()) <= 3:
        for b, rx in _CHOIX_FERME.items():
            if rx.fullmatch(t) or rx.fullmatch(t.replace("le ", "").replace("la ", "")):
                return Qualification(b, {x: int(x == b) for x in BRANCHES}, {b: [t]})

    # 2) score par mots-clés
    scores, indices = {}, {}
    for b, regles in _REGEX.items():
        trouves = [(m.group(0), p) for rx, p in regles if (m := rx.search(t))]
        scores[b] = sum(p for _, p in trouves)
        indices[b] = [m for m, _ in trouves]
    if _GAZETTEER is not None and (m := _GAZETTEER.search(t)):
        scores["nouveau_rdv"] += 1
        indices["nouveau_rdv"].append(m.group(0))

    best = max(scores.values())
    if best == 0:
        return Qualification("inconnue", scores, indices)
    gagnants = [b for b in PRIORITE if scores[b] == best]
    return Qualification(gagnants[0], scores, {b: v for b, v in indices.items() if v},
                         ambigu=len(gagnants) > 1)
