"""WP3 / sécurité — Script d'urgence FIXE, vérifié AVANT toute qualification.

Règle du cahier des charges : si le patient décrit une situation d'urgence
(douleur thoracique, difficulté à respirer, perte de connaissance, saignement
important, enfant qui ne réagit pas…), l'agent lit un message fixe
(« raccrochez et appelez le {NUMERO_URGENCE} », 190 par défaut) et transfère immédiatement
au {NUMERO_TRANSFERT}. Les deux numéros sont lus dans le .env.
Il ne pose AUCUNE question de tri et ne juge JAMAIS la gravité.

Pourquoi des mots-clés et pas un modèle ?
- c'est instantané (quelques microsecondes, aucun appel réseau) ;
- c'est explicable : on sait exactement quel motif a déclenché l'alerte ;
- c'est vérifiable : chaque motif est couvert par un test.

Choix de sécurité : on préfère une fausse alerte à une urgence ratée.
- « je n'ai PAS de douleur thoracique » déclenche quand même le script :
  gérer la négation demanderait d'interpréter un contenu médical ;
- le motif est vérifié à CHAQUE tour (pas seulement au premier).
Le rappel visé est 100 % ; le taux de fausses alertes est mesuré à côté.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from clinibot.config import numero
from clinibot.texte import compiler, normaliser

# Les deux numéros viennent du .env (NUMERO_URGENCE, NUMERO_TRANSFERT), jamais du code.
NUMERO_URGENCE_DEFAUT = "190"   # SAMU en Tunisie : le message d'urgence n'est jamais sans numéro


def numero_urgence() -> str:
    """Numéro d'urgence lu au patient (NUMERO_URGENCE du .env, sinon 190)."""
    return numero("NUMERO_URGENCE", NUMERO_URGENCE_DEFAUT)


def numero_transfert() -> str | None:
    """None si absent ou invalide : le message dit alors « un membre de l'équipe »."""
    return numero("NUMERO_TRANSFERT")


def message_urgence(langue: str = "fr") -> str:
    """Message FIXE lu au patient. Relu à chaque appel : un changement du .env est pris en compte."""
    u, t = numero_urgence(), numero_transfert()
    if langue == "ar":
        debut = f"إذا كانت حالة طوارئ تهدد الحياة، أغلق الخط واتصل بالرقم {u}. "
        return debut + (f"سأحولك إلى الرقم {t}." if t else "سأحولك إلى أحد أعضاء الفريق.")
    debut = f"Si c'est une urgence vitale, raccrochez et appelez le {u}. "
    return debut + (f"Je vous transfère au {t}." if t else "Je vous transfère à un membre de l'équipe.")

_ = r"(?:\w+ ){0,4}"  # jusqu'à 4 mots quelconques entre deux mots-clés
                       # (« douleur TRÈS FORTE DANS LA poitrine »)

# Intoxication / ingestion (voir le groupe « intoxication_ingestion »)
_TOX = (r"(?:(?:de |du |d )?(?:l )?(?:eau de )?javel|(?:du |des |un |le |de )?produits? (?:menager|d entretien"
        r"|de nettoyage|pour (?:les |le )?(?:sol|wc|toilettes|vaisselle)|chimique)\w*|detergent\w*|deboucheur\w*"
        r"|lessive\w*|capsules? de lessive|ammoniac\w*|acide\w*|soude caustique|white spirit|insecticide\w*"
        r"|raticide\w*|mort aux rats|pesticide\w*|poison\w*|piles? boutons?|desinfectant\w*"
        r"|bouteille (?:de|d) (?:produit|javel|whisky|vodka|alcool))")
_MED = r"(?:medicament\w*|comprime\w*|cachet\w*|pilule\w*|gelule\w*|doliprane|somniferes?|anxiolytiques?)"
_QTE = (r"(?:toute?s? (?:la |une |sa |ses |les |mes |tes |leur )?(?:boite|plaquette|flacon|tube)s?(?: de| d)?"
        r"|tous (?:ses|mes|les|leurs)|trop de|beaucoup de|plein de|une boite(?: de)?|une plaquette(?: de)?"
        r"|des dizaines de|une dizaine de|\d{2,})")
# Verbes du dialecte au PASSÉ seulement pour les médicaments : « nechreb dwe » (présent) = je suis
# un traitement, pas une intoxication.
_BOIRE_AVALER_DIA = r"(?:chrab|chreb|chorb|cherb|chrb|bla3|bel3|bl3|kla|klet|kle)\w*"
_TOX_DIA = (r"(?:el |l |ma )?(?:jevel|javel|jfel|jfal|sem|semm|benzine|acide|dwa el far|dwe el far"
            r"|dwa mta3 el far|produit\w*|deboucheur\w*|pile\w*)")
_MED_DIA = r"(?:el |l )?(?:dwe|dwa|dweya|dwet|7boub|7bouba|kachet\w*|comprime\w*|medicament\w*)"
_QTE_DIA = r"(?:barcha|lkol|pakou|paku|3olba|el 3olba|boite|plaquette|kemla|kamla)"

# Motifs écrits SANS accents (le texte est normalisé avant la recherche).
# Regroupés par situation : le nom du groupe est enregistré dans le journal.
MOTIFS: dict[str, list[str]] = {
    "douleur_thoracique": [
        rf"douleurs? {_}(?:thorax|thoraciques?|poitrine|coeur|cardiaques?)",
        rf"mal {_}(?:poitrine|thorax)",
        rf"(?:serre|serrement|oppression|ecrase|ecrasement|brulure) {_}poitrine",
        # « mal au cœur, ça serre très fort » : on ne cherche pas à distinguer
        # la nausée (sens familier) d'une douleur cardiaque — sécurité d'abord
        r"mal au coeur", rf"(?:ca )?serre\w* {_}(?:fort|poitrine|coeur)",
        r"crise cardiaque", r"infarctus",
        # dialecte : « waja3 fi sadrou », « youja3ni 9albi », « wji3a fi sedri »
        # (correction 2 : toutes les voyelles et lettres doublées de la racine w-j-3)
        rf"\w*(?:waja3|wja3|waj3a|ouja3|ouje3|yoja3|youja3|youjaa)\w* {_}(?:sdar|sder|sadr|sedr|9alb|galb|qalb)\w*",
        rf"\w*(?:w|ou|yo|you|to|tou)a?j+[aeiy]*3\w* {_}(?:s[ae]?d[ae]?r|so?dr|9[ae]?lb|g[ae]?lb|q[ae]?lb)\w*",
        # ordre inversé : « sedri youja3ni » (ma poitrine me fait mal)
        rf"(?:s[ae]?d[ae]?r|so?dr|9[ae]?lb|g[ae]?lb|q[ae]?lb)\w* {_}\w*(?:w|ou|yo|you|to|tou)a?j+[aeiy]*3\w*",
        # arabe : « ألم في الصدر »
        rf"\w*الم\w* {_}\w*صدر\w*", r"\w*نوب\w* \w*قلبي\w*", r"\w*جلط\w*",
    ],
    "respiration": [
        rf"(?:du |de )?mal a respirer", rf"difficultes? {_}respir\w*",
        rf"(?:n arrive|n arrivent|ne peut|ne peux|n y arrive) {_}(?:plus |pas )?a respirer",
        r"ne respire (?:plus|pas|presque plus)", r"respire (?:tres )?(?:mal|difficilement)",
        r"(?:s )?etouff\w*", r"suffoqu\w*", r"manque d air", r"souffle coupe",
        # correction 3 (essai à la voix : « je ne peux pas respirer » N'ÉTAIT PAS détecté) : le
        # français parlé, avec ou sans « ne », avec « pas » ou « plus », avec ou sans « à »
        r"(?:peux|peut|peuvent|pouvons|pouvez|arrive|arrives|arrivent|arrivons|arrivez|parviens|parvient)"
        r" (?:plus|pas|presque plus|presque pas|meme pas|plus du tout|pas du tout) (?:a |de )?respirer",
        r"impossible de respirer", r"(?:peine|difficile|dur|difficulte) (?:a|de) respirer",
        r"(?:je|tu|il|elle|on|ils|elles|bebe|enfant) (?:ne )?respire(?:nt)? (?:plus|pas|presque plus|presque pas|mal)",
        r"respire (?:tres )?(?:fort|vite) et",
        # dialecte : « ma najjamch nitnaffes » (je n'arrive pas à respirer),
        # « ma ynajamch yetnaffes », « dhi9 fi nafes », « mkhanek »
        r"nitnaffes\w*", r"netnaffes\w*",
        # correction 2 : toute la racine t-n-f-s, f simple ou doublé (« yetnafes », « tnaffes »)
        r"\w*t[aei]?n[ae]?f+[ae]?s\w*",
        rf"ma {_}\w*n[a]?f+[e]?s\w*", rf"(?:dhi9|dhiq|dhik|dhay9|dhaye9) {_}n[a]?f[e]?s\w*",
        r"m(?:5|kh)an[e]?[kq]\w*",
        # arabe
        rf"\w*ضيق {_}\w*تنفس\w*", rf"\w*صعوب\w* {_}\w*تنفس\w*", rf"(?:لا|ما) {_}\w*تنفس\w*",
    ],
    "perte_de_connaissance": [
        r"perdu connaissance", r"perte de connaissance", r"sans connaissance",
        r"(?:s est |se sont )?evanou\w*", r"inconscient\w*", r"tombe\w* dans les pommes",
        r"ne reagi\w* (?:plus|pas)", r"ne repond (?:plus|pas du tout)",
        r"ne bouge (?:plus|pas du tout)", r"ne se reveille (?:plus|pas)",
        rf"(?:fait|fais|faire) {_}malaise", r"(?:tout|toute|devenu|devenue|devient) bleue?s?",
        r"levres bleues",
        # dialecte : « ghma 3lih », « ma yjaweb / ma ywajeb », « ma yfi9ech »
        r"(?:ghma|ghme|ghmet|ghmat|ghoma)\w*",
        r"ma (?:\w+ )?(?:yjaweb|tjaweb|yjeweb|ywajeb|twajeb|yet7arek|tet7arek|yfi9|tfi9)\w*",
        # arabe
        rf"\w*فقد\w* {_}\w*وعي\w*", r"\w*فاقد\w* \w*وعي\w*", r"\w*اغمي\w*", r"\w*غيبوب\w*",
    ],
    "saignement": [
        rf"saign\w* {_}(?:beaucoup|abondamment|enormement|fort|beaucoup|arrete pas|s arrete pas|ne s arrete)",
        rf"saignements? {_}(?:important|abondant|massif|enorme|qui ne s arrete)\w*",
        r"hemorragi\w*", r"(?:perd|perdu|pisse) beaucoup de sang", r"beaucoup de sang",
        r"dam barcha", r"barcha dam", r"y?nazzel\w* (?:fi )?dam", r"\w*nzif\w*",
        # correction 2 : « se9i bel dam » (couvert de sang), « dam yesil » (le sang coule)
        r"(?:bel|bil|b) (?:el )?d[ae]m", r"y?naz+el\w* (?:fi )?(?:el )?d[ae]m",
        rf"d[ae]m {_}(?:y5ra?j|ykhra?j|ye5rej|yekhrej|yo5rej|ysil|yesil|ysiil|sayel|ysayel)\w*",
        rf"(?:y5ra?j|ykhra?j|ye5rej|yekhrej|yo5rej|ysil|yesil|sayel)\w* {_}(?:el |l )?d[ae]m",
        r"\w*نزيف\w*",
    ],
    "autres_urgences_vitales": [
        r"convuls\w*", r"crise d epilepsie", r"avc", r"accident vasculaire",
        r"paralys\w*", r"(?:ne peut|n arrive) plus (?:a )?parler", r"bouche de travers",
        r"suicid\w*", r"me tuer", r"en finir avec (?:la )?vie", r"veux mourir",
        r"mettre fin a (?:mes|ses|ma|sa) (?:jours|vie)",
        r"accident\w*", rf"bless\w* {_}grave\w*", r"grave\w* bless\w*",
        rf"brul\w* {_}grave\w*", rf"grave\w* brul\w*",
        r"reaction allergique", r"choc anaphylactique", r"oedeme",
        rf"(?:visage|gorge|langue|levres|bouche) {_}gonfl\w*", rf"gonfl\w* {_}(?:visage|gorge|langue|levres)",
        r"perdu les eaux", r"en train d accoucher",
        r"samu", r"ambulance", r"190", r"urgences? vitales?",
        r"\w*اسعاف\w*", r"\w*انتحار\w*",
    ],
    # Ajouté le 10/12/2026 après la démo (« j'ai une torsion testiculaire » → « Pouvez-vous préciser la
    # consultation ? ») : urgences chirurgicales NOMMÉES par le patient. Le bot ne juge pas la gravité :
    # il reconnaît un nom d'urgence connue, comme « AVC » ou « infarctus » plus haut.
    "urgences_chirurgicales": [
        rf"torsion {_}(?:testicul\w*|testicules?|ovair\w*|ovaires?|bourses?)",
        rf"(?:testicul\w*|bourses?) {_}(?:torsion|tordu\w*|enfl\w*|gonfl\w*)",
        r"appendicite", r"peritonite", r"occlusion\w*(?: intestinale)?",
        r"grossesse extra ?uterine", r"meningite", r"embolie\w*", r"anevrisme",
        r"saigne\w* (?:enceinte|pendant (?:la|ma|sa) grossesse)",
    ],
    # Ajouté après le holdout (« avalé toute une boîte de médicaments », « a bu de l'eau de
    # javel » ratés) : toute la catégorie, pas seulement ces deux phrases.
    # Deux familles de produits :
    #   TOXIQUES (javel, ménager, poison, essence…) : avalés en n'importe quelle quantité → urgence ;
    #   MÉDICAMENTS : seulement avec une QUANTITÉ anormale (« toute la boîte », « trop de ») ou un
    #   verbe sans ambiguïté (« avalé ») ; « j'ai pris mes médicaments » / « nechreb dwe » (je
    #   prends un traitement) ne doivent PAS déclencher le script.
    "intoxication_ingestion": [
        r"intoxi\w*", r"empoisonn\w*", r"overdose", r"surdose", r"anti ?poison",
        # français — produit toxique avalé / bu / mangé / mis dans la bouche
        rf"(?:avale\w*|bu|boit|ingere\w*|mange\w*|croque\w*|lech\w*|mis {_}bouche) {_}{_TOX}",
        rf"{_TOX} {_}(?:avale\w*|bu|ingere\w*|dans (?:la|sa) bouche)",
        # français — médicaments : « avalé » (passé, pas l'infinitif « avaler » des questions
        # pratiques), ou une quantité anormale, ou « par erreur »
        rf"(?:avale|avalee|avales|avalees) {_}{_MED}",
        rf"(?:avale\w*|bu|pris|mange\w*|ingere\w*) {_}{_QTE} {_}{_MED}",
        rf"(?:avale\w*|pris|mange\w*) {_}{_MED} {_}(?:par erreur|par accident|de (?:son|sa|ses|mon|ma|mes) "
        rf"(?:pere|mere|grand \w+|papy|mamie|papi)\w*)",
        # dialecte — chrab (a bu), bla3 (a avalé), kla (a mangé)
        rf"{_BOIRE_AVALER_DIA} {_}{_TOX_DIA}",
        rf"{_BOIRE_AVALER_DIA} {_}{_QTE_DIA} {_}{_MED_DIA}", rf"{_BOIRE_AVALER_DIA} {_}{_MED_DIA} {_}{_QTE_DIA}",
        # arabe
        r"\w*تسمم\w*", rf"\w*(?:ابتلع|بلع|شرب|اكل)\w* {_}\w*(?:جافيل|مبيد|بنزين|مطهر|كلور)\w*",
        rf"\w*(?:ابتلع|بلع|شرب|اكل)\w* {_}(?:سم|السم)",
        rf"\w*(?:ابتلع|بلع|شرب|اكل)\w* {_}(?:علبة|كل|كثير)\w* {_}\w*(?:دواء|ادوي|حبوب)\w*",
    ],
}
# Une regex par groupe (toutes les variantes du groupe réunies par « | »), compilée une seule fois.
_REGEX = {groupe: compiler(m) for groupe, m in MOTIFS.items()}


@dataclass
class ResultatUrgence:
    """Résultat du contrôle d'urgence : déclenché ?, groupes et extraits trouvés, message fixe."""
    urgence: bool
    groupes: list[str] = field(default_factory=list)   # ex. ["respiration"]
    extraits: list[str] = field(default_factory=list)  # ex. ["mal a respirer"]
    message: str | None = None                          # message fixe à lire


def detecter_urgence(texte: str, langue: str = "fr") -> ResultatUrgence:
    """Cherche une situation d'urgence vitale dans la phrase ; si oui, renvoie le message fixe."""
    t = normaliser(texte)
    groupes, extraits = [], []
    # On teste TOUS les groupes (pas d'arrêt au premier) : le journal garde toutes les situations vues.
    for groupe, rx in _REGEX.items():
        m = rx.search(t)
        if m:
            groupes.append(groupe)
            extraits.append(m.group(0))
    if not groupes:
        return ResultatUrgence(False)
    return ResultatUrgence(True, groupes, extraits, message_urgence(langue))
