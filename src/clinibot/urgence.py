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
        # dialecte : « waja3 fi sadrou », « youja3ni 9albi »
        rf"\w*(?:waja3|wja3|waj3a|ouja3|ouje3|yoja3|youja3|youjaa)\w* {_}(?:sdar|sder|sadr|sedr|9alb|galb|qalb)\w*",
        # arabe : « ألم في الصدر »
        rf"\w*الم\w* {_}\w*صدر\w*", r"\w*نوب\w* \w*قلبي\w*", r"\w*جلط\w*",
    ],
    "respiration": [
        rf"(?:du |de )?mal a respirer", rf"difficultes? {_}respir\w*",
        rf"(?:n arrive|n arrivent|ne peut|ne peux|n y arrive) {_}(?:plus |pas )?a respirer",
        r"ne respire (?:plus|pas|presque plus)", r"respire (?:tres )?(?:mal|difficilement)",
        r"(?:s )?etouff\w*", r"suffoqu\w*", r"manque d air", r"souffle coupe",
        # dialecte : « ma najjamch nitnaffes » (je n'arrive pas à respirer),
        # « ma ynajamch yetnaffes », « dhi9 fi nafes », « mkhanek »
        r"nitnaffes\w*", r"netnaffes\w*",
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
        r"\w*نزيف\w*",
    ],
    "autres_urgences_vitales": [
        r"convuls\w*", r"crise d epilepsie", r"avc", r"accident vasculaire",
        r"paralys\w*", r"(?:ne peut|n arrive) plus (?:a )?parler", r"bouche de travers",
        r"intoxi\w*", r"empoisonn\w*", r"overdose", r"avale \w* (?:produit|javel|medicaments)",
        r"suicid\w*", r"me tuer", r"en finir avec (?:la )?vie", r"veux mourir",
        r"mettre fin a (?:mes|ses|ma|sa) (?:jours|vie)",
        r"accident\w*", rf"bless\w* {_}grave\w*", r"grave\w* bless\w*",
        rf"brul\w* {_}grave\w*", rf"grave\w* brul\w*",
        r"reaction allergique", r"choc anaphylactique", r"oedeme",
        rf"(?:visage|gorge|langue|levres|bouche) {_}gonfl\w*", rf"gonfl\w* {_}(?:visage|gorge|langue|levres)",
        r"perdu les eaux", r"en train d accoucher",
        r"samu", r"ambulance", r"190", r"urgences? vitales?",
        r"\w*اسعاف\w*", r"\w*انتحار\w*", r"\w*تسمم\w*",
    ],
}
_REGEX = {groupe: compiler(m) for groupe, m in MOTIFS.items()}


@dataclass
class ResultatUrgence:
    urgence: bool
    groupes: list[str] = field(default_factory=list)   # ex. ["respiration"]
    extraits: list[str] = field(default_factory=list)  # ex. ["mal a respirer"]
    message: str | None = None                          # message fixe à lire


def detecter_urgence(texte: str, langue: str = "fr") -> ResultatUrgence:
    t = normaliser(texte)
    groupes, extraits = [], []
    for groupe, rx in _REGEX.items():
        m = rx.search(t)
        if m:
            groupes.append(groupe)
            extraits.append(m.group(0))
    if not groupes:
        return ResultatUrgence(False)
    return ResultatUrgence(True, groupes, extraits, message_urgence(langue))
