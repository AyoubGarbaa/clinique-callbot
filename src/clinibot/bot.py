"""WP4 — Bot niveau 1 : identifier la PRESTATION demandée, sans LLM.

    texte (branche nouveau_rdv)
      │
      ▼
    ① Normalisation        minuscules, sans accents, sans mots-outils (« le », « pour »…)
      ▼
    ② Filtre A — spécialité  le patient NOMME-t-il un spécialiste ? (« cardiologue »,
      │                      « dermato », « tbib el 3inin » = médecin des yeux)
      ▼
    ③ Filtre B — prestation  gazetteer (mots-clés de catalogue.csv) + recherche floue
      │                      RapidFuzz : chaque mot-clé est comparé aux groupes de mots
      │                      de la phrase ; « electrocardiograme » (faute) ≈ « électrocardiogramme »
      ▼
    ④ Score de confiance     abaissé si la prestation fait partie d'une paire confondable
      │                      (confusions.csv), surtout si l'autre membre est aussi trouvé
      ▼
    ⑤ Décision               identifier  (confiance ≥ seuil)
                             clarifier   (« Voulez-vous dire A ou B ? »)
                             proposer_MG (le patient ne décrit QUE des symptômes)

Principe directeur : le Bot n'oriente JAMAIS vers un spécialiste à partir de
symptômes. Pour cela, chaque mot-clé du catalogue reçoit un TYPE :
    acte          « électrocardiogramme », « IRM genou »   → peut identifier seul
    corps         « genou », « dos », « gorge »            → indice faible (poids 0,7)
    generique     « consultation », « contrôle »          → indice très faible (0,6)
    symptome      « vertiges », « mal aux dents »          → JAMAIS utilisé pour choisir ;
                                                             signale seulement des symptômes
Exemple : « J'ai mal au dos quand je me lève » → symptôme + partie du corps,
aucun acte, aucun spécialiste nommé → médecine générale (MG-01).
Mais « Je voudrais une IRM du dos » → acte nommé → IMG-10.

Écart au cahier des charges (ORIENTATION=specialiste, défaut) : symptômes d'un organe PRÉCIS →
proposer_specialiste. La spécialité vient d'une table de règles (ORIENTATION_SYMPTOMES), la
consultation du modèle 4 (consultation_orientee), et le patient confirme (« Consultation dentaire.
Cela vous convient-il ? »). Avec ORIENTATION=mg, le principe ci-dessus s'applique à la lettre.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz

from clinibot.texte import normaliser

ROOT = Path(__file__).resolve().parents[2]
CATALOGUE_DIR = ROOT / "data" / "catalogue"

# ---------------------------------------------------------------- réglages
SEUIL_FLOU = 88          # ratio RapidFuzz minimal (0-100) pour accepter un mot-clé approché
LONGUEUR_EXACTE = 4      # mots-clés de ≤ 4 lettres (ECG, IRM, dos) : correspondance exacte seulement
SEUIL_IDENTIFIER = 0.80  # confiance minimale pour identifier sans demander
ECART_CANDIDATS = 15     # points d'écart pour garder un 2e candidat dans la clarification
POIDS = {"acte": 1.0, "specialiste": 0.9, "corps": 0.7, "generique": 0.6}
PENALITE_PAIRE_TROUVEE = 0.25   # les deux membres d'une paire confondable sont trouvés
PENALITE_PAIRE = 0.10           # la prestation appartient à une paire confondable
PENALITE_PROCHE = 0.15          # un autre candidat a presque le même score
PRESTATION_MG = "MG-01"
SEUIL_SEUL = 0.80        # modèle 4 seul : probabilité minimale pour identifier sans demander

MOTS_OUTILS = set("""
a ai au aux avec c ca ce ces cette chez d dans de depuis des du e en est et euh il ils j je
l la le les leur lui m ma me mes moi mon n ne nous on ou par pas pour qu que qui s sa se
ses si son sur t ta te tes ton tu un une vos votre vous y bonjour allo oui svp plait merci
bonsoir bonsoire bonjours bonjoure bonne journee soiree salut slt salam aslema coucou bjr bsr
madame monsieur mademoiselle docteur
voudrais veux voulais souhaite aimerais faut faire fait besoin dois doit peux peut pouvez
avoir rendez vous rdv quelqu quelque chose truc juste plus sais peu
""".split())
# Synonymes ramenés à une seule forme, dans la phrase ET dans les mots-clés
SYNONYMES = {"echographie": "echo", "echographies": "echo", "radiographie": "radio",
             "fils": "enfant", "fille": "enfant", "garcon": "enfant", "enfants": "enfant"}
# Demande GÉNÉRIQUE d'analyses (« une prise de sang », « des analyses ») : le laboratoire est nommé, mais
# pas l'analyse. Sans cette règle, la recherche floue accrochait un mot (« examen de sang » → « Examen
# cytobactériologique des urines »). « du sang dans les urines » (un symptôme) n'est PAS reconnu ici.
ANALYSES_GENERIQUES = re.compile(r"\b(?:prises? de sang|analyses?(?: (?:(?:de |du )?sang|sanguines?|medicales?|biologiques?))?"
                                 r"|examens? (?:(?:de|du) )?sang|bilans? (?:sanguins?|biologiques?)|tests? sanguins?"
                                 r"|laboratoire|labo)\b")
# Spécialités sans « première consultation » : nommées seules, on demande l'acte (exemples lus au patient).
EXEMPLES_ACTES = {
    "LAB": ("De quelle analyse s'agit-il ? Par exemple : numération formule sanguine, glycémie à jeun ou "
            "bilan lipidique. Vous pouvez aussi me lire votre ordonnance."),
    "IMG": ("Quel examen d'imagerie souhaitez-vous : une radiographie, une échographie, un scanner ou une IRM ? "
            "Vous pouvez aussi me lire votre ordonnance."),
    "KIN": ("Pour quelle rééducation : le dos, le genou, l'épaule, ou autre chose ? "
            "Vous pouvez aussi me lire votre ordonnance."),
}

# Hésitation du patient entre deux choses → on demande plutôt que de deviner
HESITATION = re.compile(r"\b(?:je ne sais (?:plus|pas)|je sais pas|ou bien|ou juste|lequel|laquelle)\b")
PENALITE_HESITATION = 0.30

# Expressions de SYMPTÔMES (texte normalisé). Leur présence, sans acte ni
# spécialiste nommé, déclenche la proposition de médecine générale.
# Construction : r"\b(?:" + "motif1|motif2|…" + r")\b" → une seule regex à mots entiers.
SYMPTOMES = re.compile(r"\b(?:" + "|".join([
    r"mal (?:au|a la|a l|aux|de|a)", r"maux de", r"(?:du |de )?sang dans (?:les |mes |ses |l )?(?:urines?|selles?|crachats?)", r"douleurs?", r"fievre", r"toux", r"tousse\w*",
    r"vertiges?", r"tete qui tourne", r"(?:voir|vois) flou", r"boutons?", r"demangeaisons?",
    r"gratte\w*", r"fatigue\w*", r"brulures?", r"nausees?", r"vomi\w*", r"diarrhee",
    r"sifflements?", r"fourmill\w*", r"me sens pas bien", r"malade", r"rhume", r"enrhume\w*",
    r"essouffl\w*", r"dors mal", r"stresse\w*", r"oublis", r"taches?", r"coliques?",
    r"s5ana", r"ka7a", r"wja3", r"waja3", r"mridh\w*",
]) + r")\b")

# Parties du corps / organes : indice faible, jamais suffisant pour choisir un spécialiste
CORPS = set("""
genou genoux epaule epaules dos main mains pied pieds cheville poignet hanche gorge
oreille oreilles nez yeux oeil dent dents peau coeur ventre estomac foie rein reins vessie
prostate sein seins tete cou bras jambe jambes cheveux poumons os articulation
articulations thyroide uterus ovaires abdomen col visage rachis poils
""".split())
# ORIENTATION depuis les symptômes (ORIENTATION=specialiste, défaut). Organe ou plainte typique cité
# dans la phrase (texte normalisé) → spécialité. L'ordre compte : le 1er motif trouvé l'emporte
# (« mon enfant a mal aux dents » → pédiatrie, le pédiatre oriente). Une plainte vague (« fièvre »,
# « fatigue », « vertiges ») ne figure pas ici : elle reste en médecine générale.
# Le modèle 4 ne décide PAS de la spécialité (il envoyait « mon enfant a de la fièvre » vers
# l'épilepsie) : il choisit seulement la consultation, à l'intérieur de la spécialité trouvée ici.
ORIENTATION_SYMPTOMES: list[tuple[str, re.Pattern]] = [(code, re.compile(r"\b(?:" + motifs + r")\b")) for code, motifs in [
    ("PED", r"enfants?|fils|fille|bebes?|nourrissons?|garcon"),
    ("GYN", r"enceinte|grossesse|regles|seins?|uterus|ovaires?|pertes blanches"),
    ("DEN", r"dents?|dentaire|gencives?|molaires?|carie|machoire|snan"),
    ("OPH", r"yeux|oeil|vue|vois flou|voir flou|paupieres?|3inin"),
    ("ORL", r"oreilles?|nez|gorge|sinus|amygdales?|entends? mal|bouche|wdhen"),
    ("DER", r"peau|boutons?|demangeaisons?|gratte\w*|eczema|acne|cheveux|ongles?|taches?|jeld"),
    ("CAR", r"coeur|palpitations?|tension|cardiaque|galb|9alb"),
    ("PNE", r"poumons?|tousse\w*|toux|essouffl\w*|respir\w*|sifflements?|asthme|ria"),
    ("GAS", r"ventre|estomac|digestion|diarrhee|constipe\w*|brulures? d estomac|nausees?|vomi\w*|kerch"),
    ("URO", r"urines?|uriner|vessie|prostate|reins?|testicul\w*|testicules?|bourses?|verge|penis"),
    ("END", r"thyroide|diabete|sucre|sokkor"),
    ("NEU", r"tete|migraines?|maux de tete|fourmill\w*|engourdi\w*"),
    ("RHU", r"articulations?|rhumatismes?"),
    ("ORT", r"dos|genoux?|epaules?|hanches?|chevilles?|poignets?|cou|nuque|os|bras|jambes?|pieds?|3dham"),
    ("PSY", r"stresse?\w*|angoiss\w*|anxi\w*|deprim\w*|dors mal|insomnies?|moral"),
]]
GENERIQUES = {"consultation", "controle", "ordonnance", "souffle", "canal", "crises",
              "calculs", "therapie", "regime", "extraction", "implant", "entendre",
              "hormones", "memoire", "croissance", "chirurgie", "voyage", "sinus",
              "dilatation", "a distance", "wasfa",
              # personnes : « mon enfant », « ma fille » ne désignent pas un acte
              "enfant", "bebe", "femme", "homme"}

# Filtre A : mots-clés de spécialité qui sont des NOMS DE SPÉCIALISTES (titres)
# Deux façons d'être un titre : finir par un suffixe de métier (…logue, …iste, …iatre, …ien)
# OU être exactement une forme courte connue (^…$ : « cardio », « dermato », « orl »…).
_TITRE =re.compile(r"(?:logue|logiste|iste|iatre|ien|enne|eute)$|^(?:cardio|dermato|gyne|gyneco|"
                    r"ophtalmo|gastro|endocrino|neuro|pneumo|uro|rhumato|traumato|psy|kine|labo|"
                    r"orl|radio\w*|imagerie|chirurg\w*|dentaire|laboratoire|reeducation|"
                    r"medecin traitant|medecin de famille|orthopedie)$")
# « médecin des … », « tbib el … » (le mot de liaison est facultatif) : suivi d'un organe.
_MEDECIN_DE = r"(?:tbib|docteur|medecin|toubib)(?: (?:el|mta3|des|du|de|pour))?"


# ---------------------------------------------------------------- données
@dataclass
class Prestation:
    """Une prestation du catalogue et ses mots-clés typés."""
    id: str
    specialite: str
    nom: str
    type: str
    mots_cles: list[tuple[str, str]]   # (mot-clé normalisé, type)


def _sans_outils(t: str) -> list[str]:
    """Mots utiles de la phrase : normalisés, synonymes unifiés, mots-outils retirés."""
    # SYNONYMES.get(m, m) : le synonyme s'il existe, sinon le mot lui-même.
    mots =[SYNONYMES.get(m, m) for m in normaliser(t).split()]
    return [m for m in mots if m not in MOTS_OUTILS]


def type_mot_cle(kw_complet: str, kw: str) -> str:
    """Type d'un mot-clé : symptome, specialiste, generique, corps ou acte.

    Le test « symptôme » se fait sur le mot-clé COMPLET (« maux de tête ») : sans
    les mots-outils (« maux tête »), le motif « maux de » ne serait plus reconnu.
    """
    if SYMPTOMES.search(kw_complet):
        return "symptome"
    if _TITRE.search(kw):            # « cardiologue », « dermato » : nom du spécialiste
        return "specialiste"
    if kw in GENERIQUES:
        return "generique"
    if all(m in CORPS for m in kw.split()):   # tous les mots sont des parties du corps
        return "corps"
    return "acte"


def est_symptome(mot_cle: str) -> bool:
    """Vrai si un mot-clé brut du catalogue (« maux de tête ») décrit un symptôme.

    Utilisé aussi par scripts/build_phrases.py : une phrase fabriquée à partir d'un
    symptôme ne peut pas être étiquetée « prestation de spécialiste ».
    """
    return type_mot_cle(normaliser(mot_cle), " ".join(_sans_outils(mot_cle))) == "symptome"


def charger_catalogue(d: Path = CATALOGUE_DIR):
    """Lit les 3 CSV du catalogue.

    Renvoie (prestations, titres de spécialistes, organes, noms de spécialités, paires confondables).
    """
    prestations: dict[str, Prestation] = {}
    with open(d / "catalogue.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            textes = r["mots_cles"].split(";")
            # le nom de la prestation est aussi un mot-clé ; « Électrocardiogramme (ECG) »
            # donne deux mots-clés : « electrocardiogramme » et « ecg »
            # partition("(") coupe en 3 : avant « ( », « ( » lui-même, après « ( ».
            nom, _, paren = r["prestation"].partition("(")
            textes += [nom, paren.rstrip(")")] if paren else [nom]
            kws = {}   # dict : un même mot-clé n'est gardé qu'une fois
            for t in textes:
                k = " ".join(_sans_outils(t))
                if k:
                    kws[k] = type_mot_cle(normaliser(t), k)
            prestations[r["id"]] = Prestation(r["id"], r["specialite_code"], r["prestation"],
                                              r["type"], list(kws.items()))
    titres: dict[str, str] = {}     # titre normalisé → code spécialité
    organes: dict[str, str] = {}    # organe (pour « tbib el 3inin ») → code spécialité
    noms_specialites: dict[str, str] = {}
    with open(d / "specialites.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            noms_specialites[r["code"]] = r["specialite"]
            titres[normaliser(r["specialite"])] = r["code"]
            for kw in r["mots_cles"].split(";"):
                k = normaliser(kw)
                if not k:
                    continue
                # L'expression entre parenthèses choisit le DICT où écrire : un titre de
                # spécialiste va dans `titres`, tout autre mot-clé (organe…) dans `organes`.
                (titres if _TITRE.search(k) else organes)[k] = r["code"]
    # frozenset : ensemble NON ordonné et non modifiable → {A, B} == {B, A}, et il peut
    # être mis dans un set. On teste ainsi une paire sans se soucier de l'ordre.
    paires: set[frozenset] = set()
    with open(d / "confusions.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            paires.add(frozenset((r["id_a"], r["id_b"])))
    return prestations, titres, organes, noms_specialites, paires


# ---------------------------------------------------------------- résultat
@dataclass
class Candidat:
    """Une prestation candidate trouvée dans la phrase, avec son score et ce qui l'a fait trouver."""
    prestation_id: str
    score: float              # 0-100 après pondération
    mot_cle: str              # ce qui a été reconnu (explication)
    type: str                 # acte · specialiste · corps · generique
    exact: bool = False        # mot-clé trouvé à l'identique (pas en flou)


@dataclass
class ResultatBot:
    """Décision du Bot niveau 1 pour une phrase (action, prestation, candidats, message)."""
    action: str                         # identifier · clarifier · proposer_MG
    prestation_id: str | None            # prestation retenue (identifier / proposer_MG)
    candidats: list[Candidat]            # classés, le 1er = top-1
    confiance: float
    specialites_nommees: list[str] = field(default_factory=list)   # filtre A
    symptomes: list[str] = field(default_factory=list)
    raisons: list[str] = field(default_factory=list)
    message: str = ""

    @property
    def top(self) -> list[str]:
        """Identifiants des candidats, du meilleur au moins bon."""
        return [c.prestation_id for c in self.candidats]


class Bot:
    """Bot niveau 1 : identifie la prestation demandée (gazetteer + flou + garde « symptômes → MG »)."""

    def __init__(self, flou: bool = True, penalite_paires: bool = True, classifieur=None,
                 accord: bool = True, orienter: bool | None = None, seul: bool = False):
        """seul (PRESTATION=seul, option ; le défaut du pipeline est l'hybride PRESTATION=modele) : le MODÈLE 4 SEUL choisit la prestation, sans
        gazetteer ni recherche floue (voir _modele_seul). Les règles de sécurité restent avant lui.
        orienter : symptômes d'un organe précis → consultation de cette spécialité, à confirmer
        (« mal aux dents » → Consultation dentaire ?). None = lu dans le .env (ORIENTATION=specialiste
        par défaut ; ORIENTATION=mg revient au cahier des charges : symptômes → médecine générale).
        flou / penalite_paires : variantes comparées par scripts/eval_bot.py.
        classifieur : ClassifieurPrestation (modèle 4) ou None. Avec flou=True, il travaille AVEC la
        recherche floue : en repli quand elle ne trouve rien de solide, et (accord=True) pour confirmer
        son 1er candidat quand elle hésite. Avec flou=False, il la remplace (mots-clés exacts, puis lui)."""
        self.classifieur = classifieur
        self.accord = accord
        self.seul = seul and classifieur is not None
        if orienter is None:
            from .config import lire
            orienter = lire("ORIENTATION", "specialiste") != "mg"
        self.orienter = orienter
        # Déballage des 5 valeurs renvoyées par charger_catalogue dans 5 attributs.
        (self.prestations, self.titres, self.organes,
         self.noms_specialites, self.paires) = charger_catalogue()
        self.flou = flou                      # False = gazetteer exact seul (comparaison)
        self.penalite_paires = penalite_paires
        # prestation « par défaut » d'une spécialité : sa 1re « première consultation »
        self.defaut: dict[str, str] = {}
        for p in self.prestations.values():
            if p.type == "première consultation":
                # setdefault n'écrit que si la clé n'existe pas encore → on garde la PREMIÈRE.
                self.defaut.setdefault(p.specialite, p.id)
        # Regex de tous les titres, les plus LONGS d'abord : « gastro enterologue » doit être
        # essayé avant « gastro », sinon la regex s'arrêterait au morceau court.
        # re.escape protège les caractères spéciaux éventuels des titres.
        self._rx_titres = re.compile(r"\b(?:" + "|".join(
            re.escape(t) for t in sorted(self.titres, key=len, reverse=True)) + r")\b")
        # « médecin des yeux » : _MEDECIN_DE suivi d'un organe ; l'organe est le groupe 1.
        self._rx_organes = re.compile(_MEDECIN_DE + r" (" + "|".join(
            re.escape(o) for o in sorted(self.organes, key=len, reverse=True)) + r")\b")

    # ------------------------------------------------------------ filtre A
    def filtre_a(self, t_norm: str) -> list[str]:
        """Spécialités NOMMÉES par le patient (titre ou « médecin des yeux »)."""
        trouve = [self.titres[m.group(0)] for m in self._rx_titres.finditer(t_norm)]
        trouve += [self.organes[m.group(1)] for m in self._rx_organes.finditer(t_norm)]
        return list(dict.fromkeys(trouve))  # sans doublons, ordre conservé

    # ------------------------------------------------------------ filtre B
    def _score_mot_cle(self, kw: str, mots: list[str]) -> float:
        """Meilleure ressemblance (0-100) entre un mot-clé et un groupe de mots de la phrase.

        On compare le mot-clé de n mots à chaque suite de n mots consécutifs de la phrase
        (fuzz.ratio = 100 − distance d'édition relative). Les mots-clés très courts
        (ECG, IRM, dos) ne sont acceptés qu'à l'identique : en flou, « dos » ≈ « des ».
        """
        n = len(kw.split())
        # Fenêtre glissante : toutes les suites de n mots consécutifs de la phrase.
        # Ex. mots = [a, b, c], n = 2 → ["a b", "b c"].
        groupes = [" ".join(mots[i:i + n]) for i in range(len(mots) - n + 1)]
        if kw in groupes:
            return 100.0
        if not self.flou or len(kw) <= LONGUEUR_EXACTE or not groupes:
            return 0.0
        best = max(fuzz.ratio(kw, g) for g in groupes)
        return best if best >= SEUIL_FLOU else 0.0

    def filtre_b(self, mots: list[str], specialites: list[str]) -> list[Candidat]:
        """Prestations dont un mot-clé (non symptôme) est trouvé dans la phrase, exactement ou en flou.

        Pour chaque prestation on garde son MEILLEUR mot-clé ; score = ressemblance × poids du type.
        """
        presents = set(mots)   # set : test « m in presents » en temps constant
        cands = []
        for p in self.prestations.values():
            best = None
            for kw, typ in p.mots_cles:
                if typ == "symptome":       # principe directeur
                    continue
                ressemblance = self._score_mot_cle(kw, mots)
                s = ressemblance * POIDS[typ]
                nom = kw
                if not s and len(kw.split()) > 1:
                    # correspondance PARTIELLE : un mot important du mot-clé est présent
                    # (« holter » pour « holter tension »). Score bas : ne suffit pas à
                    # identifier, mais fait apparaître l'autre membre d'une paire confondable.
                    # (les noms de spécialistes sont exclus : c'est le rôle du filtre A)
                    if any(m in presents for m in kw.split()
                           if len(m) > 3 and m not in CORPS and m not in GENERIQUES
                           and not _TITRE.search(m)):
                        s, nom = 70 * POIDS[typ], kw + " (partiel)"
                # à score égal, le mot-clé le plus long (le plus précis) l'emporte
                # Comparaison de tuples : Python compare d'abord le score, puis la longueur si égalité.
                if s and (best is None or (s, len(nom)) > (best.score, len(best.mot_cle))):
                    best = Candidat(p.id, s, nom, typ, ressemblance == 100)
            if best:
                # Le patient a nommé le spécialiste ET précisé un motif de cette spécialité
                # (« dermatologue pour de l'acné ») : le motif précis passe devant la
                # consultation générale du spécialiste (+25 points).
                if (p.specialite in specialites and best.type != "specialiste"
                        and not best.mot_cle.endswith("(partiel)")):
                    best.score = min(100.0, best.score + 25)
                cands.append(best)
        # Un mot-clé approché qui CONTIENT un mot-clé trouvé à l'identique n'est qu'un écho de
        # celui-ci : « consultation de médecine générale » est exacte pour MG-01 et approchée
        # (93,75) pour « téléconsultation médecine générale » ; avec le bonus de spécialité, les
        # deux montaient à 100 et la téléconsultation l'emportait (mot-clé plus long).
        # Écho = mot-clé exact de plusieurs mots couvrant au moins 80 % de l'approché (« enfant »,
        # exact, ne fait pas disparaître « certificat sport enfant » approché). Les correspondances
        # partielles restent : elles font apparaître l'autre membre d'une paire confondable.
        exacts = {c.mot_cle for c in cands if c.exact and len(c.mot_cle.split()) >= 2}

        def echo(c: Candidat) -> bool:
            """Vrai si c est un candidat approché qui ne fait que répéter un mot-clé exact plus long."""
            return (not c.exact and not c.mot_cle.endswith("(partiel)")
                    and any(e in c.mot_cle and len(e) >= 0.8 * len(c.mot_cle) for e in exacts))
        return [c for c in cands if not echo(c)]

    # ------------------------------------------------------------ orientation
    def specialite_des_symptomes(self, t_norm: str) -> str | None:
        """Spécialité de l'organe ou de la plainte cités (ORIENTATION_SYMPTOMES), ou None (plainte vague)."""
        for code, rx in ORIENTATION_SYMPTOMES:
            if code in self.defaut and rx.search(t_norm):
                return code
        return None

    def consultation_orientee(self, texte: str, sp: str) -> tuple[str, str]:
        """(identifiant, source) de la consultation proposée dans la spécialité `sp`.

        Le modèle 4 choisit parmi les PREMIÈRES CONSULTATIONS de cette spécialité (« mal à la tête » →
        Consultation migraine ; « mal au genou » → Consultation genou). Jamais un acte (« Soin de carie »,
        « Lavage d'oreille ») : ce serait un diagnostic. Sinon, la consultation par défaut de la spécialité."""
        if self.classifieur is not None:
            for pid, p in self.classifieur.top(texte, 15):
                pr = self.prestations[pid]
                if pr.specialite == sp and pr.type == "première consultation" and p >= 0.05:
                    return pid, f"le modèle 4 ({p:.2f})"
        return self.defaut[sp], "la consultation par défaut"

    # ------------------------------------------------------------ modèle 4 seul
    def _modele_seul(self, texte: str, specs: list[str], symptomes: list[str]) -> ResultatBot:
        """Décision par le modèle 4 SEUL (PRESTATION=seul) : ses probabilités, rien d'autre.

            p1 < seuil du modèle (0,40, choisi sur la validation)   → « Pouvez-vous préciser… ? »
            p1 ≥ SEUIL_SEUL et aucun 2e candidat proche           → identifier
            sinon                                                 → « S'agit-il bien de X ? » ou
                                                                    « Voulez-vous dire A ; ou B ? »
        Les règles de sécurité sont passées AVANT (symptômes → MG ou spécialiste à confirmer)."""
        props = self.classifieur.top(texte, 5)
        pid1, p1 = props[0]
        cands = [Candidat(pid, round(100 * p, 1), "modèle", "acte") for pid, p in props if p >= 0.05]
        raisons = [f"modèle 4 seul : {pid1} ({p1:.2f})"]
        if p1 < self.classifieur.seuil:
            return ResultatBot("clarifier", None, [], round(p1, 2), specs, symptomes, raisons + ["sous le seuil"],
                               "Pouvez-vous me préciser la consultation ou l'examen que vous souhaitez ?")
        # 2e candidat à moins de ECART_CANDIDATS points : le modèle hésite entre deux prestations
        proches = [c for c in cands[1:] if c.score >= 100 * p1 - ECART_CANDIDATS]
        if p1 >= SEUIL_SEUL and not proches:
            return ResultatBot("identifier", pid1, cands, round(p1, 2), specs, symptomes, raisons,
                               f"Très bien : {self.prestations[pid1].nom}.")
        noms = [self.prestations[c.prestation_id].nom for c in [cands[0]] + proches[:2]]
        msg = (f"Voulez-vous dire : {' ; ou '.join(noms)} ?" if len(noms) > 1
               else f"S'agit-il bien de : {noms[0]} ?")
        return ResultatBot("clarifier", None, cands, round(p1, 2), specs, symptomes,
                           raisons + ["confirmation demandée"], msg)

    # ------------------------------------------------------------ décision
    def identifier(self, texte: str) -> ResultatBot:
        """Décision complète du Bot : identifier · clarifier · proposer_MG (voir le schéma en tête)."""
        t_norm = normaliser(texte)
        mots = _sans_outils(texte)
        specs = self.filtre_a(t_norm)                 # spécialités nommées par le patient
        symptomes = [m.group(0) for m in SYMPTOMES.finditer(t_norm)]
        cands = self.filtre_b(mots, specs)

        # Spécialiste nommé sans acte précis de cette spécialité → sa consultation
        for sp in specs:
            if sp in self.defaut and not any(
                    self.prestations[c.prestation_id].specialite == sp and c.type == "acte"
                    for c in cands):
                pid = self.defaut[sp]
                cands = [c for c in cands if c.prestation_id != pid]
                cands.append(Candidat(pid, 100 * POIDS["specialiste"], sp, "specialiste"))
        # Tri : score décroissant, puis mot-clé le plus long d'abord (les « - » inversent l'ordre).
        cands.sort(key=lambda c: (-c.score, -len(c.mot_cle)))

        # ── symptômes seuls → médecine générale (jamais de tri vers un spécialiste)
        # « Explicite » = un acte ou un spécialiste vraiment nommé (score ≥ 88 × 0,9 ≈ 79).
        explicite = [c for c in cands if c.type in ("acte", "specialiste") and c.score >= SEUIL_FLOU * 0.9]
        # ── symptômes d'un organe précis → consultation de cette spécialité (à confirmer par le patient)
        if symptomes and not explicite and self.orienter:
            sp = self.specialite_des_symptomes(t_norm)
            if sp is not None:
                pid, source = self.consultation_orientee(texte, sp)
                nom = self.prestations[pid].nom
                return ResultatBot("proposer_specialiste", pid, [Candidat(pid, 100, f"symptomes → {sp}", "specialiste")],
                                   1.0, specs, symptomes,
                                   [f"symptômes d'un organe de {sp} ; consultation choisie par {source}"],
                                   f"Pour cela, je peux vous proposer : {nom}. Cela vous convient-il ?")
        if symptomes and not explicite:
            return ResultatBot("proposer_MG", PRESTATION_MG, [Candidat(PRESTATION_MG, 100, "symptomes", "acte")],
                               1.0, specs, symptomes,
                               ["symptômes décrits sans acte ni spécialiste nommé"],
                               "Je peux vous proposer une consultation de médecine générale : "
                               "le médecin vous orientera si besoin. Cela vous convient-il ?")
        # ── modèle 4 SEUL : tout le reste de la décision lui revient (ni gazetteer, ni flou, ni paires)
        if self.seul:
            return self._modele_seul(texte, specs, symptomes)
        # ── laboratoire, imagerie, kiné nommés SANS l'acte précis → on demande lequel (exemples)
        generiques = list(specs)
        if ANALYSES_GENERIQUES.search(t_norm) and "LAB" not in generiques:
            generiques.append("LAB")
        for sp in generiques:
            if sp in self.defaut or sp not in EXEMPLES_ACTES:
                continue                     # spécialité avec consultation : traitée plus haut
            # Un acte vraiment nommé, de N'IMPORTE quelle spécialité (« radio dents » → radio dentaire,
            # « prise de sang à dmoicile » malgré la faute) : on le garde, pas de question. Même seuil que
            # « explicite » plus haut ; une correspondance partielle (« examen » seul) reste en dessous.
            if not explicite:
                # Candidats : les 3 premiers actes de la spécialité (ordre du catalogue), pour que
                # « le premier » ou « la glycémie » soient compris à la réponse suivante.
                ex = [pid for pid, pr in self.prestations.items() if pr.specialite == sp][:3]
                return ResultatBot("clarifier", None, [Candidat(pid, 50, sp, "specialiste") for pid in ex],
                                   0.5, generiques, symptomes, [f"{sp} nommé sans acte précis"],
                                   EXEMPLES_ACTES[sp])
        # ── modèle 4 (repli) : aucun acte ni spécialiste nommé (exactement, ou en flou si la recherche
        # floue est active) → le classifieur de prestation propose.
        # Ses probabilités deviennent des scores (0-100) : la suite (paires confondables, candidat proche,
        # seuil d'identification 0,80) est la même que pour la recherche floue.
        if self.classifieur is not None and not explicite:
            props = self.classifieur.top(texte, 5)
            if props[0][1] >= self.classifieur.seuil:
                cands = [Candidat(pid, round(100 * p, 1), "modèle", "acte") for pid, p in props if p >= 0.05]
            # sinon : on garde ce que la correspondance exacte a trouvé (partie du corps, mot générique)
        if not cands:
            # Rien de reconnu (ni mot-clé, ni modèle 4 au-dessus de son seuil) : on demande de préciser.
            # (Un classifieur de SPÉCIALITÉ a été essayé ici puis retiré : seul, il envoyait des symptômes
            # vers un spécialiste. Voir docs/rapport.md, § 7.6.)
            return ResultatBot("clarifier", None, [], 0.0, specs, symptomes,
                               ["aucune prestation reconnue"],
                               "Pouvez-vous me préciser la consultation ou l'examen que vous souhaitez ?")

        # ── confiance
        c1 = cands[0]
        conf, raisons = c1.score / 100, [f"« {c1.mot_cle} » ({c1.type}, score {c1.score:.0f})"]
        # Autres candidats à moins de 15 points du premier : ils pourront figurer dans la clarification.
        proches = [c for c in cands[1:] if c.score >= c1.score - ECART_CANDIDATS]
        partenaires: list[Candidat] = []
        if self.penalite_paires:
            # l'autre membre de la paire est trouvé, même faiblement (ex. correspondance partielle)
            partenaires = [c for c in cands[1:] if frozenset((c1.prestation_id, c.prestation_id)) in self.paires]
            if partenaires:
                conf -= PENALITE_PAIRE_TROUVEE
                raisons.append(f"paire confondable trouvée : {c1.prestation_id} / {partenaires[0].prestation_id}")
            elif any(c1.prestation_id in p for p in self.paires):
                conf -= PENALITE_PAIRE
                raisons.append(f"{c1.prestation_id} appartient à une paire confondable")
        if proches and proches[0].score >= c1.score - 5:
            conf -= PENALITE_PROCHE
            raisons.append(f"autre candidat proche : {proches[0].prestation_id}")
        if HESITATION.search(t_norm):
            conf -= PENALITE_HESITATION
            raisons.append("le patient hésite")
        conf = max(0.0, round(conf, 2))

        # ── modèle 4 (accord) : la recherche a hésité, mais le modèle, indépendamment, met le MÊME
        # candidat en tête, au-dessus de son seuil → on identifie. Jamais quand le partenaire d'une paire
        # confondable est trouvé (ECG / échographie cardiaque) : là, on demande toujours.
        # Ni quand le patient hésite lui-même (« une consultation ou juste la mesure de la vue ? »).
        if (conf < SEUIL_IDENTIFIER and self.accord and self.classifieur is not None and not partenaires
                and c1.mot_cle != "modèle" and not HESITATION.search(t_norm)):
            pid_m, p_m = self.classifieur.top(texte, 1)[0]
            if pid_m == c1.prestation_id and p_m >= self.classifieur.seuil:
                conf = SEUIL_IDENTIFIER
                raisons.append(f"modèle 4 d'accord : {pid_m} ({p_m:.2f})")
        # Le modèle 4 SEUL (repli, aucun mot-clé trouvé) ne réserve jamais directement : il est juste à
        # ~70 % sur des phrases nouvelles. Sa proposition est toujours confirmée (« S'agit-il bien de … ? »).
        if c1.mot_cle == "modèle" and conf >= SEUIL_IDENTIFIER:
            conf = SEUIL_IDENTIFIER - 0.01
            raisons.append("proposition du modèle 4 seul : confirmation demandée")
        if conf >= SEUIL_IDENTIFIER:
            p = self.prestations[c1.prestation_id]
            return ResultatBot("identifier", c1.prestation_id, cands, conf, specs, symptomes, raisons,
                               f"Très bien : {p.nom}.")
        # Options proposées : le 1er, son partenaire de paire, les proches. Le dict indexé par
        # identifiant supprime les doublons en gardant l'ordre ; [:3] → au plus 3 options lues.
        options = list({c.prestation_id: c for c in [c1] + partenaires[:1] + proches}.values())[:3]
        noms = [self.prestations[c.prestation_id].nom for c in options]
        msg = (f"Voulez-vous dire : {' ; ou '.join(noms)} ?" if len(noms) > 1
               else f"S'agit-il bien de : {noms[0]} ?")
        return ResultatBot("clarifier", None, cands, conf, specs, symptomes, raisons, msg)
