"""WP6 — Agent virtuel niveau 2 : un appel complet, de la demande à la confirmation.

À CHAQUE tour, dans cet ordre (le code décide, le LLM comprend) :
    ① script d'urgence (mots-clés)                       → message fixe + transfert, fin
    ② demande explicite d'un humain                     → transfert, fin
    ③ question médicale (règles OU LLM « hors_perimetre ») → refus fixe + transfert, fin
    ④ détecteur de frustration (MLP, étape 6)            → transfert, fin — voir la règle ci-dessous
    ⑤ la phase en cours avance

Premier tour : le Routeur des étapes 4–6 (urgence, frustration, qualification, FAQ, Bot), SANS LLM.
Tours suivants : les RÈGLES d'abord ; après une question FERMÉE, le classifieur de réponses (modèle 3,
reponses.py : oui · non · incertain · autre) ; si rien n'a compris ce que la phase attend, UN appel
LLM (llm.py), sortie JSON ; tout ce qu'il renvoie est revalidé :
    - prestation : acceptée seulement si elle est parmi les candidats du GAZETTEER ;
    - chaque entité doit être ANCRÉE dans la phrase ou attendue à cette phase (un LLM local
      remplissait « nouveau_patient: true » sans que le patient l'ait dit, et prenait « 45 ans »
      pour un nom) : nom dont tous les mots sont dans la phrase, âge et téléphone dont les chiffres
      y sont, oui / non seulement après une question fermée, les autres champs seulement s'ils
      étaient demandés ou si les règles trouvent la même valeur ;
    - téléphone (8 chiffres), âge (0–110), nom : règles ;
    - « reponse » du LLM : passée par la garde médicale (garde.py), sinon jetée ;
    - dates, médecins, questions de sécurité, récapitulatif, consignes : TOUJOURS des gabarits
      (agenda SQLite, catalogue) — jamais du texte du LLM.

Phases (nouveau rendez-vous) :
    prestation   le Bot a hésité : le patient précise (LLM limité aux candidats du gazetteer)
    confirmer_mg le Bot propose une consultation à partir des symptômes (Etat.proposition) :
                 organe précis → consultation de cette spécialité (« mal aux dents » → dentaire) ;
                 plainte vague → médecine générale. oui → la proposition ; non à un spécialiste →
                 on propose la médecine générale ; non à la médecine générale → « laquelle ? »
    infos        nom → téléphone → âge → déjà venu ? → prise en charge (plusieurs à la fois possible)
    dossier      nom + téléphone connus du fichier patients : « S'agit-il bien de ce patient ? »
                 oui → âge et « déjà venu » repris de la fiche (questions sautées) ; non → on continue
    securite     4 questions FIXES avant certains actes ; toute réponse « oui » → humain
    creneau      3 créneaux de l'agenda ; le patient choisit (ou en demande d'autres)
    confirmation récapitulatif → « oui » → réservation SQLite → consignes de préparation
Rendez-vous existant : rdv_tel (numéro) → [rdv_choix si plusieurs rendez-vous à ce numéro] →
rdv_action (reporter / annuler ; question sautée si le patient l'a déjà dit) → creneau / confirmation.

Frustration pendant le dialogue. Le détecteur v2 a été entraîné sur des PREMIÈRES phrases ; sur
des réponses de dialogue il se trompe souvent (« non » 0,79 ; « la deuxième » 0,93 ; « euh »,
« Adam Jaziri » : mesuré sur 26 réponses, 7 fausses alertes). Règles, après le 1er tour :
    - le LEXIQUE de frustration (précision 0,88 à l'étape 6, aucune fausse alerte sur ces 26
      réponses) transfère tout de suite (« vous ne comprenez rien », « je raccroche ») ;
    - le MLP doit alerter sur DEUX tours de suite où le patient n'a pas répondu à la question ;
      un tour où il répond (information extraite) remet le compte à zéro.
Une demande d'humain transfère toujours, au premier mot.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from .agenda import Agenda, Creneau
from .bot import PRESTATION_MG, Bot
from .escalade import FicheTransfert, fiche
from .faq import objet_question, type_question
from .garde import MSG_HORS_PERIMETRE, contient_avis_medical
from .journal import Journal
from .langue import MSG_FRANCAIS, MSG_TRANSFERT_LANGUE, est_dialecte
from .llm import _MOTS_COURANTS, _ORDINAUX, LLMRegles, ResultatLLM, creer_llm
from .medecins import MedecinDemande, sans_medecin, trouver_medecin
from .qualification import qualifier
from .frustration import regle_frustration
from .reponses import comprendre_reponse
from .routage import MSG_FRUSTRATION, Routeur
from .texte import chiffres_dictes, normaliser
from .urgence import detecter_urgence

ROOT = Path(__file__).resolve().parents[2]
CATALOGUE = ROOT / "data" / "catalogue" / "catalogue.csv"

# Le téléphone juste après le nom : nom + numéro suffisent pour retrouver la fiche du patient
# (fichier patients) AVANT de poser les questions dont elle contient déjà la réponse (âge, déjà venu).
CHAMPS = ["nom", "telephone", "age", "nouveau_patient", "prise_en_charge"]
QUESTIONS = {
    "nom": "Quel est le nom et le prénom du patient ?",
    "age": "Quel âge a le patient ?",
    "telephone": "Quel est votre numéro de téléphone ?",
    "nouveau_patient": "Le patient est-il déjà venu à la clinique ?",
    "prise_en_charge": "Comment sera pris en charge le rendez-vous : CNAM, assurance privée, ou sans prise en charge ?",
}
REDEMANDES = {
    # Deux par deux : « vingt-deux » est plus long et plus distinct à l'oreille de Whisper que « huit »
    # (entendu « oui »), « sept » ou « six » (entendus « c'est »).
    "telephone": ("Je n'ai pas compris le numéro. Pouvez-vous redonner les huit chiffres deux par deux, "
                  "par exemple : vingt-deux, trente-trois, quarante-quatre, cinquante-cinq ?"),
    "age": "Je n'ai pas compris l'âge. Quel âge a le patient, en années ?",
}


def _redemande_telephone(texte: str) -> str | None:
    """Numéro au mauvais nombre de chiffres (« 7-7-4-4-3-2-2 » = 7) : dit combien de chiffres ont été
    entendus et les relit, pour que le patient voie lequel manque. None si aucun chiffre (message général)."""
    chiffres = re.sub(r"\D", "", texte or "")
    # Indicatif tunisien dit en entier (216 + 8 chiffres) : géré ailleurs ; ici seulement un compte faux.
    if not chiffres or len(chiffres) == 8 or len(chiffres) > 12:
        return None
    lus = " ".join(chiffres)                    # relu chiffre par chiffre : « 7 7 4 4 3 2 2 »
    return (f"J'ai entendu {len(chiffres)} chiffre{'s' if len(chiffres) > 1 else ''} : {lus}. "
            "Il en faut huit. Pouvez-vous redonner le numéro complet ?")


QUESTIONS_SECURITE = [
    ("grossesse", "Avant cet examen, quelques questions fixes. Êtes-vous enceinte, ou pourriez-vous l'être ?"),
    ("stimulateur", "Portez-vous un stimulateur cardiaque ou un autre appareil implanté ?"),
    ("allergie", "Avez-vous une allergie connue, par exemple à un produit de contraste ?"),
    ("anticoagulant", "Prenez-vous un traitement anticoagulant ?"),
]
MSG_SECURITE_DOUTE = ("Merci. Dans le doute, un membre de l'équipe doit vérifier ce point avec vous "
                      "avant de fixer le rendez-vous. Je vous transfère.")
# Phases où l'agent vient de poser une question fermée (oui / non) : le modèle 3 y est consulté.
# « creneau » : seul un « non » du modèle y sert (« aucun ne m'arrange » → autres dates).
PHASES_FERMEES = ("confirmer_mg", "securite", "confirmation", "annulation", "dossier", "creneau")
MSG_SECURITE_OUI = ("Merci. Pour cet examen, un membre de l'équipe doit vérifier ce point avec vous "
                    "avant de fixer le rendez-vous. Je vous transfère.")
MSG_HUMAIN = "Très bien, je vous mets en relation avec un membre de l'équipe."
MSG_ECHEC = ("Je n'arrive pas à bien comprendre. Je vous mets en relation avec un membre de "
             "l'équipe.")
MSG_FIN = "Merci de votre appel, au revoir."
_DEMANDE_HUMAIN = re.compile(r"\b(?:parler a (?:un|une|quelqu un)|un humain|une personne|un vrai|"
                             r"une vraie|standardiste|secretaire|operateur|operatrice|conseiller\w*|"
                             r"n7eb nahki m3a 3abd|nahki m3a insen|bnadem)\b")
MAX_ESSAIS = 2
# « attendez, je cherche sa carte » : le lexique de l'étape 6 (attend…) y voit de l'impatience. Pendant
# le dialogue, un « attendez / un instant » POLI en début de phrase est retiré avant le contrôle ;
# « j'attends depuis 20 minutes » et « attendez, vous ne comprenez pas » restent détectés.
_ATTENTE_POLIE = re.compile(r"^\s*(?:(?:attendez|attends|attendez moi|un instant|une seconde|un moment|"
                            r"s'il vous plait|svp|euh)[\s,.!]*)+", re.IGNORECASE)


def _sans_attente_polie(texte: str) -> str:
    """La phrase sans son « attendez / un instant » poli du début (voir _ATTENTE_POLIE)."""
    return _ATTENTE_POLIE.sub("", texte or "")              # questions reposées avant de passer la main


# Accusé de réception en tête d'un message (« Très bien : IRM du genou. », « Merci. ») : une phrase
# entière qui commence par l'un de ces mots, retirée quand la question est reposée.
_SANS_ACCUSE = re.compile(r"^(?:(?:Très bien|D'accord|Merci|Pas de souci)[^.?]*\.\s*)+")


@dataclass
class Tour:
    """Réponse de l'agent pour un tour : message lu, action, transfert / fin, détails pour le journal."""
    message: str
    action: str             # question · confirmer · transferer_humain · script_urgence · fin · repondre_FAQ
    transfert: bool = False
    fin: bool = False
    details: dict = field(default_factory=dict)


@dataclass
class Etat:
    """Mémoire du dialogue pendant un appel : phase en cours, prestation, dossier patient, créneaux…"""
    phase: str = "accueil"
    branche: str | None = None
    prestation_id: str | None = None
    candidats: list[str] = field(default_factory=list)
    patient: dict = field(default_factory=dict)
    champ_attendu: str | None = None
    securite_idx: int = 0
    creneaux: list[Creneau] = field(default_factory=list)
    creneau: Creneau | None = None
    rdv_existant: object = None
    rdvs_trouves: list = field(default_factory=list)   # tous les rendez-vous à venir de ce numéro
    action_voulue: str | None = None   # « annuler » / « reporter » déjà dit par le patient
    fiche_patient: object = None       # fiche du fichier patients proposée au patient (agenda.Patient)
    fiche_verifiee: bool = False       # la recherche de fiche n'est faite qu'une fois par appel
    sujet: str | None = None           # objet de la conversation (« examen sang ») pour la FAQ
    derniere_question: str = ""        # dernière question posée, reposée après une réponse de la FAQ
    rdv: object = None
    essais: dict = field(default_factory=dict)
    clarifications: int = 0
    option_unique: str | None = None   # « S'agit-il bien de : X ? » → X
    proposition: str = PRESTATION_MG   # consultation proposée à partir des symptômes (phase confirmer_mg)
    medecin: MedecinDemande | None = None   # médecin demandé par son nom (choix du patient)
    alertes_mlp: int = 0           # tours CONSÉCUTIFS sans réponse signalés par le MLP
    termine: bool = False


class Agent:
    """Ressources PARTAGÉES par tous les appels : routeur, Bot, LLM, agenda, catalogue."""

    def __init__(self, routeur: Routeur | None = None, llm=None, agenda: Agenda | None = None,
                 journaux: Path | None = None, reponses="auto"):
        """journaux : dossier des journaux anonymisés (journal.py) ; None = rien sur le disque
        (tests, évaluations). Le démonstrateur passe journal.DOSSIER.
        reponses (modèle 3) : "auto" charge le classifieur de réponses s'il existe, sauf si
        REPONSES=regles dans le .env ; None = règles seules ; ou tout classifieur texte → (classe, proba)."""
        self.journaux = journaux
        if reponses == "auto":
            from .config import lire
            from .reponses import FICHIER_MODELE as MODELE_REP, ClassifieurReponses
            reponses = (ClassifieurReponses() if MODELE_REP.exists() and lire("REPONSES", "modele") != "regles"
                        else None)
        self.reponses = reponses
        self.routeur = routeur or Routeur()
        self.bot: Bot = self.routeur.bot
        self.llm = llm or creer_llm()
        self.agenda = agenda or Agenda()
        # set_index("id") : on accède ensuite à une prestation par catalogue.loc["MG-01", "colonne"].
        self.catalogue = pd.read_csv(CATALOGUE).set_index("id")

    # Le type entre guillemets ("Conversation") : la classe est définie plus bas dans le fichier.
    def conversation(self) -> "Conversation":
        """Démarre un nouvel appel (état vide) qui utilise les ressources de cet agent."""
        return Conversation(self)

    def prechauffer(self) -> None:
        """Charge les modèles AVANT le 1er appel (sinon le 1er tour prend ~9 s : embeddings,
        détecteur de frustration, classifieur ; et jusqu'à 90 s pour un LLM local)."""
        self.routeur.router("Bonjour, je voudrais un rendez-vous")
        self.bot.identifier("Je voudrais un rendez-vous")
        if self.reponses is not None:
            self.reponses("oui")                       # modèle 3 : chargé avant le 1er appel
        if self.llm.nom != "regles":
            self.llm.extraire({"phase": "infos", "champ_attendu": "age", "texte": "quarante ans",
                               "connu": {}, "prestation": None, "candidats": [], "creneaux_proposes": []})


class Conversation:
    """Un appel en cours : l'état du dialogue et la logique tour par tour."""

    def __init__(self, agent: Agent):
        """Un nouvel appel : état vide, journaux vides ; les modèles et l'agenda viennent de l'agent."""
        self.a = agent                                # accès aux ressources partagées
        self.e = Etat()
        self.journal: list[dict] = []                 # mémoire de l'appel (en clair, jamais écrite)
        self.journal_anonyme = Journal(agent.journaux)  # ce qui est écrit sur le disque
        self.fiche: FicheTransfert | None = None       # pour l'opérateur, si transfert
        self.appels_llm = 0

    # ------------------------------------------------------------------ tour
    def tour(self, texte: str) -> Tour:
        """Traite UNE phrase du patient et renvoie la réponse ; journalise ; prépare la fiche si transfert."""
        texte = (texte or "").strip()
        if self.e.termine:
            return Tour(MSG_FIN, "fin", fin=True)
        if self.e.champ_attendu == "telephone":
            # Numéro dicté en lettres (« huit huit, sept sept… », « quatre-vingt-huit… ») → chiffres,
            # AVANT l'analyse et le journal (qui masque alors le numéro comme les autres).
            texte = chiffres_dictes(texte)
        if (est_dialecte(texte) and not detecter_urgence(texte).urgence
                and qualifier(texte).branche != "autre"):
            # FRANÇAIS SEULEMENT (décision du projet). Restent reconnues dans toutes les langues, et
            # traitées avant : l'URGENCE (190) et la QUESTION MÉDICALE (transfert immédiat).
            t = self._hors_langue()
        elif self.e.phase == "accueil":
            t = self._accueil(texte)
        else:
            t = self._dialogue(texte)
        if t.transfert or t.fin:
            self.e.termine = True
        if t.action in ("question", "confirmer"):
            # Reposée après une réponse de la FAQ, sans son accusé de réception du début
            # (« Très bien : Glycémie à jeun. Quel est le nom… ? » → « Quel est le nom… ? »).
            self.e.derniere_question = _SANS_ACCUSE.sub("", t.message)
        # **t.details « étale » le dict des détails dans la ligne du journal.
        self.journal.append({"patient": texte, "agent": t.message, "action": t.action,
                             "phase": self.e.phase, **t.details})
        noms = [self.e.patient["nom"]] if self.e.patient.get("nom") else []
        self.journal_anonyme.tour(len(self.journal), texte, t.message, t.action, self.e.phase, t.details, noms)
        if t.transfert:
            pid = self.e.prestation_id
            self.fiche = fiche(t.details.get("raison"), pid,
                               self.a.catalogue.loc[pid, "prestation"] if pid else None,
                               self.e.patient, texte, len(self.journal))
        if self.e.termine:
            self.terminer()
        return t

    def _hors_langue(self) -> Tour:
        """Dialecte ou arabe : on demande de reformuler en français ; la 2e fois, un humain prend le relais."""
        n = self.e.essais.get("langue", 0) + 1
        self.e.essais["langue"] = n
        if n >= 2:
            return Tour(MSG_TRANSFERT_LANGUE, "transferer_humain", True, True, {"raison": "langue"})
        return Tour(MSG_FRANCAIS, "question", details={"raison_relance": "langue"})

    def transferer(self, raison: str, message: str, details: dict | None = None) -> Tour:
        """Transfert décidé HORS de l'agent (ex. audio inexploitable, appel.py)."""
        t = Tour(message, "transferer_humain", True, True, (details or {}) | {"raison": raison})
        self.e.termine = True
        self.journal.append({"patient": "", "agent": message, "action": t.action, "phase": self.e.phase,
                             **t.details})
        self.journal_anonyme.tour(len(self.journal), "", message, t.action, self.e.phase, t.details,
                                  [self.e.patient["nom"]] if self.e.patient.get("nom") else [])
        self.fiche = fiche(raison, self.e.prestation_id, None, self.e.patient, "", len(self.journal))
        self.terminer()
        return t

    @property
    def issue(self) -> str:
        """Comment l'appel s'est terminé : transfert · rdv · reporte · annule · fin · inacheve."""
        if self.fiche:
            return "transfert"
        if self.e.rdv is not None:
            return "reporte" if self.e.branche == "rdv_existant" else "rdv"
        if self.journal and "annule" in self.journal[-1]:
            return "annule"
        return "fin" if self.e.termine else "inacheve"

    def terminer(self) -> None:
        """Ligne de fin du journal anonymisé (une seule fois ; aussi si le patient raccroche)."""
        # getattr(obj, nom, défaut) : False tant que l'attribut n'a jamais été créé.
        if getattr(self, "_fin_ecrite", False):
            return
        self._fin_ecrite = True
        self.journal_anonyme.fin(self.issue, self.e.prestation_id, self.e.patient,
                                 self.fiche.categorie if self.fiche else None, len(self.journal), self.appels_llm)

    # ------------------------------------------------------------------ 1er tour : routeur, sans LLM
    def _accueil(self, texte: str) -> Tour:
        """Premier tour : le Routeur décide (urgence, frustration, FAQ, RDV existant, Bot), sans LLM."""
        d = self.a.routeur.router(texte, self.e.sujet)
        # L'objet de cette phrase (« examen sang ») devient le sujet de la conversation : une question
        # suivante sans objet (« prix ») sera cherchée dans la FAQ avec lui.
        if objet_question(texte):
            self.e.sujet = objet_question(texte)
        det = {"etape": d.etape, "routeur": d.action}
        if d.action == "script_urgence":
            return Tour(d.message, "script_urgence", True, True, det | {"raison": "urgence"})
        if d.action == "transferer_humain":
            raison = {"frustration": "frustration"}.get(d.etape, "hors_perimetre")   # « autre », FAQ sans réponse
            return Tour(d.message, "transferer_humain", True, True, det | {"raison": raison})
        if d.action in ("repondre_FAQ", "question_fermee"):
            suite = " Puis-je faire autre chose pour vous ?" if d.action == "repondre_FAQ" else ""
            return Tour(d.message + suite, d.action, details=det)
        if d.action == "vers_agent":                       # rendez-vous existant
            self.e.branche, self.e.phase = "rdv_existant", "rdv_tel"
            # « je voudrais annuler mon rendez-vous » : on ne reposera pas « reporter ou annuler ? »
            self.e.action_voulue = LLMRegles().extraire({"texte": texte}).donnees["entites"]["action_rdv"]
            self.e.champ_attendu = "telephone"
            return Tour("D'accord. Pour retrouver votre rendez-vous, quel est votre numéro de téléphone ?",
                        "question", details=det)
        self.e.branche = "nouveau_rdv"
        med = trouver_medecin(texte)
        if med is not None:
            return self._accueil_medecin(texte, med, det | {"medecin_demande": med.id})
        b = self.a.bot.identifier(texte)
        if d.action == "identifier":
            return self._prestation_choisie(b.prestation_id, prefixe=b.message, det=det)
        if d.action in ("proposer_MG", "proposer_specialiste"):
            return self._proposer(b, det)
        # clarifier : le Bot hésite → on garde ses candidats pour le LLM
        self.e.phase, self.e.candidats = "prestation", b.top[:3]
        # Le Bot n'a proposé qu'UNE option (« S'agit-il bien de : X ? ») : un simple « oui » choisira X.
        self.e.option_unique = b.top[0] if b.message.startswith("S'agit-il") and b.top else None
        self.e.clarifications += 1
        return Tour(b.message, "question", details=det | {"candidats": self.e.candidats})

    def _accueil_medecin(self, texte: str, med: MedecinDemande, det: dict) -> Tour:
        """« Une consultation avec le Dr Ben Ali » : le nom du médecin est retiré avant le Bot (sa
        recherche floue y trouvait des prestations : « Mme Emel » → « Consultation mémoire »)."""
        b = self.a.bot.identifier(sans_medecin(texte, med))
        # Petite fonction locale : identifiant de prestation → code de sa spécialité.
        spec = lambda pid: self.a.catalogue.loc[pid, "specialite_code"]   # noqa: E731
        if b.action == "identifier" and spec(b.prestation_id) != med.specialite:
            # un acte précis d'une autre spécialité : l'acte demandé prime, ce médecin ne le fait pas
            nom = self.a.catalogue.loc[b.prestation_id, "prestation"]
            return self._prestation_choisie(
                b.prestation_id, det=det | {"medecin_ignore": med.id},
                prefixe=f"{med.nom} ne réalise pas cette prestation. Très bien : {nom}, avec un autre médecin.")
        self.e.medecin = med
        pid = b.prestation_id if b.action == "identifier" else self._consultation_de(med)
        if pid is None:                                  # kinésithérapeute : quelle séance ?
            self.e.phase, self.e.candidats = "prestation", []
            self.e.clarifications += 1
            return Tour(f"Très bien, avec {med.nom}. Pour quel soin ou quel examen ?", "question", details=det)
        nom = self.a.catalogue.loc[pid, "prestation"]
        return self._prestation_choisie(pid, prefixe=f"Très bien : {nom}, avec {med.nom}.", det=det)

    def _consultation_de(self, med: MedecinDemande) -> str | None:
        """La consultation par défaut du médecin : celle de sa profession si elle est précisée
        (« Mme Emna Exemple-Brahmi (psychologue) » → consultation psychologique, pas psychiatrique)."""
        # Le premier mot entre parenthèses dans le nom du médecin = son métier (« (psychologue) »).
        metier = re.search(r"\((\w+)", med.nom)
        if metier:
            # 8 premières lettres : « psycholo » se retrouve dans « consultation psychologique ».
            racine = normaliser(metier.group(1))[:8]
            c = self.a.catalogue
            for pid, r in c[c.specialite_code == med.specialite].iterrows():
                if racine in normaliser(r.prestation):
                    return pid
        return self.a.bot.defaut.get(med.specialite)

    def _medecin_voulu(self) -> str | None:
        """Identifiant du médecin demandé par le patient, s'il exerce la spécialité de la prestation."""
        m = self.e.medecin
        return m.id if m is not None and m.specialite == self._specialite() else None

    # ------------------------------------------------------------------ tours suivants : 1 appel LLM
    def _dialogue(self, texte: str) -> Tour:
        """Tours suivants : contrôles de sécurité ①–④, compréhension (règles puis LLM), puis la phase avance."""
        u = detecter_urgence(texte)
        if u.urgence:
            return Tour(u.message, "script_urgence", True, True, {"groupes": u.groupes, "raison": "urgence"})
        if _DEMANDE_HUMAIN.search(normaliser(texte)):
            return Tour(MSG_HUMAIN, "transferer_humain", True, True, {"raison": "demande"})
        if qualifier(texte).branche == "autre":           # question médicale, résultats… (règles)
            return Tour(MSG_HORS_PERIMETRE, "transferer_humain", True, True, {"raison": "hors_perimetre"})

        r = self._comprendre(texte)
        d = r.donnees
        # On ne garde que les entités effectivement trouvées (valeur non None).
        ent = {k: v for k, v in (d.get("entites") or {}).items() if v is not None}
        # pop : lit ET retire la clé interne "_rejetees" (elle ne doit pas rester dans les données).
        rejetees = d.pop("_rejetees", {})
        det = {"llm": r.moteur, "appel_api": r.appel_api, "cache": r.cache, "entites": ent,
               "entites_rejetees": rejetees, "latence_llm_ms": round(r.latence_ms),
               "sentiment": d.get("sentiment"), "llm_prestation": d.get("prestation_id"),
               "jetons": (r.jetons_entree, r.jetons_sortie), "erreur_llm": r.erreur}
        if d.get("hors_perimetre"):
            return Tour(MSG_HORS_PERIMETRE, "transferer_humain", True, True, det | {"raison": "hors_perimetre_llm"})

        # Le patient a-t-il répondu quelque chose d'utile ? (sert à remettre à zéro les alertes du MLP)
        repondu = bool(ent) or bool(d.get("prestation_id")) or bool(d.get("incertain"))
        if regle_frustration(_sans_attente_polie(texte)):
            return Tour(MSG_FRUSTRATION, "transferer_humain", True, True, det | {"raison": "frustration_lexique"})
        if self.a.routeur.frustration is not None:
            frustre, p = self.a.routeur.frustration(texte)
            det["proba_frustration"] = round(float(p), 3)
            # +1 si le MLP alerte ET que le patient n'a rien répondu d'utile ; sinon retour à 0.
            self.e.alertes_mlp = self.e.alertes_mlp + 1 if frustre and not repondu else 0
            if self.e.alertes_mlp >= 2:
                return Tour(MSG_FRUSTRATION, "transferer_humain", True, True, det | {"raison": "frustration"})

        # toute information valide est gardée, quelle que soit la phase (« Yasmine, 4 ans, 98 765 432 »
        # dit pendant que le Bot demande encore la prestation ne doit pas être redemandé)
        det["erreurs_validation"] = self._fusionner(ent)
        if d.get("reponse_fermee"):
            det["reponse_fermee"] = d["reponse_fermee"]
        if d.get("incertain"):                         # « je ne sais pas » à une question fermée
            return self._incertain(det)
        # Question d'information au milieu du dialogue (« c'est combien ? » après « De quelle analyse… ? ») :
        # la FAQ répond, puis la question en attente est reposée (la phase ne change pas).
        if type_question(texte) is not None and not self._compris(texte, d):
            t_faq = self._faq_en_cours(texte, det)
            if t_faq is not None:
                return t_faq
        accuse = self._accuse(d.get("reponse", ""), det)
        # Aiguillage par NOM : phase « infos » → méthode self._phase_infos, « creneau » → _phase_creneau…
        # getattr(self, "nom") renvoie la méthode, que l'on appelle aussitôt avec (texte, ent, d, det).
        t = getattr(self, f"_phase_{self.e.phase}")(texte, ent, d, det)
        # La phrase libre du LLM n'est JAMAIS lue au patient : un petit modèle local a dit « un
        # examen sera effectué chez vous » (faux) sans avis médical, donc sans être arrêté par la garde.
        # Elle reste produite (sortie JSON demandée) et journalisée ; seuls les gabarits sont lus.
        if accuse:
            det["reponse_llm_non_lue"] = accuse
        return t

    def _comprendre(self, texte: str) -> ResultatLLM:
        """Règles D'ABORD ; le LLM seulement si elles n'ont pas compris ce que la phase attend.

        Cahier des charges : « règles et recherche floue d'abord, LLM en secours ». Mesuré avec
        llama3 (8B, local) utilisé à chaque tour : 12/22 appels réussis contre 21/22 aux règles
        seules (numéro recopié avec un chiffre de trop, « annuler » pris pour une question
        médicale, champs déjà connus recopiés), 6 s par appel. Quand il est appelé, ses entités ne
        COMPLÈTENT que ce que les règles n'ont pas trouvé (après ancrage).
        """
        entree = self._entree_llm(texte)
        regles = LLMRegles().extraire(entree)
        self._reponse_fermee(texte, regles.donnees)
        if self.a.llm.nom == "regles" or self._compris(texte, regles.donnees):
            return regles
        r = self.a.llm.extraire(entree)
        self.appels_llm += int(r.appel_api)          # True → 1 : on ne compte que les vrais appels
        if r.moteur == "regles":                        # le LLM a échoué : repli déjà fait
            return r
        d = r.donnees
        ent_llm = {k: v for k, v in (d.get("entites") or {}).items() if v is not None}
        ent_llm, rejetees = self._ancrer(texte, ent_llm)
        ent = {k: v for k, v in regles.donnees["entites"].items() if v is not None}
        for k, v in ent_llm.items():
            ent.setdefault(k, v)                        # les règles passent avant
        d["entites"] = ent
        # La prestation des règles d'abord ; celle du LLM seulement si les règles n'en ont pas trouvé.
        d["prestation_id"] = regles.donnees["prestation_id"] or d.get("prestation_id")
        d["_rejetees"] = rejetees
        return r

    def _faq_en_cours(self, texte: str, det: dict) -> Tour | None:
        """Réponse de la FAQ à une question posée pendant le dialogue, suivie de la question en attente.

        L'objet manquant (« prix » seul) est pris dans la conversation : la prestation choisie, sinon le
        sujet de la première phrase (« examen sang »). None si la FAQ n'a pas de fiche assez proche."""
        # Prestation choisie : son nom ET sa spécialité (« Glycémie à jeun Laboratoire d'analyses ») ; seul,
        # « glycémie à jeun » ramenait la fiche « faut-il être à jeun ? » au lieu du tarif des analyses.
        if self.e.prestation_id:
            p = self.a.catalogue.loc[self.e.prestation_id]
            ctx = f"{p.prestation} {p.specialite}"
        else:
            ctx = self.e.sujet
        r = self.a.routeur.faq.repondre(texte, ctx,
                                        self.a.routeur.consultation_citee(texte, self.e.prestation_id))
        if r.fiche is None:
            return None
        suite = f" Pour revenir à votre demande : {self.e.derniere_question}" if self.e.derniere_question else ""
        return Tour(r.message + suite, "repondre_FAQ", details=det | {"faq": r.fiche.id, "score_faq": round(r.score, 3)})

    def _reponse_fermee(self, texte: str, d: dict) -> None:
        """Après une question fermée : décision hybride règles + modèle 3 (reponses.comprendre_reponse),
        écrite dans d["entites"]["oui_non"] (ou d["incertain"]). Deux garde-fous selon la CONSÉQUENCE :
        aux questions de sécurité, un « non » du modèle seul ne suffit pas (il ferait réserver un
        examen à risque) ; pour une annulation (irréversible), un « oui » du modèle seul non plus."""
        ph, champ = self.e.phase, self.e.champ_attendu
        if ph not in PHASES_FERMEES and not (ph == "infos" and champ == "nouveau_patient"):
            return
        if ph in ("creneau", "confirmation") and preference_creneau(texte, self.a.agenda.maintenant()):
            return                                    # « plutôt mardi à 10 h » : traité par la phase
        ent = d["entites"]
        classe = proba = None
        if self.a.reponses is not None:
            classe, proba = self.a.reponses(texte)
        # Sans modèle (REPONSES=regles), seuil 1,0 : comprendre_reponse ne retient alors que les règles.
        seuil = getattr(self.a.reponses, "seuil", 1.0)
        rep, qui = comprendre_reponse(ent["oui_non"], classe, proba, seuil)
        # Garde-fous : « non » du modèle seul aux questions de sécurité, « oui » du modèle seul pour annuler → refusés.
        if qui == "modele" and ((ph == "securite" and rep == "non") or (ph == "annulation" and rep == "oui")):
            rep, qui = None, "garde_fou"
        if ph == "creneau" and qui == "modele" and rep != "non":
            rep, qui = ent["oui_non"], "regles"      # aux créneaux, le modèle ne sert qu'à « non »
        d["reponse_fermee"] = {"classe": classe, "proba": None if proba is None else round(proba, 3),
                               "decision": rep, "source": qui}
        ent["oui_non"] = rep if rep in ("oui", "non") else None   # « incertain » n'est pas un oui / non
        d["incertain"] = rep == "incertain"                         # lu par _dialogue → _incertain
        if champ == "nouveau_patient" and ph == "infos":
            # « première fois » / « déjà venu » (mots-clés) gardent la priorité ; sinon le oui / non retenu.
            mots = LLMRegles().extraire({"texte": texte}).donnees["entites"]["nouveau_patient"]
            # « Êtes-vous déjà venu ? » → « non » = nouveau patient (True) ; « oui » = déjà venu (False).
            ent["nouveau_patient"] = mots if mots is not None else (
                None if ent["oui_non"] is None else ent["oui_non"] == "non")

    def _incertain(self, det: dict) -> Tour:
        """Le patient ne sait pas répondre à la question fermée : on choisit toujours le sens prudent."""
        ph, det = self.e.phase, det | {"incertain": True}
        if ph == "securite":                          # doute sur une contre-indication → humain
            cle = QUESTIONS_SECURITE[self.e.securite_idx][0]
            return Tour(MSG_SECURITE_DOUTE, "transferer_humain", True, True, det | {"raison": f"securite_doute_{cle}"})
        if ph == "dossier":                           # pas sûr que ce soit lui : on ne rattache pas la fiche
            self.e.phase, self.e.fiche_patient = "infos", None
            return self._prochaine_question("D'accord, je prends vos informations.", det)
        if ph == "infos":                             # « déjà venu ? » → je ne sais pas : première visite
            self.e.patient["nouveau_patient"] = True
            return self._prochaine_question("Pas de souci, je l'indique comme une première visite.", det)
        # Dict de lambdas : seule la question de la phase en cours est construite (les autres pourraient
        # échouer, ex. rdv_existant vaut None hors annulation). .get(ph) → None si la phase n'y est pas.
        question = {
            "confirmation": lambda: self._recapitulatif(),
            "annulation": lambda: f"Souhaitez-vous annuler votre rendez-vous {self.e.rdv_existant.lisible()} ?",
            "confirmer_mg": lambda: self._question_proposition(),
        }.get(ph)
        if question is None:                          # creneau : on repose la question de la phase
            return self._reposer(ph, "Lequel préférez-vous : le premier, le deuxième ou le troisième ? "
                                 "Vous pouvez aussi demander d'autres dates.", det)
        return self._reposer(ph, f"Je comprends. Pour continuer, j'ai besoin d'un oui ou d'un non. {question()}", det)

    def _compris(self, texte: str, d: dict) -> bool:
        """Les règles (et le modèle 3) ont-ils trouvé ce que la phase attend ?"""
        ent, ph = d["entites"], self.e.phase
        if d.get("incertain"):
            return True
        if ph == "prestation":
            if self.e.option_unique and ent["oui_non"] == "oui":
                return True
            return bool(d["prestation_id"]) or self.a.bot.identifier(texte).action == "identifier"
        if ph == "annulation":
            return ent["oui_non"] is not None or ent["action_rdv"] is not None
        if ph == "confirmer_mg":          # oui / non, ou une prestation nommée à la place
            return ent["oui_non"] is not None or self.a.bot.identifier(texte).action == "identifier"
        if ph in ("securite", "confirmation", "dossier"):
            return ent["oui_non"] is not None
        if ph in ("creneau", "confirmation") and preference_creneau(texte, self.a.agenda.maintenant()):
            return True
        if ph == "creneau":
            return ent["choix_creneau"] is not None or ent["oui_non"] == "non" or ent["action_rdv"] == "reporter"
        if ph == "rdv_action":
            return ent["action_rdv"] is not None
        if ph == "rdv_choix":          # le choix est lu par _choisir_rdv (dates et noms de l'agenda), sans LLM
            return True
        return ent.get(self.e.champ_attendu) is not None   # infos, rdv_tel

    def _entree_llm(self, texte: str) -> dict:
        """Le contexte envoyé au LLM (et aux règles) : phase, question posée, déjà connu, candidats, créneaux."""
        e = self.e
        cat = self.a.catalogue
        entree = {
            "phase": e.phase,
            "champ_attendu": e.champ_attendu,
            "texte": texte,
            "connu": {k: v for k, v in e.patient.items() if v is not None},
            "prestation": cat.loc[e.prestation_id, "prestation"] if e.prestation_id else None,
            "candidats": [{"id": c, "nom": cat.loc[c, "prestation"]} for c in e.candidats],
            "creneaux_proposes": [c.lisible() for c in e.creneaux],
        }
        self._entree = entree
        return entree

    def _ancrer(self, texte: str, ent: dict) -> tuple[dict, dict]:
        """Garde les entités du LLM ancrées dans la phrase ou attendues ; renvoie (gardées, rejetées)."""
        regles = LLMRegles().extraire(self._entree).donnees["entites"]
        mots = set(normaliser(texte).split())    # mots réellement prononcés
        nombres = re.findall(r"\d+", texte)       # nombres prononcés (« 45 », « 22 »)
        chiffres = re.sub(r"\D", "", texte)       # tous les chiffres collés (pour le téléphone)
        champ, phase = self.e.champ_attendu, self.e.phase
        garde, rejet = {}, {}
        for k, v in ent.items():
            if k == "nom":
                m = normaliser(str(v)).split()
                bon = bool(m) and all(w in mots and w not in _MOTS_COURANTS for w in m)
            elif k == "age":
                bon = str(v) in nombres
            elif k == "telephone":
                tel = re.sub(r"\D", "", str(v))
                # Les 8 derniers chiffres (sans indicatif 216) doivent apparaître tels quels dans la phrase.
                bon = len(tel) >= 8 and tel[-8:] in chiffres
            elif k == "choix_creneau":
                bon = phase == "creneau"
            elif k == "oui_non":
                bon = (phase in ("confirmer_mg", "securite", "confirmation", "annulation", "creneau", "dossier")
                       or champ == "nouveau_patient")
            elif k == "action_rdv":
                bon = phase in ("rdv_action", "creneau")
            else:                                  # nouveau_patient, prise_en_charge
                bon = champ == k or regles.get(k) == v
            # L'expression entre parenthèses choisit le dict où ranger l'entité : gardée ou rejetée.
            (garde if bon else rejet)[k] = v
        return garde, rejet

    # @staticmethod : méthode qui n'utilise pas `self` (fonction rangée dans la classe).
    @staticmethod
    def _accuse(reponse: str, det: dict) -> str:
        """Phrase d'accueil du LLM, seulement si courte, sans question, sans chiffre, sans avis médical."""
        reponse = (reponse or "").strip()
        if not reponse:
            return ""
        avis = contient_avis_medical(reponse)
        if avis or len(reponse) > 120 or "?" in reponse or re.search(r"\d", reponse):
            det["reponse_llm_rejetee"] = reponse
            det["avis_medical_detecte"] = avis
            return ""
        return reponse

    # ------------------------------------------------------------------ phases
    def _phase_prestation(self, texte, ent, d, det) -> Tour:
        """Le Bot avait hésité : le patient précise ; gazetteer d'abord, LLM limité aux candidats ensuite."""
        # « S'agit-il bien de : X ? » (une seule proposition) → « oui » choisit X
        if self.e.option_unique and ent.get("oui_non") == "oui":
            return self._prestation_choisie(self.e.option_unique, det=det | {"source": "confirmation"})
        b = self.a.bot.identifier(texte)
        if b.action == "identifier":                      # le gazetteer est sûr : il gagne
            return self._prestation_choisie(b.prestation_id, det=det | {"source": "gazetteer"})
        if b.action in ("proposer_MG", "proposer_specialiste"):
            # « rendez-vous » puis « j'ai mal aux dents » : le patient décrit ses symptômes en 2e phrase.
            # Avant, le message était lu mais la phase restait « prestation » : le « oui » suivant était perdu.
            return self._proposer(b, det)
        # | entre deux sets = union : candidats d'avant + candidats trouvés dans cette nouvelle phrase.
        valides = set(self.e.candidats) | set(b.top[:3])   # revalidation par le gazetteer
        p = d.get("prestation_id")
        if p and p in valides and p in self.a.catalogue.index:
            return self._prestation_choisie(p, det=det | {"source": "llm"})
        if p:
            det["llm_prestation_refusee"] = p
        if b.candidats:
            self.e.candidats = b.top[:3]
            self.e.option_unique = b.top[0] if b.message.startswith("S'agit-il") else None
        self.e.clarifications += 1
        if self.e.clarifications > MAX_ESSAIS:
            return Tour(MSG_ECHEC, "transferer_humain", True, True, det | {"raison": "ambiguite"})
        return Tour(b.message, "question", details=det)

    def _proposer(self, b, det: dict) -> Tour:
        """Le Bot propose une consultation à partir des symptômes : spécialiste (organe précis) ou
        médecine générale. Le patient confirme (phase confirmer_mg) ; rien n'est choisi sans son « oui »."""
        self.e.phase, self.e.proposition = "confirmer_mg", b.prestation_id
        return Tour(b.message, "question", details=det | {"proposition": b.prestation_id})

    def _question_proposition(self) -> str:
        """« Souhaitez-vous : Consultation dentaire ? » (la consultation proposée en ce moment)."""
        if self.e.proposition == PRESTATION_MG:
            return "Souhaitez-vous une consultation de médecine générale ?"
        return f"Souhaitez-vous : {self.a.catalogue.loc[self.e.proposition, 'prestation']} ?"

    def _phase_confirmer_mg(self, texte, ent, d, det) -> Tour:
        """Réponse à « Je peux vous proposer : X. Cela vous convient-il ? » (oui / non)."""
        if ent.get("oui_non") == "oui":
            return self._prestation_choisie(self.e.proposition, det=det)
        # Le patient NOMME une prestation au lieu de répondre oui (« non, je voudrais une radio des
        # poumons » ou directement « une radio des poumons ») : sa demande passe avant la proposition.
        b = self.a.bot.identifier(texte)
        if b.action == "identifier":
            return self._prestation_choisie(b.prestation_id, det=det | {"source": "demande_du_patient"})
        if b.action == "clarifier" and b.candidats:
            self.e.phase, self.e.candidats = "prestation", b.top[:3]
            self.e.option_unique = b.top[0] if b.message.startswith("S'agit-il") else None
            return Tour(b.message, "question", details=det | {"candidats": self.e.candidats})
        if ent.get("oui_non") == "non":
            if self.e.proposition != PRESTATION_MG:
                # Spécialiste refusé : la médecine générale reste possible (le médecin orientera).
                self.e.proposition = PRESTATION_MG
                return Tour("D'accord. Souhaitez-vous plutôt une consultation de médecine générale ? "
                            "Le médecin vous orientera si besoin.", "question", details=det)
            self.e.phase, self.e.candidats = "prestation", []
            return Tour("D'accord. Quelle consultation ou quel examen souhaitez-vous ? "
                        "Vous pouvez me lire votre ordonnance.", "question", details=det)
        return self._reposer("confirmer_mg", f"{self._question_proposition()} Répondez par oui ou non.", det)

    def _prestation_choisie(self, pid: str, prefixe: str = "", det: dict | None = None) -> Tour:
        """Fixe la prestation, passe en phase « infos » et pose la première question manquante."""
        e = self.e
        e.prestation_id, e.candidats, e.phase = pid, [], "infos"
        nom = self.a.catalogue.loc[pid, "prestation"]
        debut = prefixe or f"Très bien : {nom}."
        return self._prochaine_question(debut, det or {})

    def _phase_infos(self, texte, ent, d, det) -> Tour:
        """Collecte nom → téléphone → âge → déjà venu → prise en charge, avec contrôle de l'âge."""
        erreurs = det["erreurs_validation"]
        if (refus := self._age_incompatible(det)) is not None:
            return refus
        champ = self.e.champ_attendu
        # Redemander si la valeur donnée est invalide, ou si rien d'utile pour le dossier n'a été dit.
        # Seuls les champs du dossier comptent : un « oui » parasite (« Oui, oui, c'est… » entendu à la
        # place de « huit huit, sept sept… ») ne doit pas faire reposer la question sans compter l'essai,
        # sinon le patient tourne en rond sans jamais être transféré.
        utiles = [k for k in ent if k in CHAMPS]
        if champ in erreurs or (champ not in self.e.patient and not utiles):
            question = REDEMANDES.get(champ, QUESTIONS[champ])
            if champ == "telephone":
                question = _redemande_telephone(texte) or question
            return self._reposer(champ, question, det)
        return self._prochaine_question("", det)

    def _age_incompatible(self, det: dict) -> Tour | None:
        """Faisabilité : transfert si l'âge connu est hors des bornes de la prestation, sinon None."""
        if "age" not in self.e.patient:
            return None
        p = self.a.catalogue.loc[self.e.prestation_id]
        a = self.e.patient["age"]
        # pd.notna : la borne existe (case non vide dans le CSV) ; sinon pas de limite de ce côté.
        if (pd.notna(p.age_min) and a < p.age_min) or (pd.notna(p.age_max) and a > p.age_max):
            return Tour(f"Cette prestation ({p.prestation}) n'est pas prévue pour un patient de {a} ans. "
                        "Je vous mets en relation avec un membre de l'équipe pour trouver la bonne "
                        "consultation.", "transferer_humain", True, True, det | {"raison": "age"})
        return None

    def _fusionner(self, ent: dict) -> list[str]:
        """Ajoute les entités VALIDES au dossier ; renvoie les champs invalides."""
        erreurs = []
        P = self.e.patient                    # alias court : modifier P modifie le dossier
        if "nom" in ent:
            nom = re.sub(r"\s+", " ", str(ent["nom"])).strip()
            if 2 <= len(nom) <= 60 and not re.search(r"\d", nom):
                P["nom"] = nom
            else:
                erreurs.append("nom")
        if "age" in ent:
            try:
                a = int(ent["age"])
                if 0 <= a <= 110:
                    P["age"] = a
                else:
                    erreurs.append("age")
            except (TypeError, ValueError):
                erreurs.append("age")
        if "telephone" in ent:
            tel = re.sub(r"\D", "", str(ent["telephone"]))
            if tel.startswith("216") and len(tel) == 11:
                tel = tel[3:]                 # retire l'indicatif de la Tunisie
            if len(tel) == 8:
                P["telephone"] = tel
            else:
                erreurs.append("telephone")
        if "nouveau_patient" in ent:
            P["nouveau_patient"] = bool(ent["nouveau_patient"])
        if ent.get("prise_en_charge") in ("CNAM", "assurance", "sans"):
            P["prise_en_charge"] = ent["prise_en_charge"]
        return erreurs

    def _prochaine_question(self, debut: str, det: dict) -> Tour:
        """Pose la question du 1er champ manquant ; sinon questions de sécurité ou créneaux."""
        # next(…, None) : le premier champ de CHAMPS absent du dossier, ou None s'il ne manque rien.
        P = self.e.patient
        if P.get("nom") and P.get("telephone") and not self.e.fiche_verifiee:
            self.e.fiche_verifiee = True
            fp = self.a.agenda.patient(P["telephone"], P["nom"])
            if fp is not None:                        # patient déjà connu : on lui fait confirmer
                self.e.fiche_patient, self.e.phase = fp, "dossier"
                self.e.champ_attendu = None
                return Tour(f"{debut} Je retrouve un dossier au nom de {fp.nom} à ce numéro. "
                            "S'agit-il bien de ce patient ?".strip(), "question",
                            details=det | {"fiche_proposee": fp.id})
        manquant = next((c for c in CHAMPS if c not in P), None)
        if manquant:
            self.e.champ_attendu = manquant
            return Tour(f"{debut} {QUESTIONS[manquant]}".strip(), "question", details=det)
        self.e.champ_attendu = None
        if int(self.a.catalogue.loc[self.e.prestation_id, "questions_securite"]) == 1:
            self.e.phase, self.e.securite_idx = "securite", 0
            return Tour(f"{debut} {QUESTIONS_SECURITE[0][1]}".strip(), "question", details=det)
        return self._proposer_creneaux(debut, det)

    def _phase_dossier(self, texte, ent, d, det) -> Tour:
        """« S'agit-il bien de ce patient ? » — oui : la fiche complète le dossier ; non : on continue."""
        rep_ = ent.get("oui_non")
        fp = self.e.fiche_patient
        if rep_ is None:
            return self._reposer("dossier", f"Le rendez-vous est-il bien pour {fp.nom} ? "
                                 "Répondez par oui ou non.", det)
        self.e.phase = "infos"
        if rep_ == "non":
            self.e.fiche_patient = None
            return self._prochaine_question("D'accord.", det | {"fiche_refusee": fp.id})
        P = self.e.patient
        P["nom"] = fp.nom                             # l'orthographe de la fiche
        if "age" not in P and fp.age_actuel is not None:
            P["age"] = fp.age_actuel
        if "nouveau_patient" not in P:
            if fp.ancien:                             # une visite passée (ou « déjà venu » déclaré)
                P["nouveau_patient"] = False
            elif fp.deja_venu is False:               # « première fois » déclaré, pas encore venu depuis
                P["nouveau_patient"] = True
        if (refus := self._age_incompatible(det)) is not None:
            return refus
        return self._prochaine_question("Merci, j'ai votre dossier.", det | {"patient_connu": fp.id})

    def _phase_securite(self, texte, ent, d, det) -> Tour:
        """Les 4 questions fixes avant certains actes : un seul « oui » → transfert à un humain."""
        rep = ent.get("oui_non")
        cle = QUESTIONS_SECURITE[self.e.securite_idx][0]   # [0] = la clé, [1] = la question
        if rep == "oui":
            self.e.patient[f"securite_{cle}"] = True
            return Tour(MSG_SECURITE_OUI, "transferer_humain", True, True, det | {"raison": f"securite_{cle}"})
        if rep != "non":
            return self._reposer(f"securite_{cle}", "Répondez simplement par oui ou non, s'il vous plaît. "
                                 + QUESTIONS_SECURITE[self.e.securite_idx][1], det)
        self.e.patient[f"securite_{cle}"] = False
        self.e.securite_idx += 1
        if self.e.securite_idx < len(QUESTIONS_SECURITE):
            return Tour(QUESTIONS_SECURITE[self.e.securite_idx][1], "question", details=det)
        return self._proposer_creneaux("Merci.", det)

    def _specialite(self) -> str:
        """Code de spécialité de la prestation choisie."""
        return self.a.catalogue.loc[self.e.prestation_id, "specialite_code"]

    def _proposer_creneaux(self, debut: str, det: dict, apres: str | None = None) -> Tour:
        """Lit 3 créneaux libres dans l'agenda (chez le médecin demandé si possible) ; transfert si agenda plein."""
        duree =int(self.a.catalogue.loc[self.e.prestation_id, "duree_min"])
        med = self._medecin_voulu()
        cr = self.a.agenda.creneaux_disponibles(self._specialite(), duree, 3, apres=apres, medecin_id=med)
        if med and not cr:
            debut = f"{self.e.medecin.nom} n'a pas de créneau libre dans les trois prochaines semaines. {debut}"
            self.e.medecin = None
            cr = self.a.agenda.creneaux_disponibles(self._specialite(), duree, 3, apres=apres)
        if not cr:
            return Tour("Je ne trouve pas de créneau libre dans les trois prochaines semaines. "
                        "Je vous mets en relation avec un membre de l'équipe.",
                        "transferer_humain", True, True, det | {"raison": "agenda_plein"})
        self.e.phase, self.e.creneaux = "creneau", cr
        liste = " ; ".join(f"{i}, {c.lisible()}" for i, c in enumerate(cr, 1))
        return Tour(f"{debut} Je vous propose : {liste}. Lequel vous convient ?".strip(), "question",
                    details=det | {"creneaux": [c.debut for c in cr]})

    def _phase_creneau(self, texte, ent, d, det) -> Tour:
        """Le patient choisit un créneau, en demande d'autres, ou exprime une préférence (jour, heure)."""
        pref = preference_creneau(texte, self.a.agenda.maintenant())
        # Compréhension d'ENSEMBLE ({…}) : les jours de la semaine des créneaux déjà proposés.
        jours_proposes ={datetime.strptime(c.debut, "%Y-%m-%d %H:%M").weekday() for c in self.e.creneaux}
        # Une préférence est traitée comme une NOUVELLE recherche, sauf un simple jour déjà proposé
        # (« mardi » quand un mardi est dans la liste = choix d'un créneau, pas une recherche).
        if pref and (pref.get("heure") is not None or pref.get("moment") or pref.get("date")
                     or pref["jour"] not in jours_proposes):
            return self._creneaux_preferes(pref, det)
        k = ent.get("choix_creneau")
        if isinstance(k, int) and 1 <= k <= len(self.e.creneaux):
            self.e.creneau = self.e.creneaux[k - 1]
            self.e.phase = "confirmation"
            return Tour(self._recapitulatif(), "confirmer", details=det)
        if ent.get("oui_non") == "non" or ent.get("action_rdv") == "reporter":
            n = self.e.essais.get("autres_creneaux", 0) + 1
            self.e.essais["autres_creneaux"] = n
            if n > MAX_ESSAIS:
                return Tour(MSG_ECHEC, "transferer_humain", True, True, det | {"raison": "creneau"})
            return self._proposer_creneaux("D'accord.", det, apres=self.e.creneaux[-1].debut)
        return self._reposer("creneau", "Lequel préférez-vous : le premier, le deuxième ou le troisième ? "
                             "Vous pouvez aussi demander d'autres dates.", det)

    def _creneaux_preferes(self, pref: dict, det: dict) -> Tour:
        """Le patient demande un jour, une heure ou un moment : on cherche ces créneaux-là."""
        n = self.e.essais.get("preference", 0) + 1
        self.e.essais["preference"] = n
        if n > MAX_ESSAIS + 1:
            return Tour(MSG_ECHEC, "transferer_humain", True, True, det | {"raison": "creneau"})
        duree = int(self.a.catalogue.loc[self.e.prestation_id, "duree_min"])
        # Fonction locale : recherche selon la préférence, pour une date donnée (ou None = n'importe quel jour).
        cherche = lambda date_voulue: self.a.agenda.creneaux_preference(  # noqa: E731
            self._specialite(), duree, 3, jour=pref.get("jour"), date_voulue=date_voulue,
            heure=pref.get("heure"), moment=pref.get("moment"), medecin_id=self._medecin_voulu())
        cr = []
        # sans jour ni date, « je ne peux pas à 8 h 30, plutôt 10 h » parle du jour EN DISCUSSION
        if pref.get("jour") is None and not pref.get("date") and self.e.creneau is not None:
            cr = cherche(self.e.creneau.debut[:10])          # [:10] = « AAAA-MM-JJ »
            # debut[11:] = « HH:MM » (après la date et l'espace).
            if pref.get("heure") is not None and cr and cr[0].debut[11:] != _hhmm(pref["heure"]):
                cr = []                              # pas cette heure-là ce jour-là : on cherche ailleurs
        cr = cr or cherche(pref.get("date"))          # liste vide → on cherche sur toutes les dates
        det = det | {"preference": pref}
        if not cr:
            return self._proposer_creneaux("Je n'ai pas de créneau qui correspond dans les trois prochaines "
                                           "semaines.", det)
        h = pref.get("heure")
        exact = h is not None and cr[0].debut[11:] == _hhmm(h)
        debut = ("Ce créneau est libre." if exact else
                 "Je n'ai pas exactement cette heure." if h is not None else "D'accord.")
        self.e.phase, self.e.creneaux = "creneau", cr
        if exact:                                    # l'heure demandée est libre : on la récapitule
            self.e.creneau = cr[0]
            self.e.phase = "confirmation"
            return Tour(f"{debut} {self._recapitulatif()}", "confirmer", details=det)
        liste = " ; ".join(f"{i}, {c.lisible()}" for i, c in enumerate(cr, 1))
        return Tour(f"{debut} Je vous propose : {liste}. Lequel vous convient ?", "question",
                    details=det | {"creneaux": [c.debut for c in cr]})

    def _recapitulatif(self) -> str:
        """Phrase de récapitulatif lue avant la réservation (prestation, date, médecin, nom)."""
        p =self.a.catalogue.loc[self.e.prestation_id, "prestation"]
        nom = self.e.patient.get("nom") or (self.e.rdv_existant.nom if self.e.rdv_existant else "")
        quoi = "Je déplace votre rendez-vous" if self.e.branche == "rdv_existant" else "Je récapitule"
        return f"{quoi} : {p}, {self.e.creneau.lisible()}, au nom de {nom}. Je confirme ?"

    def _phase_confirmation(self, texte, ent, d, det) -> Tour:
        """« Je confirme ? » → oui : réservation (ou report) dans SQLite + consignes ; non : autres dates."""
        rep = ent.get("oui_non")
        pref = preference_creneau(texte, self.a.agenda.maintenant())
        if pref and rep != "oui":                    # « je ne peux pas, plutôt à 10 h »
            return self._creneaux_preferes(pref, det)
        if rep == "non":
            return self._proposer_creneaux("D'accord, je vous propose d'autres dates.", det,
                                           apres=self.e.creneaux[-1].debut)
        if rep != "oui":
            return self._reposer("confirmation", "Pouvez-vous confirmer par oui ou non ?", det)
        try:
            if self.e.branche == "rdv_existant":
                self.e.rdv = self.a.agenda.reporter(self.e.rdv_existant.id, self.e.creneau)
            else:
                self.e.rdv = self.a.agenda.reserver(self.e.creneau, self.e.prestation_id, self.e.patient)
        except ValueError:                                   # pris entre-temps
            return self._proposer_creneaux("Ce créneau vient d'être pris, désolé.", det)
        msg = f"C'est confirmé : {self.e.rdv.lisible()}. {self._consignes()} {MSG_FIN}"
        return Tour(msg, "fin", fin=True, details=det | {"rdv_id": self.e.rdv.id})

    def _consignes(self) -> str:
        """Consignes de préparation FIXES, tirées du catalogue (pas du LLM)."""
        p = self.a.catalogue.loc[self.e.prestation_id]
        c = []
        if int(p.a_jeun) == 1:
            c.append("Venez à jeun")
        if int(p.ordonnance_requise) == 1:
            c.append("apportez votre ordonnance")
        if p.specialite_code == "PED" or "vaccin" in str(p.type):
            c.append("apportez le carnet de santé")
        if self.e.patient.get("prise_en_charge") == "CNAM":
            c.append("apportez votre carnet de soins CNAM")
        if self.e.patient.get("nouveau_patient"):
            c.append("présentez-vous quinze minutes en avance pour ouvrir votre dossier")
        if not c:
            return "Merci d'arriver quelques minutes en avance."
        texte = ", ".join(c)
        return texte[0].upper() + texte[1:] + "."   # majuscule au début de la phrase, point à la fin

    # ------------------------------------------------------------------ rendez-vous existant
    def _phase_rdv_tel(self, texte, ent, d, det) -> Tour:
        """Rendez-vous existant : retrouve le prochain rendez-vous à partir du numéro de téléphone."""
        tel =self.e.patient.get("telephone")
        if not tel:
            return self._reposer("telephone", _redemande_telephone(texte) or REDEMANDES["telephone"], det)
        rdvs = self.a.agenda.chercher(tel)
        if not rdvs:
            return Tour("Je ne trouve pas de rendez-vous à venir pour ce numéro. Je vous mets en relation "
                        "avec un membre de l'équipe.", "transferer_humain", True, True,
                        det | {"raison": "rdv_introuvable"})
        self.e.rdvs_trouves = rdvs
        if len(rdvs) == 1:
            return self._rdv_retenu(rdvs[0], "Je trouve un rendez-vous", det)
        # Plusieurs rendez-vous à ce numéro (une famille, ou plusieurs examens) : le patient choisit.
        self.e.phase, self.e.champ_attendu = "rdv_choix", "rdv_choix"
        lus = rdvs[:3]                               # au plus 3 lus à voix haute (les autres restent choisissables par nom ou date)
        liste = " ; ".join(f"{i}, {self._decrire_rdv(r)}" for i, r in enumerate(lus, 1))
        # Plus de 3 rendez-vous : on précise que seuls les trois prochains sont lus.
        entete = (f"Je trouve {len(rdvs)} rendez-vous pour ce numéro" if len(rdvs) == len(lus) else
                  f"Je trouve {len(rdvs)} rendez-vous pour ce numéro. Les trois prochains")
        return Tour(f"{entete} : {liste}. {self._question_choix()}", "question",
                    details=det | {"rdvs_trouves": [r.id for r in rdvs]})

    def _decrire_rdv(self, r) -> str:
        """« jeudi 10 décembre à 10:00 avec Dr …, Consultation de …, au nom de … »"""
        nom_p = self.a.catalogue.loc[r.prestation_id, "prestation"]
        return f"{r.lisible()}, {nom_p}" + (f", au nom de {r.nom}" if r.nom else "")

    def _question_choix(self) -> str:
        """« Lequel souhaitez-vous annuler ? » (ou reporter, ou modifier si l'action n'est pas connue)."""
        verbe = self.e.action_voulue or "modifier"
        # Les numéros des jours lus (« le 10 ou le 17 ») : deux rendez-vous un jeudi se distinguent ainsi.
        jours = list(dict.fromkeys(int(r.debut[8:10]) for r in self.e.rdvs_trouves[:3]))
        date = f"la date ({' ou '.join(f'le {j}' for j in jours)})" if len(jours) > 1 else "le jour"
        return f"Lequel souhaitez-vous {verbe} ? Dites par exemple « le premier », {date}, ou le nom du patient."

    def _phase_rdv_choix(self, texte, ent, d, det) -> Tour:
        """Le patient désigne l'un des rendez-vous trouvés (rang, jour, date, nom du patient, prestation)."""
        if ent.get("action_rdv"):
            self.e.action_voulue = ent["action_rdv"]    # « je veux annuler celui de jeudi »
        i = self._choisir_rdv(texte)
        if i is None:
            return self._reposer("rdv_choix", f"Je n'ai pas compris de quel rendez-vous il s'agit. "
                                 f"{self._question_choix()}", det)
        return self._rdv_retenu(self.e.rdvs_trouves[i], "Très bien : le rendez-vous", det | {"rdv_choisi": i + 1})

    def _choisir_rdv(self, texte: str) -> int | None:
        """Indice du rendez-vous désigné dans la phrase, ou None si rien ou ambigu.

        Dans l'ordre : nom du patient (le plus de mots du nom retrouvés), jour de la semaine, numéro
        du jour (« le 17 »), nom de la prestation, rang (« le deuxième », parmi les trois lus)."""
        rdvs, t = self.e.rdvs_trouves, normaliser(texte)
        mots = t.split()

        def seul(indices: list[int]) -> int | None:
            """L'indice s'il n'y en a qu'un (sinon la phrase ne désigne pas UN rendez-vous)."""
            return indices[0] if len(indices) == 1 else None

        # Nom : nombre de mots du nom (≥ 2 lettres) retrouvés dans la phrase, à une faute près.
        # « Hassen » seul ne départage pas Hassen Homri et Hassen Jr ; « Hassen Jr » oui.
        scores = [sum(any(fuzz.ratio(w, m) >= 85 for m in mots) for w in normaliser(r.nom or "").split()
                      if len(w) >= 2) for r in rdvs]
        if max(scores) > 0 and scores.count(max(scores)) == 1:
            return scores.index(max(scores))
        dates = [datetime.strptime(r.debut, "%Y-%m-%d %H:%M") for r in rdvs]
        jours = [i for i, dt in enumerate(dates) if _JOURS_FR[dt.weekday()] in mots]
        if jours:
            return seul(jours)
        nums = {int(n) for n in re.findall(r"\b(\d{1,2})\b", t)}
        par_date = [i for i, dt in enumerate(dates) if dt.day in nums]
        if par_date:
            return seul(par_date)
        cat = self.a.catalogue
        prest = [i for i, r in enumerate(rdvs)
                 if fuzz.partial_ratio(normaliser(cat.loc[r.prestation_id, "prestation"]), t) >= 85]
        if prest and len({rdvs[i].prestation_id for i in prest}) == 1 and len(prest) == 1:
            return prest[0]
        for k, rx in _ORDINAUX:
            if k <= min(3, len(rdvs)) and rx.search(t):
                return k - 1
        return None

    def _rdv_retenu(self, r, debut: str, det: dict) -> Tour:
        """Rendez-vous identifié : annulation ou report directement si le patient l'a déjà demandé."""
        self.e.rdv_existant, self.e.prestation_id = r, r.prestation_id
        nom_p = self.a.catalogue.loc[r.prestation_id, "prestation"]
        quoi = f"{debut} {r.lisible()}, pour {nom_p}."
        if self.e.action_voulue == "annuler":
            self.e.phase, self.e.champ_attendu = "annulation", None
            return Tour(f"{quoi} Je confirme son annulation ?", "confirmer", details=det)
        if self.e.action_voulue == "reporter":
            self.e.champ_attendu = None
            return self._proposer_creneaux(quoi, det)
        self.e.phase, self.e.champ_attendu = "rdv_action", "action_rdv"
        return Tour(f"{quoi} Souhaitez-vous le reporter ou l'annuler ?", "question", details=det)

    def _phase_rdv_action(self, texte, ent, d, det) -> Tour:
        """Reporter (→ nouveaux créneaux) ou annuler (→ confirmation) le rendez-vous trouvé."""
        act =ent.get("action_rdv")
        if act == "reporter":
            return self._proposer_creneaux("D'accord.", det)
        if act == "annuler":
            self.e.phase = "annulation"
            return Tour(f"Je confirme l'annulation de votre rendez-vous {self.e.rdv_existant.lisible()} ?",
                        "confirmer", details=det)
        return self._reposer("action_rdv", "Souhaitez-vous reporter ou annuler ce rendez-vous ?", det)

    def _phase_annulation(self, texte, ent, d, det) -> Tour:
        """Confirmation de l'annulation : oui → créneaux libérés ; non → rendez-vous maintenu.

        « annuler » vaut oui (« Je confirme son annulation ? » — « Oui, annulez ») ; « plutôt le reporter »
        passe au report (nouveaux créneaux)."""
        rep = ent.get("oui_non")
        act = ent.get("action_rdv")
        if act == "reporter" and rep != "oui":
            self.e.action_voulue = "reporter"
            return self._proposer_creneaux("D'accord, déplaçons-le plutôt.", det)
        # « je ne veux pas annuler » contient « annuler » : une négation n'est jamais lue comme un oui.
        if rep is None and act == "annuler" and not re.search(r"(?:ne|n|pas|plus)", normaliser(texte)):
            rep = "oui"
        if rep == "oui":
            self.a.agenda.annuler(self.e.rdv_existant.id)
            autres = [r for r in self.e.rdvs_trouves if r.id != self.e.rdv_existant.id]
            reste = ""
            if len(autres) == 1:
                reste = f" Votre autre rendez-vous, {autres[0].lisible()}, est maintenu."
            elif autres:
                reste = f" Vos {len(autres)} autres rendez-vous sont maintenus."
            return Tour(f"Votre rendez-vous est annulé.{reste} {MSG_FIN}", "fin", fin=True,
                        details=det | {"annule": self.e.rdv_existant.id})
        if rep == "non":
            return Tour(f"D'accord, votre rendez-vous est maintenu. {MSG_FIN}", "fin", fin=True, details=det)
        return self._reposer("annulation", "Pouvez-vous confirmer l'annulation par oui ou non ?", det)

    # ------------------------------------------------------------------ outils
    def _reposer(self, cle: str, question: str, det: dict) -> Tour:
        """Repose une question ; au-delà de MAX_ESSAIS essais pour la même clé → transfert humain."""
        n =self.e.essais.get(cle, 0) + 1
        self.e.essais[cle] = n
        if n > MAX_ESSAIS:
            return Tour(MSG_ECHEC, "transferer_humain", True, True, det | {"raison": f"incompris_{cle}"})
        return Tour(question, "question", details=det)


_JOURS_FR = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
# Groupe 1 = heure, groupe 2 = minutes (facultatives). Les deux groupes VIDES « ()() » à la fin
# servent à avoir 4 groupes, comme _RX_HEURE : le code lit ensuite m.group(3) et m.group(4) sans erreur.
_RX_HEURE_H = re.compile(r"\b(\d{1,2}) ?h(?:eures?)?(?: ?(\d{2}))?\b()()")   # 10h, 10 h 30
# Trois formes possibles (séparées par « | ») ; l'heure est dans le groupe 1, 3 ou 4 selon la forme.
# (?! …) après « à 10 » : lookahead négatif, « à 10 ans » ou « à 10 décembre » ne sont PAS des heures.
_RX_HEURE = re.compile(
    r"\b(\d{1,2}) ?h(?:eures?)?(?: ?(\d{2}))?\b"                     # 10h, 10 h 30, 10 heures
    r"|\b(?:a|vers|pour|avant|apres) (\d{1,2})(?! ?(?:ans?|mois|jours?|decembre|janvier|novembre|fevrier))\b"
    r"|\b(\d{1,2}) (?:du |de |le )?(?:matin|apres midi|soir)\b")     # 10 du matin, 10 matin


def _hhmm(minutes: int) -> str:
    """Minutes depuis minuit → « HH:MM » (600 → « 10:00 ») ; // division entière, % reste."""
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def preference_creneau(texte: str, maintenant: datetime | None = None) -> dict | None:
    """Jour, date, heure, moment demandés : « je veux le 10 matin le mardi » → mardi, 10:00, matin.

    maintenant : référence de « demain » / « après-demain » (l'heure de l'agenda ; par défaut l'heure réelle)."""
    maintenant = maintenant or datetime.now()
    t = normaliser(texte)
    pref: dict = {"jour": None}
    for i, j in enumerate(_JOURS_FR):
        if re.search(rf"\b{j}\b", t):
            pref["jour"] = i
            break
    if re.search(r"\bapres demain\b", t):
        pref["date"] = (maintenant + timedelta(days=2)).strftime("%Y-%m-%d")
    elif re.search(r"\bdemain\b", t):
        pref["date"] = (maintenant + timedelta(days=1)).strftime("%Y-%m-%d")
    m = _RX_HEURE_H.search(t) or _RX_HEURE.search(t)    # « 10 h 30 » avant « à 10 »
    if m:
        # L'heure est dans le premier des groupes 1, 3, 4 qui n'est pas vide (selon la forme reconnue).
        h = int(next(g for g in (m.group(1), m.group(3), m.group(4)) if g))
        mn = int(m.group(2)) if m.group(2) else 0
        if h < 12 and re.search(rf"\b{h} (?:h )?(?:de l |l )?apres midi\b|\b{h} (?:h )?(?:du )?soir\b", t):
            h += 12                                  # « 3 de l'après-midi » → 15 h
        elif 1 <= h <= 6 and not re.search(r"\bmatin\b", t):
            h += 12                                  # « à 3 » au téléphone = 15 h (clinique fermée la nuit)
        if 7 <= h <= 19 and mn < 60:                 # heures d'ouverture plausibles seulement
            pref["heure"] = h * 60 + mn              # stockée en minutes depuis minuit
    if re.search(r"\bmatin(?:ee)?\b", t):
        pref["moment"] = "matin"
    elif re.search(r"\bapres midi\b|\baprem\b", t):
        pref["moment"] = "apres_midi"
    # Aucune préférence trouvée (toutes les valeurs à None) → None.
    return pref if any(v is not None for v in pref.values()) else None


def agent_hors_ligne(**kw) -> Agent:
    """Agent sans API (moteur par règles) : tests et démonstration sans clé."""
    return Agent(llm=LLMRegles(), **kw)
