"""WP6 — UN appel LLM par tour de l'agent, sortie JSON stricte.

Le LLM COMPREND le tour (extraction) ; il ne DÉCIDE rien. Il renvoie :
    entites        nom, âge, téléphone, nouveau patient, prise en charge, choix de créneau,
                   oui / non, reporter / annuler
    sentiment      neutre · positif · inquiet · agace
    prestation_id  une prestation PARMI les candidats du gazetteer, ou null
    hors_perimetre le patient pose une question médicale ou hors du rendez-vous
    reponse        courte phrase d'accueil (« Merci Madame Trabelsi. ») — jamais la question
                   suivante, jamais une date ni un médecin : ceux-là viennent du code et de l'agenda

L'agent (agent.py) revalide tout : prestation ∈ candidats du gazetteer, téléphone et âge par
règles, réponse passée par la garde médicale (garde.py).

Deux moteurs, même interface `extraire(entree) -> ResultatLLM` :
    LLMClaude   API Anthropic (`claude-opus-5-5` par défaut, LLM_MODELE dans le .env),
                sortie structurée (output_config.format), effort bas (un tour de téléphone doit
                rester court), repli serveur en cas de refus, cache disque, compteurs d'appels
                et de jetons (budget limité : cahier des charges § 5)
    LLMRegles   aucune API : mêmes champs par expressions régulières. Sert quand aucune clé
                n'est configurée (tests, démo hors ligne) et de secours si l'API échoue.
                Ce n'est PAS un LLM : ses tours comptent 0 appel.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz

from .config import lire
from .texte import normaliser

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache_llm"
MODELE_DEFAUT = "claude-opus-5-5"

# Petit raccourci : _NUL("string") → {"type": ["string", "null"]} = « une chaîne OU null ».
_NUL = lambda t: {"type": [t, "null"]}  # noqa: E731
# Schéma JSON imposé à la sortie du LLM : l'API refuse toute réponse qui ne le respecte pas.
# "required" + "additionalProperties": False → tous les champs présents, aucun champ inventé.
# "enum" limite une valeur à une liste fermée (ex. prise_en_charge ∈ {CNAM, assurance, sans, null}).
SCHEMA = {
    "type": "object",
    "properties": {
        "entites": {
            "type": "object",
            "properties": {
                "nom": _NUL("string"),
                "age": _NUL("integer"),
                "telephone": _NUL("string"),
                "nouveau_patient": _NUL("boolean"),
                "prise_en_charge": {"type": ["string", "null"], "enum": ["CNAM", "assurance", "sans", None]},
                "choix_creneau": _NUL("integer"),
                "oui_non": {"type": ["string", "null"], "enum": ["oui", "non", None]},
                "action_rdv": {"type": ["string", "null"], "enum": ["reporter", "annuler", None]},
            },
            "required": ["nom", "age", "telephone", "nouveau_patient", "prise_en_charge",
                         "choix_creneau", "oui_non", "action_rdv"],
            "additionalProperties": False,
        },
        "sentiment": {"type": "string", "enum": ["neutre", "positif", "inquiet", "agace"]},
        "prestation_id": _NUL("string"),
        "hors_perimetre": {"type": "boolean"},
        "reponse": {"type": "string"},
    },
    "required": ["entites", "sentiment", "prestation_id", "hors_perimetre", "reponse"],
    "additionalProperties": False,
}

# Prompt système : les consignes données au LLM à chaque appel (rôle, format, interdits médicaux).
SYSTEME = """Tu es le module de compréhension de l'agent téléphonique d'une clinique (données fictives).
À chaque tour tu reçois, en JSON : la phase du dialogue, la question que l'agent vient de poser, ce
qui est déjà connu, les prestations candidates proposées par le moteur de recherche de la clinique,
les créneaux proposés, et la phrase transcrite du patient (français, dialecte tunisien en lettres
latines, ou mélange ; la transcription peut contenir des fautes).

Tu renvoies UNIQUEMENT l'objet JSON demandé :
- entites : seulement ce que le patient DIT dans cette phrase ; null sinon. Téléphone : les chiffres
  tels que dits. choix_creneau : 1, 2 ou 3 selon le créneau choisi parmi ceux proposés.
  nouveau_patient : true s'il n'est jamais venu, false s'il est déjà suivi.
  oui_non : la réponse à une question fermée (« ey », « ih » = oui ; « la », « le » = non).
- prestation_id : l'identifiant d'UNE prestation PARMI les candidats fournis si le patient la
  désigne clairement ; sinon null. N'invente jamais un identifiant. Ne choisis jamais une prestation
  ou un spécialiste à partir de symptômes.
- hors_perimetre : true si le patient pose une question médicale (gravité, diagnostic, médicament,
  dose, résultat d'analyse, choix d'un spécialiste selon ses symptômes) ou une demande sans rapport
  avec le rendez-vous.
- sentiment : neutre, positif, inquiet ou agace.
- reponse : une phrase courte et polie en français qui accuse réception (ex. « Merci Monsieur Ben
  Salah. »). Elle ne pose PAS de question, ne donne AUCUNE date, heure, nom de médecin ni prix, et
  ne contient JAMAIS d'avis médical (gravité, diagnostic, médicament, conseil de santé, orientation
  vers un spécialiste). Chaîne vide si rien d'utile à dire."""


@dataclass
class ResultatLLM:
    """Sortie d'un moteur pour un tour : le JSON extrait + des mesures (appel réel ?, jetons, latence)."""
    donnees: dict
    moteur: str                     # claude · regles
    appel_api: bool = False         # True seulement si l'API a vraiment été appelée
    cache: bool = False
    jetons_entree: int = 0
    jetons_sortie: int = 0
    latence_ms: float = 0.0
    erreur: str | None = None


@dataclass
class Compteurs:
    """Totaux sur un appel ou une évaluation : nombre d'appels API, de jetons, d'erreurs…"""
    tours: int = 0
    appels_api: int = 0
    appels_cache: int = 0
    jetons_entree: int = 0
    jetons_sortie: int = 0
    erreurs: int = 0
    secours_regles: int = 0
    detail_erreurs: list = field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# Moteur par règles (sans API)
# ---------------------------------------------------------------------------------------------
# Téléphone : indicatif facultatif, puis 8 chiffres (séparateurs permis) capturés dans le groupe 1.
# (?!\d) = « lookahead négatif » : le 8e chiffre ne doit pas être suivi d'un 9e (sinon ce n'est pas un numéro tunisien).
# Téléphone : 8 chiffres, chacun suivi d'un séparateur facultatif entouré d'espaces facultatifs
# (\s*[.,-]?\s*) : « 22 33 44 55 », « 22.33.44.55 », mais aussi un numéro dicté chiffre par chiffre
# « 7, 7, 4, 4, 3, 3, 2, 2 » (virgule + espace = deux caractères entre deux chiffres).
_TEL = re.compile(r"(?:\+|00)?(?:216\s*[.,-]?\s*)?((?:\d\s*[.,-]?\s*){8})(?!\d)")
# Âge : 1 à 3 chiffres suivis de « an(s) » (ou équivalent dialecte / arabe) ; le nombre est le groupe 1.
_AGE = re.compile(r"\b(\d{1,3}) ?(?:ans?|sna|3am|3ام)\b")
# Réponse qui ne contient qu'UN nombre (\D = tout sauf un chiffre) : « j'ai 45 » → 45.
_NOMBRE = re.compile(r"^\D*(\d{1,3})\D*$")
_OUI = re.compile(r"\b(?:oui|ouais|ouai|d accord|dac|ok|okay|parfait|exactement|exact|c est ca|c est bon|"
                  r"bien sur|volontiers|tout a fait|confirme|je confirme|ey|eyh|eyy|ih|iyeh|behi|mrigel|"
                  r"sa7a|n3am|na3am|نعم|ايه|اي)\b")
_NON = re.compile(r"\b(?:non|nan|pas du tout|jamais|aucun|aucune|lala|lele|mouch|mech|لا)\b")
_NON_COURT = re.compile(r"(?:la|le)(?: (?:la|le|merci|chokran|non))*")   # dialecte « la » = non, seul
_NOUVEAU = re.compile(r"\b(?:premiere fois|1ere fois|nouveau|nouvelle|jamais venue?|awel marra|"
                      r"awwel marra|ma jitech|ma jitch)\b")
_ANCIEN = re.compile(r"\b(?:deja (?:venue?|suivie?|patiente?|client\w*)|deja|ancien\w*|suivie? chez vous|"
                     r"dossier|jit 9bal|jit qbal|deja jit)\b")
_CNAM = re.compile(r"\b(?:cnam|caisse|carnet de soins|ce ?nam)\b")
_ASSUR = re.compile(r"\b(?:assurance\w*|mutuelle\w*|assurances?)\b")
_SANS = re.compile(r"\b(?:sans|payant|je paie|je paye|cash|especes|moi meme|nkhales|n5ales|n5alles|"
                   r"privee?|rien)\b")
_ANNULER = re.compile(r"\b(?:annul\w*|nalghi|nfasakh|n?fasa5|supprim\w*)\b")
_REPORTER = re.compile(r"\b(?:report\w*|decal\w*|deplac\w*|chang\w*|modifi\w*|nbadel|n2akher|n2a5er|"
                       r"autre (?:date|jour))\b")
_ORDINAUX = [
    (1, re.compile(r"\b(?:premier|premiere|1er|1ere|1|loul|lowel|lowla|el loul|le 1)\b")),
    (2, re.compile(r"\b(?:deuxieme|second|seconde|2eme|2e|deux|2|theni|thenya|ethani)\b")),
    (3, re.compile(r"\b(?:troisieme|3eme|3e|trois|3|theleth|thelth|ethaleth|dernier|derniere)\b")),
]
# Une ou plusieurs formules d'introduction en tête de phrase (« bonjour, je m'appelle … ») ;
# le groupe 1 capture tout ce qui suit = le nom probable.
_INTRO_NOM = re.compile(r"^(?:(?:bonjour|oui|alors|je m appelle|je suis|mon nom (?:est|c est)|c est|nom|"
                        r"ismi|esmi|ana|madame|monsieur|mme|m)\s+)+(.+)")
# Nom propre seul : un mot à majuscule, suivi de 1 à 3 mots à majuscule ou particules (Ben, El…).
_NOM_SEUL = re.compile(r"[A-ZÀ-Ý][a-zà-ÿ'-]+(?: (?:Ben|ben|Bel|bel|El|el|[A-ZÀ-Ý][a-zà-ÿ'-]+)){1,3}")
_JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


# « je m'appelle X » : X (groupe 1) est pris de façon non gourmande (+?) jusqu'au premier
# signe de fin : ponctuation, fin de phrase, ou « j'ai / et / mon / il a / elle a ».
# (?=…) est un « lookahead » : il vérifie ce qui suit SANS l'inclure dans la correspondance.
_INTRO_EXPLICITE = re.compile(r"(?i)(?:je m'appelle|je m appelle|mon nom (?:est|c'est)|il s'appelle|"
                              r"elle s'appelle|ismi|esmi|ismou|ismha)\s+([A-Za-zÀ-ÿ' -]+?)"
                              r"(?=\s*(?:[,.;!?]|$|\bj'ai\b|\bet\b|\bmon\b|\bil a\b|\belle a\b))")
# mots courants : une réponse qui en contient n'est pas un nom (« je suis déjà venue »)
_MOTS_COURANTS = set("je j suis c est pour ma mon ma mes fille fils pere mere deja venu venue oui non "
                     "le la les un une de du des a au pas rien merci elle il on nous vous premiere fois "
                     "bonjour d accord ok euh sais plus "
                     # mots des autres champs : « assurance » n'est pas un nom
                     "cnam caisse assurance assurances mutuelle sans payant cash ans sna "
                     "premier deuxieme troisieme annuler reporter "
                     # questions d'information : « c'est combien ? » n'est pas un nom (« Combien »)
                     "prix tarif tarifs combien coute coutent cout horaires horaire heure quel quelle quels "
                     "quelles resultats ouvert ouverte ferme".split())


def _nom(brut: str, q: str | None) -> str | None:
    """Nom du patient dans la phrase brute, ou None. `q` = champ que l'agent vient de demander."""
    m = _INTRO_EXPLICITE.search(brut)
    if m:
        # Cas 1 : formule explicite « je m'appelle … ».
        cand = m.group(1).strip(" -'")
    elif q == "nom":
        # Cas 2 : l'agent vient de demander le nom → toute la réponse est candidate.
        m = _INTRO_NOM.search(normaliser(brut))      # « bonjour, c'est Leila Trabelsi »
        # On garde les mots du texte BRUT (avec majuscules et accents) : seulement les lettres.
        mots_brut = re.sub(r"[^A-Za-zÀ-ÿ' -]", " ", brut).split()
        # Après une formule d'introduction : on prend autant de mots, depuis la FIN, que le nom
        # trouvé dans le texte normalisé (mots_brut[-n:] = les n derniers mots).
        cand = " ".join(mots_brut[-len(m.group(1).split()):]) if m else " ".join(mots_brut)
    elif q not in ("telephone", "age") and _NOM_SEUL.fullmatch(brut.strip(" .,!")):
        cand = brut.strip(" .,!")                   # « Adam Jaziri » dit à un autre moment
    elif m := re.match(rf"({_NOM_SEUL.pattern})\s*,", brut.strip()):
        cand = m.group(1)                           # « Yasmine Gharbi, elle a 4 ans, … »
    else:
        return None
    mots = cand.split()
    # Rejet : nom vide ou trop long (> 4 mots), ou contenant un mot courant (« je suis déjà venue »).
    # `1 <= len(mots) <= 4` est une comparaison chaînée, équivalente à 1 <= n and n <= 4.
    if not 1 <= len(mots) <= 4 or any(normaliser(w) in _MOTS_COURANTS for w in mots):
        return None
    # Majuscule à l'initiale de chaque mot (w[:1] ne plante pas sur un mot vide, contrairement à w[0]).
    return " ".join(w[:1].upper() + w[1:] for w in mots)


_UNITES = {"zero": 0, "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7,
           "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14,
           "quinze": 15, "seize": 16}
_DIZAINES = {"vingt": 20, "vingts": 20, "trente": 30, "quarante": 40, "cinquante": 50, "soixante": 60}


def nombre_en_lettres(t: str) -> int | None:
    """« soixante-douze » → 72, « quatre-vingt-sept » → 87 (premier nombre écrit en lettres)."""
    total, vu = 0, False
    for m in normaliser(t).split():
        if m in _UNITES:
            total, vu = total + _UNITES[m], True
        elif m in _DIZAINES:
            # « quatre vingt » : 4 déjà compté puis « vingt » → 80 (et non 4 + 20).
            total = 80 if m.startswith("vingt") and total == 4 else total + _DIZAINES[m]
            vu = True
        elif m == "cent":
            # « cent » seul = 100 ; « deux cent » = 2 × 100 (`total or 1` : 1 si total vaut 0).
            total, vu = (total or 1) * 100, True
        elif m == "et" and vu:
            continue                    # « vingt et un » : on saute le « et »
        elif vu:
            break                       # premier mot non numérique APRÈS le nombre : fin du nombre
    return total if vu else None


def _telephone(t: str) -> str | None:
    """Les 8 chiffres du numéro de téléphone dit par le patient (sans séparateurs), ou None."""
    m = _TEL.search(t)
    # \D = tout caractère qui n'est pas un chiffre : on enlève espaces, points, tirets.
    return re.sub(r"\D", "", m.group(1)) if m else None


class LLMRegles:
    """Moteur SANS LLM : extrait les mêmes champs que le LLM, par expressions régulières."""
    nom = "regles"

    def extraire(self, entree: dict) -> ResultatLLM:
        """Remplit le même JSON que le LLM à partir de la phrase du patient (entree["texte"])."""
        brut = entree["texte"]
        t = normaliser(brut)
        q = entree.get("champ_attendu")        # la question que l'agent vient de poser
        # Dictionnaire de toutes les entités, initialisées à None.
        e = dict.fromkeys(SCHEMA["properties"]["entites"]["required"])
        e["telephone"] = _telephone(brut)
        # On retire le numéro avant de chercher l'âge, sinon « 22 33 44 55 » donnerait un âge.
        sans_tel = _TEL.sub(" ", brut)
        m = _AGE.search(normaliser(sans_tel))
        if m:
            e["age"] = int(m.group(1))
        elif q == "age" and (m := _NOMBRE.match(normaliser(sans_tel))):
            e["age"] = int(m.group(1))
        elif q == "age" and (n := nombre_en_lettres(brut)) is not None:
            e["age"] = n                                # « soixante ans » (moteur TTS, patient)
        e["nom"] = _nom(brut, q)
        if _NOUVEAU.search(t):
            e["nouveau_patient"] = True
        elif _ANCIEN.search(t):
            e["nouveau_patient"] = False
        # Conditions ternaires enchaînées : CNAM, sinon assurance, sinon « sans » (seulement si la
        # question vient d'être posée, car « sans » est un mot très courant), sinon None.
        e["prise_en_charge"] = ("CNAM" if _CNAM.search(t) else "assurance" if _ASSUR.search(t)
                                else "sans" if q == "prise_en_charge" and _SANS.search(t) else None)
        if _ANNULER.search(t):
            e["action_rdv"] = "annuler"
        elif _REPORTER.search(t):
            e["action_rdv"] = "reporter"
        oui, non = bool(_OUI.search(t)), bool(_NON.search(t) or _NON_COURT.fullmatch(t))
        # `oui != non` : vrai si UN SEUL des deux est trouvé. « oui… enfin non » reste indécis (None).
        if oui != non:
            e["oui_non"] = "oui" if oui else "non"
        if q == "nouveau_patient" and e["nouveau_patient"] is None and e["oui_non"]:
            # question posée : « Êtes-vous déjà venu à la clinique ? »
            e["nouveau_patient"] = e["oui_non"] == "non"
        if entree.get("creneaux_proposes"):
            # Choix par le NOM DU JOUR (« mardi ») : le 1er mot de chaque créneau lu est son jour.
            for i, c in enumerate(entree["creneaux_proposes"], 1):
                jour = normaliser(c).split()[0]
                if jour in _JOURS and re.search(rf"\b{jour}\b", t):
                    e["choix_creneau"] = i
                    break
            # for … else : exécuté seulement si aucun jour n'a été reconnu (pas de break) ;
            # on essaie alors les ordinaux (« le premier », « le deuxième »).
            else:
                for k, rx in _ORDINAUX:
                    if k <= len(entree["creneaux_proposes"]) and rx.search(t):
                        e["choix_creneau"] = k
                        break
        prest = None
        cands = entree.get("candidats") or []
        if cands:
            # partial_ratio : ressemblance du nom de la prestation avec le MEILLEUR morceau de la phrase.
            scores = [(fuzz.partial_ratio(normaliser(c["nom"]), t), c["id"]) for c in cands]
            best = max(scores)
            # Accepté si score ≥ 80 ET si un seul candidat est à moins de 3 points du meilleur
            # (le meilleur lui-même) : sinon c'est ambigu et on ne choisit pas.
            if best[0] >= 80 and sum(s >= best[0] - 3 for s, _ in scores) == 1:
                prest = best[1]
            else:
                for k, rx in _ORDINAUX:
                    if k <= len(cands) and rx.search(t) and not e["telephone"]:
                        prest = cands[k - 1]["id"]
                        break
        return ResultatLLM({"entites": e, "sentiment": "neutre", "prestation_id": prest,
                            "hors_perimetre": False, "reponse": ""}, "regles")


# ---------------------------------------------------------------------------------------------
# Moteur Claude (API Anthropic)
# ---------------------------------------------------------------------------------------------
class LLMClaude:
    """Moteur Claude (API Anthropic) : un appel par tour, sortie JSON conforme à SCHEMA."""
    nom = "claude"

    def __init__(self, modele: str | None = None, effort: str | None = None, cache: Path | None = CACHE,
                 cle: str | None = None):
        """Crée le client API (clé lue dans le .env), le modèle, l'effort, le cache et le secours par règles."""
        import anthropic
        self.anthropic = anthropic          # gardé pour accéder aux classes d'erreur plus bas
        cle = cle or lire("LLM_API_KEY")
        # Sans clé explicite, le SDK lit lui-même ANTHROPIC_API_KEY dans l'environnement.
        # max_retries=1, timeout=20 s : au téléphone, on préfère basculer vite sur le secours.
        self.client = anthropic.Anthropic(api_key=cle, max_retries=1, timeout=20.0) if cle \
            else anthropic.Anthropic(max_retries=1, timeout=20.0)
        self.modele = modele or lire("LLM_MODELE", MODELE_DEFAUT)
        self.effort = effort or lire("LLM_EFFORT", "low")
        self.cache = cache
        self.secours = LLMRegles()

    def _cle_cache(self, contenu: str) -> str:
        """Empreinte de (modèle, effort, prompt, entrée) : si l'un change, la réponse en cache n'est pas réutilisée."""
        return hashlib.sha1(json.dumps([self.modele, self.effort, SYSTEME, contenu],
                                       ensure_ascii=False).encode()).hexdigest()

    def extraire(self, entree: dict) -> ResultatLLM:
        """Un tour : cache disque → appel API → contrôle de la réponse ; secours par règles en cas d'échec."""
        # sort_keys=True : même dict → même texte JSON → même clé de cache.
        contenu = json.dumps(entree, ensure_ascii=False, sort_keys=True)
        cle = self._cle_cache(contenu)
        fichier = self.cache / f"{cle[:20]}.json" if self.cache else None
        if fichier and fichier.exists():
            d = json.loads(fichier.read_text(encoding="utf-8"))
            return ResultatLLM(d["donnees"], "claude", cache=True)
        t0 = time.perf_counter()
        try:
            rep = self.client.beta.messages.create(
                model=self.modele,
                max_tokens=4000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",                       # repli serveur si refus
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": SCHEMA}},
                system=SYSTEME,
                messages=[{"role": "user", "content": contenu}],
            )
        except self.anthropic.APIStatusError as ex:          # 4xx / 5xx (après les essais du SDK)
            return self._secours(entree, f"API {ex.status_code}", t0)
        except self.anthropic.APIConnectionError:           # réseau, délai dépassé
            return self._secours(entree, "connexion", t0)
        ms = 1000 * (time.perf_counter() - t0)
        if rep.stop_reason != "end_turn":                    # refusal, max_tokens…
            r = self._secours(entree, f"stop_reason={rep.stop_reason}", t0)
            # L'appel a bien eu lieu (et a coûté des jetons) même si la réponse est inutilisable.
            r.appel_api, r.jetons_entree, r.jetons_sortie = True, rep.usage.input_tokens, rep.usage.output_tokens
            return r
        # next(générateur, défaut) : le texte du PREMIER bloc de type « text », ou "" s'il n'y en a pas.
        texte = next((b.text for b in rep.content if b.type == "text"), "")
        try:
            donnees = json.loads(texte)
        except json.JSONDecodeError:
            r = self._secours(entree, "JSON invalide", t0)
            r.appel_api = True
            return r
        if fichier:
            fichier.parent.mkdir(parents=True, exist_ok=True)
            fichier.write_text(json.dumps({"donnees": donnees}, ensure_ascii=False), encoding="utf-8")
        return ResultatLLM(donnees, "claude", appel_api=True, jetons_entree=rep.usage.input_tokens,
                           jetons_sortie=rep.usage.output_tokens, latence_ms=ms)

    def _secours(self, entree, raison, t0) -> ResultatLLM:
        """Résultat du moteur par règles, marqué avec la raison de l'échec de l'API."""
        r = self.secours.extraire(entree)
        r.erreur, r.latence_ms = raison, 1000 * (time.perf_counter() - t0)
        return r


# ---------------------------------------------------------------------------------------------
# Moteur Ollama (modèle LOCAL, gratuit : cahier des charges § 5 « ou modèle local (Ollama) »)
# ---------------------------------------------------------------------------------------------
class LLMOllama:
    """API HTTP locale d'Ollama (/api/chat) avec sortie structurée (`format` = schéma JSON).

    Bibliothèque standard seulement (urllib) : aucune dépendance de plus. Le modèle reste chargé
    30 min (keep_alive) : le 1er appel le charge (≈ 80 s mesurées), les suivants non.
    Réglages : OLLAMA_MODELE (llama3 par défaut), OLLAMA_URL (http://localhost:11434).
    """
    nom = "ollama"

    def __init__(self, modele: str | None = None, url: str | None = None, cache: Path | None = CACHE,
                 delai: float = 120.0):
        """Modèle et adresse du serveur Ollama (lus dans le .env), cache et délai maximal d'attente."""
        self.modele =modele or lire("OLLAMA_MODELE", "llama3")
        self.url = (url or lire("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.cache, self.delai = cache, delai
        self.secours = LLMRegles()

    def extraire(self, entree: dict) -> ResultatLLM:
        """Un tour via le serveur Ollama local (même JSON que Claude) ; secours par règles si échec."""
        import urllib.error
        import urllib.request
        contenu = json.dumps(entree, ensure_ascii=False, sort_keys=True)
        cle = hashlib.sha1(json.dumps(["ollama", self.modele, SYSTEME, contenu], ensure_ascii=False)
                           .encode()).hexdigest()
        fichier = self.cache / f"{cle[:20]}.json" if self.cache else None
        if fichier and fichier.exists():
            return ResultatLLM(json.loads(fichier.read_text(encoding="utf-8"))["donnees"], "ollama", cache=True)
        # Corps de la requête HTTP : stream=False → réponse en un seul bloc ; format=SCHEMA → JSON
        # contraint ; temperature=0 → réponse déterministe ; num_predict=400 → au plus 400 jetons produits.
        corps = {"model": self.modele, "stream": False, "format": SCHEMA, "keep_alive": "30m",
                 "options": {"temperature": 0, "num_predict": 400},
                 "messages": [{"role": "system", "content": SYSTEME}, {"role": "user", "content": contenu}]}
        req = urllib.request.Request(f"{self.url}/api/chat", json.dumps(corps).encode(),
                                     {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.delai) as f:
                rep = json.load(f)
        except (urllib.error.URLError, TimeoutError, OSError) as ex:      # serveur arrêté, délai…
            r = self.secours.extraire(entree)
            r.erreur, r.latence_ms = f"ollama: {type(ex).__name__}", 1000 * (time.perf_counter() - t0)
            return r
        ms = 1000 * (time.perf_counter() - t0)
        try:
            donnees = json.loads(rep["message"]["content"])
        except (KeyError, json.JSONDecodeError):                        # sortie tronquée (num_predict)
            r = self.secours.extraire(entree)
            r.erreur, r.appel_api, r.latence_ms = "JSON invalide", True, ms
            return r
        if fichier:
            fichier.parent.mkdir(parents=True, exist_ok=True)
            fichier.write_text(json.dumps({"donnees": donnees}, ensure_ascii=False), encoding="utf-8")
        return ResultatLLM(donnees, "ollama", appel_api=True, jetons_entree=rep.get("prompt_eval_count", 0),
                           jetons_sortie=rep.get("eval_count", 0), latence_ms=ms)


def creer_llm(moteur: str | None = None):
    """LLM_MOTEUR = claude · ollama · regles. Par défaut : claude si une clé est configurée, sinon regles."""
    moteur = moteur or lire("LLM_MOTEUR") or ("claude" if lire("LLM_API_KEY") or lire("ANTHROPIC_API_KEY")
                                               else "regles")
    # Le dict associe un nom à une CLASSE ; .get(…, LLMRegles) choisit la classe (règles par défaut)
    # et les () finaux créent l'objet.
    return {"claude": LLMClaude, "ollama": LLMOllama}.get(moteur, LLMRegles)()
