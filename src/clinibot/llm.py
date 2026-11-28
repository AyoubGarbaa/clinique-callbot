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

_NUL = lambda t: {"type": [t, "null"]}  # noqa: E731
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
_TEL = re.compile(r"(?:\+|00)?(?:216[ .,-]?)?((?:\d[ .,-]?){8})(?!\d)")
_AGE = re.compile(r"\b(\d{1,3}) ?(?:ans?|sna|3am|3ام|عام|سنه|سنين)\b")
_AGE_AR = re.compile(r"\b(?:عمري|عمرو|عمرها|عمره) (?:\w+ )?(\d{1,3})\b")   # « عمرو 45 »
_NOMBRE = re.compile(r"^\D*(\d{1,3})\D*$")
_OUI = re.compile(r"\b(?:oui|ouais|ouai|d accord|dac|ok|okay|parfait|exactement|exact|c est ca|c est bon|"
                  r"bien sur|volontiers|tout a fait|confirme|je confirme|ey|eyh|eyy|ih|iyeh|behi|mrigel|"
                  r"sa7a|n3am|na3am|نعم|ايه|اي|ايوه|باهي|مريقل|صحيح|اكيد|بالطبيعه)\b")
_NON = re.compile(r"\b(?:non|nan|pas du tout|jamais|aucun|aucune|lala|lele|mouch|mech|لا|لالا|موش|مش|ابدا)\b")
_NON_COURT = re.compile(r"(?:la|le)(?: (?:la|le|merci|chokran|non))*")   # dialecte « la » = non, seul
_NOUVEAU = re.compile(r"\b(?:premiere fois|1ere fois|nouveau|nouvelle|jamais venue?|awel marra|"
                      r"awwel marra|ma jitech|ma jitch|اول مره|عمري ما جيت|ما جيتش|ماجيتش)\b")
_ANCIEN = re.compile(r"\b(?:deja (?:venue?|suivie?|patiente?|client\w*)|deja|ancien\w*|suivie? chez vous|"
                     r"dossier|jit 9bal|jit qbal|deja jit|جيت قبل|جيت (?:\w+ )?مره|عندي ملف|ديجا)\b")
_CNAM = re.compile(r"\b(?:cnam|caisse|carnet de soins|ce ?nam|(?:ال)?كنام|كارني)\b")
_ASSUR = re.compile(r"\b(?:assurance\w*|mutuelle\w*|assurances?|(?:ال)?تامين|اسيرانس|(?:ال)?اسورانس)\b")
_SANS = re.compile(r"\b(?:sans|payant|je paie|je paye|cash|especes|moi meme|nkhales|n5ales|n5alles|"
                   r"privee?|rien|نخلص|كاش|من جيبي|بلاش)\b")
_ANNULER = re.compile(r"\b(?:annul\w*|nalghi|nfasakh|n?fasa5|supprim\w*|\w*(?:نفسخ|نبطل|نلغي|فسخ|بطل|الغي)\w*)\b")
_REPORTER = re.compile(r"\b(?:report\w*|decal\w*|deplac\w*|chang\w*|modifi\w*|nbadel|n2akher|n2a5er|"
                       r"autre (?:date|jour)|\w*(?:نبدل|تبدل|ناخر|نوخر|تاخر|نقدم|تقدم)\w*|نهار اخر)\b")
_ORDINAUX = [
    (1, re.compile(r"\b(?:premier|premiere|1er|1ere|1|loul|lowel|lowla|el loul|le 1|(?:ال)?اول|(?:ال)?اولي|اللول|لول)\b")),
    (2, re.compile(r"\b(?:deuxieme|second|seconde|2eme|2e|deux|2|theni|thenya|ethani|(?:ال)?ثاني|(?:ال)?ثانيه)\b")),
    (3, re.compile(r"\b(?:troisieme|3eme|3e|trois|3|theleth|thelth|ethaleth|dernier|derniere"
                   r"|(?:ال)?ثالث|(?:ال)?ثالثه|(?:ال)?لخر|(?:ال)?اخر)\b")),
]
_INTRO_NOM_AR = re.compile(r"^(?:(?:اسمي|اسمو|اسمها|انا|نا|بنتي|ولدي|اسم)\s+)+(.+)")
_ARABE = re.compile(r"[؀-ۿ]")
_INTRO_NOM = re.compile(r"^(?:(?:bonjour|oui|alors|je m appelle|je suis|mon nom (?:est|c est)|c est|nom|"
                        r"ismi|esmi|ana|madame|monsieur|mme|m)\s+)+(.+)")
_NOM_SEUL = re.compile(r"[A-ZÀ-Ý][a-zà-ÿ'-]+(?: (?:Ben|ben|Bel|bel|El|el|[A-ZÀ-Ý][a-zà-ÿ'-]+)){1,3}")
_JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
# darija (lettres arabes, normalisé) ; vendredi exige « نهار » (« جمعه » seul = une semaine)
_JOURS_AR = {"lundi": r"(?:نهار )?(?:ال)?اثنين", "mardi": r"(?:نهار )?(?:ال)?(?:ثلاثاء|ثلاثا)",
             "mercredi": r"(?:نهار )?(?:ال)?(?:اربعاء|اربعا)", "jeudi": r"(?:نهار )?(?:ال)?خميس",
             "vendredi": r"نهار (?:ال)?جمعه", "samedi": r"(?:نهار )?(?:ال)?سبت", "dimanche": r"(?:نهار )?(?:ال)?احد"}


_INTRO_EXPLICITE = re.compile(r"(?i)(?:je m'appelle|je m appelle|mon nom (?:est|c'est)|il s'appelle|"
                              r"elle s'appelle|ismi|esmi|ismou|ismha)\s+([A-Za-zÀ-ÿ' -]+?)"
                              r"(?=\s*(?:[,.;!?]|$|\bj'ai\b|\bet\b|\bmon\b|\bil a\b|\belle a\b))")
# mots courants : une réponse qui en contient n'est pas un nom (« je suis déjà venue »)
_MOTS_COURANTS = set("je j suis c est pour ma mon ma mes fille fils pere mere deja venu venue oui non "
                     "le la les un une de du des a au pas rien merci elle il on nous vous premiere fois "
                     "bonjour d accord ok euh sais plus "
                     # mots des autres champs : « assurance » n'est pas un nom
                     "cnam caisse assurance assurances mutuelle sans payant cash ans sna "
                     "premier deuxieme troisieme annuler reporter".split())


def _nom_arabe(brut: str, q: str | None) -> str | None:
    """Extension dialecte : nom écrit en lettres arabes par le STT darija (« اسمي محمد بن صالح »).
    Seulement quand le nom est demandé, ou annoncé par « اسمي / اسمو ». Gardé tel quel (pas de
    translittération) : l'opérateur le lit, et le journal le masque comme un autre nom."""
    t = re.sub(r"[^\w\s]", " ", brut).strip()
    m = _INTRO_NOM_AR.match(normaliser(t))
    if not m and q != "nom":
        return None
    mots = (m.group(1) if m else normaliser(t)).split()
    if not 1 <= len(mots) <= 4 or any(_ARABE.search(w) is None for w in mots):
        return None
    if any(w in {"موعد", "نحب", "عندي", "ايه", "لا", "باهي", "كنام", "تامين"} for w in mots):
        return None
    return " ".join(mots)


def _nom(brut: str, q: str | None) -> str | None:
    if _ARABE.search(brut):
        return _nom_arabe(brut, q)
    m = _INTRO_EXPLICITE.search(brut)
    if m:
        cand = m.group(1).strip(" -'")
    elif q == "nom":
        m = _INTRO_NOM.search(normaliser(brut))      # « bonjour, c'est Leila Trabelsi »
        mots_brut = re.sub(r"[^A-Za-zÀ-ÿ' -]", " ", brut).split()
        cand = " ".join(mots_brut[-len(m.group(1).split()):]) if m else " ".join(mots_brut)
    elif q not in ("telephone", "age") and _NOM_SEUL.fullmatch(brut.strip(" .,!")):
        cand = brut.strip(" .,!")                   # « Adam Jaziri » dit à un autre moment
    elif m := re.match(rf"({_NOM_SEUL.pattern})\s*,", brut.strip()):
        cand = m.group(1)                           # « Yasmine Gharbi, elle a 4 ans, … »
    else:
        return None
    mots = cand.split()
    if not 1 <= len(mots) <= 4 or any(normaliser(w) in _MOTS_COURANTS for w in mots):
        return None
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
            total = 80 if m.startswith("vingt") and total == 4 else total + _DIZAINES[m]
            vu = True
        elif m == "cent":
            total, vu = (total or 1) * 100, True
        elif m == "et" and vu:
            continue
        elif vu:
            break
    return total if vu else None


def _telephone(t: str) -> str | None:
    m = _TEL.search(t)
    return re.sub(r"\D", "", m.group(1)) if m else None


class LLMRegles:
    nom = "regles"

    def extraire(self, entree: dict) -> ResultatLLM:
        brut = entree["texte"]
        t = normaliser(brut)
        q = entree.get("champ_attendu")
        e = dict.fromkeys(SCHEMA["properties"]["entites"]["required"])
        e["telephone"] = _telephone(brut)
        sans_tel = _TEL.sub(" ", brut)
        m = _AGE.search(normaliser(sans_tel)) or _AGE_AR.search(normaliser(sans_tel))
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
        e["prise_en_charge"] = ("CNAM" if _CNAM.search(t) else "assurance" if _ASSUR.search(t)
                                else "sans" if q == "prise_en_charge" and _SANS.search(t) else None)
        if _ANNULER.search(t):
            e["action_rdv"] = "annuler"
        elif _REPORTER.search(t):
            e["action_rdv"] = "reporter"
        oui, non = bool(_OUI.search(t)), bool(_NON.search(t) or _NON_COURT.fullmatch(t))
        if oui != non:
            e["oui_non"] = "oui" if oui else "non"
        if q == "nouveau_patient" and e["nouveau_patient"] is None and e["oui_non"]:
            # question posée : « Êtes-vous déjà venu à la clinique ? »
            e["nouveau_patient"] = e["oui_non"] == "non"
        if entree.get("creneaux_proposes"):
            for i, c in enumerate(entree["creneaux_proposes"], 1):
                jour = normaliser(c).split()[0]
                ar = _JOURS_AR.get(jour)
                if jour in _JOURS and (re.search(rf"\b{jour}\b", t) or (ar and re.search(rf"\b{ar}\b", t))):
                    e["choix_creneau"] = i
                    break
            else:
                for k, rx in _ORDINAUX:
                    if k <= len(entree["creneaux_proposes"]) and rx.search(t):
                        e["choix_creneau"] = k
                        break
        prest = None
        cands = entree.get("candidats") or []
        if cands:
            scores = [(fuzz.partial_ratio(normaliser(c["nom"]), t), c["id"]) for c in cands]
            best = max(scores)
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
    nom = "claude"

    def __init__(self, modele: str | None = None, effort: str | None = None, cache: Path | None = CACHE,
                 cle: str | None = None):
        import anthropic
        self.anthropic = anthropic
        cle = cle or lire("LLM_API_KEY")
        self.client = anthropic.Anthropic(api_key=cle, max_retries=1, timeout=20.0) if cle \
            else anthropic.Anthropic(max_retries=1, timeout=20.0)
        self.modele = modele or lire("LLM_MODELE", MODELE_DEFAUT)
        self.effort = effort or lire("LLM_EFFORT", "low")
        self.cache = cache
        self.secours = LLMRegles()

    def _cle_cache(self, contenu: str) -> str:
        return hashlib.sha1(json.dumps([self.modele, self.effort, SYSTEME, contenu],
                                       ensure_ascii=False).encode()).hexdigest()

    def extraire(self, entree: dict) -> ResultatLLM:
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
            r.appel_api, r.jetons_entree, r.jetons_sortie = True, rep.usage.input_tokens, rep.usage.output_tokens
            return r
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
        self.modele = modele or lire("OLLAMA_MODELE", "llama3")
        self.url = (url or lire("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.cache, self.delai = cache, delai
        self.secours = LLMRegles()

    def extraire(self, entree: dict) -> ResultatLLM:
        import urllib.error
        import urllib.request
        contenu = json.dumps(entree, ensure_ascii=False, sort_keys=True)
        cle = hashlib.sha1(json.dumps(["ollama", self.modele, SYSTEME, contenu], ensure_ascii=False)
                           .encode()).hexdigest()
        fichier = self.cache / f"{cle[:20]}.json" if self.cache else None
        if fichier and fichier.exists():
            return ResultatLLM(json.loads(fichier.read_text(encoding="utf-8"))["donnees"], "ollama", cache=True)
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
    return {"claude": LLMClaude, "ollama": LLMOllama}.get(moteur, LLMRegles)()
