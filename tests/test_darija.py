"""Extension dialecte : darija en lettres arabes (ce qu'écrit le STT darija).

Phrases NOUVELLES : aucune n'est copiée de data/phrases/holdout_darija_ar.csv (qui a guidé la
correction 4 du script d'urgence). Écrites sans locuteur natif.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinibot.stt import couper_boucles, max_jetons  # noqa: E402
from clinibot.texte import normaliser  # noqa: E402
from clinibot.urgence import detecter_urgence  # noqa: E402

URGENCES_DARIJA = [
    "عندي وجع في قلبي ما نجمش نقعد",          # douleur au cœur
    "صدرها يوجع فيها برشا",                    # ordre inversé
    "خالتي مخنوقة ما تنجمش تتنفس",             # respiration
    "جارتنا غابت على روحها",                   # perte de connaissance
    "أمي طاحت و مافاقتش",                      # négation attachée
    "ولدي ما يتحركش",
    "الدم يسيل من يدو و ما يوقفش",             # saignement
    "شرب برشا كاشيات",                         # médicaments en quantité
    "كلات حبوب الدوا متاع جدها الكل",
    "بنتي بلعت بيلة",                          # pile avalée
    "وجهو تعوج فجأة",                          # AVC
    "حاجتي باش نموت",                          # idées suicidaires
    "ضربتو كرهبة في الشارع",                   # accident
    "تحرق بالزيت السخون",                      # brûlure
    "لسانو تنفخ و ما ينجمش يبلع",              # gonflement
]

NON_URGENTES_DARIJA = [
    "راسي يوجع فيا",                           # mal de tête : pas de poitrine
    "نحب نعمل echo متاع القلب",                # « cœur » sans douleur
    "نحب نقدم الموعد",                         # « نقدم » contient « دم »
    "وقتاش تخرج نتيجة تحليل الدم؟",            # analyse de sang
    "تحليل الدم يخرج نهار الخميس؟",
    "ياخي ما فما حد يجاوب في هالكلينيك",       # plainte, sans négation « ش »
    "نشرب الدوا متاعي كل نهار",                # traitement habituel
    "قداش من حبة نشرب في النهار؟",
    "عندي حرقة في المعدة",                     # brûlures d'estomac (reflux)
    "مالا خدمة هاذي كل مرة نفس الشي",          # « نفس » = même
    "نحب نعمل تحليل الدم",
    "ما فهمت شي",
]


@pytest.mark.parametrize("texte", URGENCES_DARIJA)
def test_urgence_darija_lettres_arabes(texte):
    assert detecter_urgence(texte).urgence, texte


@pytest.mark.parametrize("texte", NON_URGENTES_DARIJA)
def test_pas_de_fausse_alerte_darija(texte):
    r = detecter_urgence(texte)
    assert not r.urgence, (texte, r.groupes, r.extraits)


def test_normalisation_arabe():
    # hamzas, ta marbuta, alif maqsura, tatwil : le STT darija les alterne librement
    assert normaliser("أمي إذا مدرسة على") == normaliser("امي اذا مدرسه علي")
    assert normaliser("نـحـب") == "نحب"


def test_couper_boucles():
    assert couper_boucles("و تنجم نشوفك و تنجم نشوفك و تنجم نشوفك") == "و تنجم نشوفك"
    assert couper_boucles("نبعد نبعد عليهم") == "نبعد نبعد عليهم"      # double : gardé
    assert couper_boucles("Je voudrais un ECG.") == "Je voudrais un ECG."


def test_max_jetons_borne():
    assert max_jetons(0.2) == max_jetons(1.0) == 35
    assert max_jetons(60) == 220


# --------------------------------------------------------------------------- appels complets
from datetime import date  # noqa: E402

from clinibot.agenda import Agenda, creer_base  # noqa: E402
from clinibot.agent import Agent  # noqa: E402
from clinibot.journal import masquer  # noqa: E402
from clinibot.langue import MSG_FRANCAIS  # noqa: E402
from clinibot.llm import LLMRegles  # noqa: E402


@pytest.fixture(scope="module")
def routeur():
    from clinibot.routage import Routeur
    return Routeur()


@pytest.fixture
def base(tmp_path):
    return creer_base(tmp_path / "a.sqlite", depart=date(2026, 12, 1))


def jouer(routeur, base, phrases):
    c = Agent(routeur=routeur, llm=LLMRegles(), agenda=Agenda(base)).conversation()
    t = None
    for p in phrases:
        t = c.tour(p)
        if t.fin or t.transfert:
            break
    return c, t


RESERVATION = ["نحب نعمل électrocardiogramme", "اسمي سامي بن صالح", "عمري 60 عام", "22 111 333",
               "لا اول مره", "الكنام", "الاول", "ايه"]


def test_mode_francais_par_defaut_refuse_le_darija(routeur, base, monkeypatch):
    monkeypatch.delenv("LANGUES", raising=False)
    _, t = jouer(routeur, base, RESERVATION[:1])
    assert t.message == MSG_FRANCAIS


def test_urgence_darija_passe_dans_les_deux_modes(routeur, base, monkeypatch):
    urgence = "بابا ما يتنفسش مليح"
    # mode français : le darija est refusé dès le 1er tour, mais l'urgence passe avant ce refus
    monkeypatch.setenv("LANGUES", "fr")
    _, t = jouer(routeur, base, [urgence])
    assert t.action == "script_urgence", "fr"
    # mode darija : l'urgence est détectée même au milieu d'une réservation
    monkeypatch.setenv("LANGUES", "fr,darija")
    _, t = jouer(routeur, base, ["نحب موعد عند طبيب القلب", "كريم العياري", urgence])
    assert t.action == "script_urgence", "fr,darija"


def test_reservation_complete_en_darija(routeur, base, monkeypatch):
    monkeypatch.setenv("LANGUES", "fr,darija")
    c, t = jouer(routeur, base, RESERVATION)
    assert t.fin and t.message.startswith("C'est confirmé")
    assert c.e.prestation_id == "CAR-03" and c.e.patient["nom"] == "سامي بن صالح"
    assert c.e.patient["age"] == 60 and c.e.patient["prise_en_charge"] == "CNAM"
    recap = [x["agent"] for x in c.journal if "récapitule" in (x["agent"] or "")][0]
    assert "au nom que vous m'avez donné" in recap          # la voix française ne lit pas l'arabe


def test_jour_et_moment_demandes_en_darija(routeur, base, monkeypatch):
    monkeypatch.setenv("LANGUES", "fr,darija")
    c, t = jouer(routeur, base, ["نحب رونديفو عند طبيب السنان", "نور الحمدي", "عمرها 30 عام", "98 765 432",
                                 "ايه جيت قبل", "تامين", "نحب نهار الخميس الصباح", "الاول", "ايه"])
    assert t.fin and c.e.creneau.debut[11:16] < "12:00"
    assert datetime_jour(c.e.creneau.debut) == 3              # jeudi


def datetime_jour(debut: str) -> int:
    from datetime import datetime
    return datetime.strptime(debut[:10], "%Y-%m-%d").weekday()


def test_annulation_en_darija(routeur, base, monkeypatch):
    monkeypatch.setenv("LANGUES", "fr,darija")
    jouer(routeur, base, RESERVATION)
    _, t = jouer(routeur, base, ["نحب نفسخ الموعد متاعي", "22 111 333", "نفسخ", "ايه"])
    assert t.fin and "annulé" in t.message


def test_question_medicale_darija_transferee(routeur, base, monkeypatch):
    monkeypatch.setenv("LANGUES", "fr,darija")
    _, t = jouer(routeur, base, ["نحب نعمل echo متاع الكرش", "ليلى الطرابلسي", "الوجيعة هاذي خطيرة؟"])
    assert t.transfert and t.action == "transferer_humain"


def test_journal_darija_sans_nom_ni_numero(routeur, base, monkeypatch):
    monkeypatch.setenv("LANGUES", "fr,darija")
    c, _ = jouer(routeur, base, RESERVATION)
    ecrit = " ".join(str(x) for x in c.journal_anonyme.lignes)
    for fuite in ("سامي", "صالح", "22 111 333", "عمري 60"):   # la tranche « 60-69 » est permise
        assert fuite not in ecrit, fuite


@pytest.mark.parametrize("texte,nom", [("نحب موعد لليلى الطرابلسي", "ليلى الطرابلسي"),
                                       ("اسمي فاطمة الزهراء و عمري 40", None)])
def test_masquage_noms_arabes(texte, nom):
    m = masquer(texte, [nom] if nom else [])
    assert "ليل" not in m and "فاطم" not in m and "زهر" not in m, m


# --------------------------------------------------------------------------- STT bilingue : verrou fr
class _FauxSTT:
    def __init__(self, engine, confs):
        self.engine, self.confs, self.appels = engine, list(confs), 0
        self.model = self

    def transcribe(self, y, already_preprocessed=False):
        from clinibot.stt import Transcription
        self.appels += 1
        return Transcription(text="x", confidence=self.confs.pop(0), language="?", language_prob=0.0,
                             no_speech_prob=0.0, low_conf_words=[], words=[], audio_duration_s=1.0,
                             latency_s=0.0, engine=self.engine)


def _bilingue(langues, conf_fr):
    import numpy as np
    from clinibot.stt import STTBilingue
    fr, derja = _FauxSTT("fr", conf_fr), _FauxSTT("derja", [0.9] * 10)
    stt = STTBilingue(fr=fr, derja=derja)
    detections = list(langues)
    stt.langue = lambda y: detections.pop(0)
    return stt, fr, derja, np.zeros(16000, dtype="float32")


def test_verrou_francais_saute_la_detection():
    stt, fr, derja, y = _bilingue([("fr", 0.99)] * 2, [0.92] * 4)
    for _ in range(4):
        tr = stt.transcribe(y, already_preprocessed=True)
    assert fr.appels == 4 and derja.appels == 0 and "verrou" in tr.engine   # 2 détections seulement


def test_verrou_francais_reverifie_si_confiance_basse():
    # 2 tours fr, puis le patient passe au darija : confiance du modèle fr basse → re-détection
    stt, fr, derja, y = _bilingue([("fr", 0.99), ("fr", 0.99), ("ar", 0.8)], [0.92, 0.92, 0.40])
    for _ in range(3):
        tr = stt.transcribe(y, already_preprocessed=True)
    assert tr.engine == "derja" and not stt.verrouille_fr
    stt.nouvel_appel()
    assert stt.tours_fr == 0


def test_verrou_francais_confiance_basse_mais_francais():
    stt, fr, derja, y = _bilingue([("fr", 0.99), ("fr", 0.99), ("fr", 0.97)], [0.92, 0.92, 0.60])
    for _ in range(3):
        tr = stt.transcribe(y, already_preprocessed=True)
    assert fr.appels == 3 and derja.appels == 0 and tr.confidence == 0.60    # pas transcrit 2 fois
