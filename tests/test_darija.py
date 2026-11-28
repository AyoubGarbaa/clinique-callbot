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
