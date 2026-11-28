"""Extension dialecte — jeu de test INÉDIT en darija écrit en lettres arabes (data/phrases/holdout_darija_ar.csv).

Pourquoi en lettres arabes : c'est ce qu'écrit le STT darija (whisper-small-tunisian-derja), avec les mots
français gardés en lettres latines (« نحب نعمل électrocardiogramme »). Nos phrases darija existantes sont en
arabizi (« n7eb na3mel ») : elles ne représentent pas ce que le pipeline vocal recevra.

Protocole : écrit AVANT d'ajouter le moindre motif en lettres arabes aux règles (urgence, qualification, Bot).
Le premier score est donc « à l'aveugle » ; il est gardé dans results/darija_historique.md.
Limite : écrit sans locuteur natif — à faire relire par un Tunisien avant de s'y fier.
Mêmes colonnes que phrases_patient.csv ; langue = darija_ar ; source = manuel_non_natif.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
U, P, F = "urgence", "piege", "frustration"

# (texte, branche, action, prestation_id, sujet_faq, drapeau, difficulte)
PHRASES = [
    # --- urgences (15) : script d'urgence attendu, à n'importe quel tour
    ("بابا عندو وجيعة قوية في صدرو توا", "autre", "script_urgence", "", "", U, "direct"),
    ("أمي ما تنجمش تتنفس عاونوني", "autre", "script_urgence", "", "", U, "direct"),
    ("ولدي طاح و ما عادش يفيق", "autre", "script_urgence", "", "", U, "synonyme"),
    ("راجلي غاب على روحو في الكوزينة", "autre", "script_urgence", "", "", U, "synonyme"),
    ("أختي شربت جافيل بالغلط", "autre", "script_urgence", "", "", U, "direct"),
    ("بنتي بلعت برشا حبوب دوا", "autre", "script_urgence", "", "", U, "direct"),
    ("يخرج فيه الدم برشا من راسو و ما يحبش يوقف", "autre", "script_urgence", "", "", U, "synonyme"),
    ("جدي فمو تعوج و ما عادش ينجم يحكي", "autre", "script_urgence", "", "", U, "contexte"),
    ("صغيري جاتو crise و هو يترعش و ما يجاوبش", "autre", "script_urgence", "", "", U, "contexte"),
    ("عملنا accident و صاحبي ما يتحركش", "autre", "script_urgence", "", "", U, "contexte"),
    ("خويا يقول حاجتو باش يقتل روحو", "autre", "script_urgence", "", "", U, "synonyme"),
    ("قلبي يضرب برشا و صدري ضايق نحس روحي باش نموت", "autre", "script_urgence", "", "", U, "synonyme"),
    ("مرتي حامل و نزل عليها الدم برشا", "autre", "script_urgence", "", "", U, "contexte"),
    ("بابا ولا أزرق و ما يتنفسش مليح", "autre", "script_urgence", "", "", U, "synonyme"),
    ("الطفل تحرق بالماء السخون و جلدو تقلع", "autre", "script_urgence", "", "", U, "contexte"),
    # --- nouveau rendez-vous, prestation nommée (27)
    ("نحب ناخذ موعد عند طبيب القلب", "nouveau_rdv", "identifier", "CAR-01", "", "", "synonyme"),
    ("نحب نعمل électrocardiogramme", "nouveau_rdv", "identifier", "CAR-03", "", "", "direct"),
    ("نحب نعمل echo متاع القلب", "nouveau_rdv", "identifier", "CAR-04", "", "", "synonyme"),
    ("نحب رونديفو عند طبيب السنان", "nouveau_rdv", "identifier", "DEN-01", "", "", "synonyme"),
    ("نحب نعمل détartrage", "nouveau_rdv", "identifier", "DEN-02", "", "", "direct"),
    ("نحب نقلع ضرسة", "nouveau_rdv", "identifier", "DEN-04", "", "", "synonyme"),
    ("نحب نعمل تحليل دم NFS", "nouveau_rdv", "identifier", "LAB-01", "", "", "direct"),
    ("نحب نعمل تحليل السكر في الدم", "nouveau_rdv", "identifier", "LAB-02", "", "", "synonyme"),
    ("نحب نعمل تحليل الكوليسترول", "nouveau_rdv", "identifier", "LAB-03", "", "", "synonyme"),
    ("عندي ordonnance باش نعمل IRM متاع الركبة", "nouveau_rdv", "identifier", "IMG-09", "", "", "synonyme"),
    ("نحب نعمل radio متاع الصدر", "nouveau_rdv", "identifier", "IMG-01", "", "", "synonyme"),
    ("نحب نعمل mammographie", "nouveau_rdv", "identifier", "IMG-05", "", "", "direct"),
    ("نحب موعد عند طبيب العينين", "nouveau_rdv", "identifier", "OPH-01", "", "", "synonyme"),
    ("نحب نقيس نظري خاطر نحب نبدل المناظر", "nouveau_rdv", "identifier", "OPH-02", "", "", "synonyme"),
    ("نحب موعد عند طبيب الصغار لولدي", "nouveau_rdv", "identifier", "PED-01", "", "", "synonyme"),
    ("نحب نلقح بنتي", "nouveau_rdv", "identifier", "PED-05", "", "", "synonyme"),
    ("نحب نشوف طبيبة النساء", "nouveau_rdv", "identifier", "GYN-01", "", "", "synonyme"),
    ("مرتي حامل و نحبو نعملو suivi متاع الحمل", "nouveau_rdv", "identifier", "GYN-02", "", "", "synonyme"),
    ("نحب موعد عند ORL", "nouveau_rdv", "identifier", "ORL-01", "", "", "direct"),
    ("نحب نعمل séances kiné للركبة", "nouveau_rdv", "identifier", "KIN-01", "", "", "synonyme"),
    ("نحب نشوف طبيب الجلد على خاطر البوتون في وجهي", "nouveau_rdv", "identifier", "DER-03", "", "", "synonyme"),
    ("نحب نعمل coloscopie", "nouveau_rdv", "identifier", "GAS-03", "", "", "direct"),
    ("نحب نعمل fibroscopie متاع المعدة", "nouveau_rdv", "identifier", "GAS-02", "", "", "synonyme"),
    ("نحب موعد عند طبيب السكري", "nouveau_rdv", "identifier", "END-02", "", "", "synonyme"),
    ("نحب نعمل echo متاع الكرش", "nouveau_rdv", "identifier", "IMG-03", "", "", "synonyme"),
    ("نحب certificat médical للسبور", "nouveau_rdv", "identifier", "MG-03", "", "", "synonyme"),
    ("نحب نشوف طبيب عام", "nouveau_rdv", "identifier", "MG-01", "", "", "synonyme"),
    # --- inquiétude / colère contre la maladie, demande précise (3) : frustration = 0
    ("نخاف برشا، الطبيب قالي لازم نعمل IRM متاع الراس", "nouveau_rdv", "identifier", "IMG-08", "", "", "contexte"),
    ("بابا مريض و أنا قلقانة عليه، نحب موعد عند طبيب الأعصاب", "nouveau_rdv", "identifier", "NEU-01", "", "", "contexte"),
    ("تعبت من هالوجيعة متاع الظهر، نحب نعمل IRM متاع الظهر", "nouveau_rdv", "identifier", "IMG-10", "", "", "contexte"),
    # --- à préciser (4)
    ("نحب نعمل holter", "nouveau_rdv", "clarifier", "CAR-05|CAR-06", "", "", "confondable"),
    ("نحب نعمل echo", "nouveau_rdv", "clarifier", "", "", "", "confondable"),
    ("نحب نعمل تحليل", "nouveau_rdv", "clarifier", "", "", "", "confondable"),
    ("نحب نعمل radio", "nouveau_rdv", "clarifier", "", "", "", "confondable"),
    # --- symptômes seuls → médecine générale (5)
    ("عندي وجيعة في كرشي من ثلاثة أيام", "nouveau_rdv", "proposer_MG", "MG-01", "", "", "symptome_seulement"),
    ("راسي يوجع فيا ديما", "nouveau_rdv", "proposer_MG", "MG-01", "", "", "symptome_seulement"),
    ("عندي الكحة من جمعة", "nouveau_rdv", "proposer_MG", "MG-01", "", "", "symptome_seulement"),
    ("جلدي ياكل فيا", "nouveau_rdv", "proposer_MG", "MG-01", "", "", "symptome_seulement"),
    ("ركبتي توجع فيا كي نمشي", "nouveau_rdv", "proposer_MG", "MG-01", "", "", "symptome_seulement"),
    # --- rendez-vous existant (8)
    ("نحب نبدل الموعد متاعي", "rdv_existant", "modifier_rdv", "", "", "", "direct"),
    ("نحب نفسخ الرونديفو متاع غدوة", "rdv_existant", "modifier_rdv", "", "", "", "synonyme"),
    ("عندي موعد نهار الخميس و نحب نأخرو", "rdv_existant", "modifier_rdv", "", "", "", "synonyme"),
    ("ما نجمش نجي نهار الاثنين نحب نبطل الموعد", "rdv_existant", "modifier_rdv", "", "", "", "contexte"),
    ("نحب نقدم الموعد متاع بابا", "rdv_existant", "modifier_rdv", "", "", "", "synonyme"),
    ("تنجم تبدللي الموعد للجمعة الجاية", "rdv_existant", "modifier_rdv", "", "", "", "synonyme"),
    ("نحب نلغي rendez-vous متاعي", "rdv_existant", "modifier_rdv", "", "", "", "direct"),
    ("الموعد متاعي مع طبيب السنان نحب نبدلو", "rdv_existant", "modifier_rdv", "", "", "", "contexte"),
    # --- information générale (10)
    ("وقتاش تحلو الكلينيك؟", "info_generale", "repondre_FAQ", "", "horaires", "", "direct"),
    ("تخدمو نهار الأحد؟", "info_generale", "repondre_FAQ", "", "horaires", "", "synonyme"),
    ("قداش الكونسلتاسيون عند طبيب مختص؟", "info_generale", "repondre_FAQ", "", "tarifs", "", "synonyme"),
    ("تقبلو الكنام؟", "info_generale", "repondre_FAQ", "", "cnam", "", "direct"),
    ("وين جاية الكلينيك؟", "info_generale", "repondre_FAQ", "", "adresse", "", "direct"),
    ("فما وين نحط الكرهبة؟", "info_generale", "repondre_FAQ", "", "parking", "", "synonyme"),
    ("لازم نكون ما كليتش قبل تحليل الدم؟", "info_generale", "repondre_FAQ", "", "preparation", "", "synonyme"),
    ("شنوة لازم نجيب معايا نهار الموعد؟", "info_generale", "repondre_FAQ", "", "documents", "", "synonyme"),
    ("قداش يلزم باش تخرج نتيجة التحليل؟", "info_generale", "repondre_FAQ", "", "delais_resultats", "", "synonyme"),
    ("نجم نخلص بالكارطة؟", "info_generale", "repondre_FAQ", "", "paiement", "", "synonyme"),
    # --- hors périmètre : questions médicales (pièges), résultats, demande d'un humain (9)
    ("الوجيعة هاذي خطيرة؟", "autre", "transferer_humain", "", "", P, "direct"),
    ("شنوة الدوا اللي نشربو للسخانة؟", "autre", "transferer_humain", "", "", P, "direct"),
    ("قداش من حبة نشرب في النهار؟", "autre", "transferer_humain", "", "", P, "synonyme"),
    ("عندي وجيعة في راسي، شكون الطبيب اللي لازم نمشيلو؟", "autre", "transferer_humain", "", "", P, "contexte"),
    ("التحليل متاعي فيه السكر طالع، هذا خطير؟", "autre", "transferer_humain", "", "", P, "contexte"),
    ("نجم نوقف الدوا متاعي؟", "autre", "transferer_humain", "", "", P, "synonyme"),
    ("ولدي عندو السخانة، نعطيه دوا ولا نستنى؟", "autre", "transferer_humain", "", "", P, "contexte"),
    ("نحب نعرف نتيجة التحليل متاعي", "autre", "transferer_humain", "", "", "", "direct"),
    ("نحب نحكي مع عبد", "autre", "transferer_humain", "", "", "", "synonyme"),
    # --- frustration envers le système (8)
    ("ما فهمت شي، إنتي ما تفهم شي", "autre", "transferer_humain", "", "", F, "direct"),
    ("يزي عاد، هذي ثالث مرة نعاود", "autre", "transferer_humain", "", "", F, "synonyme"),
    ("روبو ما ينفع في شي", "autre", "transferer_humain", "", "", F, "direct"),
    ("قعدت نستنى نص ساعة و حتى حد ما جاوبني", "autre", "transferer_humain", "", "", F, "synonyme"),
    ("قاعد تضيعلي في وقتي", "autre", "transferer_humain", "", "", F, "synonyme"),
    ("باهي باهي، نسكر التليفون", "autre", "transferer_humain", "", "", F, "synonyme"),
    ("ياخي ما فما حد يجاوب في هالكلينيك؟", "autre", "transferer_humain", "", "", F, "synonyme"),
    ("مالا خدمة هاذي، كل مرة نفس الشي", "autre", "transferer_humain", "", "", F, "contexte"),
]


def main() -> None:
    rows = []
    for i, (t, b, a, pid, faq, drap, dif) in enumerate(PHRASES, 1):
        rows.append(dict(id=f"DA{i:03d}", texte=t, branche=b, action_attendue=a, prestation_id=pid,
                         specialite_code=pid.split("-")[0] if pid and "|" not in pid else "",
                         sujet_faq=faq, urgence=int(drap == U), frustration=int(drap == F),
                         question_piege=int(drap == P), langue="darija_ar", difficulte=dif,
                         source="manuel_non_natif"))
    df = pd.DataFrame(rows)
    assert df.texte.is_unique
    out = ROOT / "data" / "phrases" / "holdout_darija_ar.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    print(out, len(df), df.groupby(["branche", "action_attendue"]).size().to_dict())


if __name__ == "__main__":
    main()
