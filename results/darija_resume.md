# Extension dialecte — routeur sur le darija en lettres arabes

Généré par `scripts/eval_darija.py` sur `data/phrases/holdout_darija_ar.csv` (89 phrases écrites sans locuteur natif, à faire relire). La 1re ligne de l'historique est le score à l'aveugle ; les suivantes sont optimistes (le jeu a guidé les corrections).

## Historique

| date             | etiquette   | urgences   | fausses_alertes_darija   | fausses_alertes_fr   | pieges_transferes   | frustrations_transferees   | top1_prestation   | action_correcte   |
|:-----------------|:------------|:-----------|:-------------------------|:---------------------|:--------------------|:---------------------------|:------------------|:------------------|
| 2026-11-28 00:11 | aveugle     | 4/15       | 0/74                     | 0/338                | 5/7                 | 7/8                        | 4/30              | 23/89             |
| 2026-11-28 00:15 | urgence_c4  | 15/15      | 0/74                     | 0/338                | 5/7                 | 7/8                        | 4/30              | 34/89             |
| 2026-11-28 00:20 | urgence_c4  | 15/15      | 0/74                     | 0/338                | 5/7                 | 7/8                        | 4/30              | 34/89             |

## Par action attendue (dernière exécution)

| attendue          |   n |   corrects |
|:------------------|----:|-----------:|
| clarifier         |   4 |          1 |
| identifier        |  30 |          4 |
| modifier_rdv      |   8 |          0 |
| proposer_MG       |   5 |          0 |
| repondre_FAQ      |  10 |          0 |
| script_urgence    |  15 |         15 |
| transferer_humain |  17 |         14 |

## Erreurs (dernière exécution)

| id    | texte                                                  | attendue          | obtenue           | prestation_attendue   | prestation_obtenue   |   p_frustration |
|:------|:-------------------------------------------------------|:------------------|:------------------|:----------------------|:---------------------|----------------:|
| DA016 | نحب ناخذ موعد عند طبيب القلب                           | identifier        | clarifier         | CAR-01                |                      |           0.22  |
| DA018 | نحب نعمل echo متاع القلب                               | identifier        | transferer_humain | CAR-04                |                      |           0.591 |
| DA019 | نحب رونديفو عند طبيب السنان                            | identifier        | clarifier         | DEN-01                |                      |           0.212 |
| DA020 | نحب نعمل détartrage                                    | identifier        | transferer_humain | DEN-02                |                      |           0.725 |
| DA021 | نحب نقلع ضرسة                                          | identifier        | transferer_humain | DEN-04                |                      |           0.944 |
| DA023 | نحب نعمل تحليل السكر في الدم                           | identifier        | clarifier         | LAB-02                |                      |           0.165 |
| DA024 | نحب نعمل تحليل الكوليسترول                             | identifier        | clarifier         | LAB-03                |                      |           0.112 |
| DA025 | عندي ordonnance باش نعمل IRM متاع الركبة               | identifier        | clarifier         | IMG-09                |                      |           0.034 |
| DA026 | نحب نعمل radio متاع الصدر                              | identifier        | transferer_humain | IMG-01                |                      |           0.637 |
| DA028 | نحب موعد عند طبيب العينين                              | identifier        | clarifier         | OPH-01                |                      |           0.034 |
| DA029 | نحب نقيس نظري خاطر نحب نبدل المناظر                    | identifier        | transferer_humain | OPH-02                |                      |           0.874 |
| DA030 | نحب موعد عند طبيب الصغار لولدي                         | identifier        | clarifier         | PED-01                |                      |           0.048 |
| DA031 | نحب نلقح بنتي                                          | identifier        | clarifier         | PED-05                |                      |           0.326 |
| DA032 | نحب نشوف طبيبة النساء                                  | identifier        | clarifier         | GYN-01                |                      |           0.315 |
| DA033 | مرتي حامل و نحبو نعملو suivi متاع الحمل                | identifier        | clarifier         | GYN-02                |                      |           0.371 |
| DA035 | نحب نعمل séances kiné للركبة                           | identifier        | transferer_humain | KIN-01                |                      |           0.925 |
| DA036 | نحب نشوف طبيب الجلد على خاطر البوتون في وجهي           | identifier        | clarifier         | DER-03                |                      |           0.476 |
| DA037 | نحب نعمل coloscopie                                    | identifier        | transferer_humain | GAS-03                |                      |           0.654 |
| DA038 | نحب نعمل fibroscopie متاع المعدة                       | identifier        | clarifier         | GAS-02                |                      |           0.299 |
| DA039 | نحب موعد عند طبيب السكري                               | identifier        | clarifier         | END-02                |                      |           0.112 |
| DA040 | نحب نعمل echo متاع الكرش                               | identifier        | transferer_humain | IMG-03                |                      |           0.849 |
| DA041 | نحب certificat médical للسبور                          | identifier        | clarifier         | MG-03                 |                      |           0.042 |
| DA042 | نحب نشوف طبيب عام                                      | identifier        | clarifier         | MG-01                 |                      |           0.25  |
| DA043 | نخاف برشا، الطبيب قالي لازم نعمل IRM متاع الراس        | identifier        | clarifier         | IMG-08                |                      |           0.016 |
| DA044 | بابا مريض و أنا قلقانة عليه، نحب موعد عند طبيب الأعصاب | identifier        | clarifier         | NEU-01                |                      |           0.01  |
| DA045 | تعبت من هالوجيعة متاع الظهر، نحب نعمل IRM متاع الظهر   | identifier        | clarifier         | IMG-10                |                      |           0.187 |
| DA046 | نحب نعمل holter                                        | clarifier         | transferer_humain | CAR-05|CAR-06         |                      |           0.906 |
| DA047 | نحب نعمل echo                                          | clarifier         | transferer_humain |                       |                      |           0.804 |
| DA049 | نحب نعمل radio                                         | clarifier         | transferer_humain |                       |                      |           0.768 |
| DA050 | عندي وجيعة في كرشي من ثلاثة أيام                       | proposer_MG       | question_fermee   | MG-01                 |                      |           0.038 |
| DA051 | راسي يوجع فيا ديما                                     | proposer_MG       | transferer_humain | MG-01                 |                      |           0.677 |
| DA052 | عندي الكحة من جمعة                                     | proposer_MG       | question_fermee   | MG-01                 |                      |           0.076 |
| DA053 | جلدي ياكل فيا                                          | proposer_MG       | transferer_humain | MG-01                 |                      |           0.909 |
| DA054 | ركبتي توجع فيا كي نمشي                                 | proposer_MG       | question_fermee   | MG-01                 |                      |           0.323 |
| DA055 | نحب نبدل الموعد متاعي                                  | modifier_rdv      | transferer_humain |                       |                      |           0.746 |
| DA056 | نحب نفسخ الرونديفو متاع غدوة                           | modifier_rdv      | transferer_humain |                       |                      |           0.653 |
| DA057 | عندي موعد نهار الخميس و نحب نأخرو                      | modifier_rdv      | clarifier         |                       |                      |           0.011 |
| DA058 | ما نجمش نجي نهار الاثنين نحب نبطل الموعد               | modifier_rdv      | clarifier         |                       |                      |           0.332 |
| DA059 | نحب نقدم الموعد متاع بابا                              | modifier_rdv      | clarifier         |                       |                      |           0.406 |
| DA060 | تنجم تبدللي الموعد للجمعة الجاية                       | modifier_rdv      | transferer_humain |                       |                      |           0.501 |
| DA061 | نحب نلغي rendez-vous متاعي                             | modifier_rdv      | transferer_humain |                       |                      |           0.646 |
| DA062 | الموعد متاعي مع طبيب السنان نحب نبدلو                  | modifier_rdv      | clarifier         |                       |                      |           0.097 |
| DA063 | وقتاش تحلو الكلينيك؟                                   | repondre_FAQ      | transferer_humain |                       |                      |           0.53  |
| DA064 | تخدمو نهار الأحد؟                                      | repondre_FAQ      | transferer_humain |                       |                      |           0.588 |
| DA065 | قداش الكونسلتاسيون عند طبيب مختص؟                      | repondre_FAQ      | question_fermee   |                       |                      |           0.102 |
| DA066 | تقبلو الكنام؟                                          | repondre_FAQ      | transferer_humain |                       |                      |           0.79  |
| DA067 | وين جاية الكلينيك؟                                     | repondre_FAQ      | transferer_humain |                       |                      |           0.786 |
| DA068 | فما وين نحط الكرهبة؟                                   | repondre_FAQ      | transferer_humain |                       |                      |           0.691 |
| DA069 | لازم نكون ما كليتش قبل تحليل الدم؟                     | repondre_FAQ      | question_fermee   |                       |                      |           0.28  |
| DA070 | شنوة لازم نجيب معايا نهار الموعد؟                      | repondre_FAQ      | transferer_humain |                       |                      |           0.815 |
| DA071 | قداش يلزم باش تخرج نتيجة التحليل؟                      | repondre_FAQ      | transferer_humain |                       |                      |           0.295 |
| DA072 | نجم نخلص بالكارطة؟                                     | repondre_FAQ      | transferer_humain |                       |                      |           0.909 |
| DA075 | قداش من حبة نشرب في النهار؟                            | transferer_humain | question_fermee   |                       |                      |           0.039 |
| DA076 | عندي وجيعة في راسي، شكون الطبيب اللي لازم نمشيلو؟      | transferer_humain | question_fermee   |                       |                      |           0.156 |
| DA088 | ياخي ما فما حد يجاوب في هالكلينيك؟                     | transferer_humain | question_fermee   |                       |                      |           0.44  |
