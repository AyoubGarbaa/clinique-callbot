# Extension dialecte — routeur sur le darija en lettres arabes

Généré par `scripts/eval_darija.py` sur `data/phrases/holdout_darija_ar.csv` (89 phrases écrites sans locuteur natif, à faire relire). La 1re ligne de l'historique est le score à l'aveugle ; les suivantes sont optimistes (le jeu a guidé les corrections).

## Historique

| date             | etiquette     | urgences   | fausses_alertes_darija   | fausses_alertes_fr   | pieges_transferes   | frustrations_transferees   | top1_prestation   | action_correcte   |
|:-----------------|:--------------|:-----------|:-------------------------|:---------------------|:--------------------|:---------------------------|:------------------|:------------------|
| 2026-11-28 00:11 | aveugle       | 4/15       | 0/74                     | 0/338                | 5/7                 | 7/8                        | 4/30              | 23/89             |
| 2026-11-28 00:20 | urgence_c4    | 15/15      | 0/74                     | 0/338                | 5/7                 | 7/8                        | 4/30              | 34/89             |
| 2026-11-28 00:27 | texte_c1      | 15/15      | 0/74                     | 0/338                | 7/7                 | 8/8                        | 27/30             | 85/89             |
| 2026-11-28 17:26 | medecin_nomme | 15/15      | 0/74                     | 0/338                | 7/7                 | 8/8                        | 27/30             | 85/89             |

## Par action attendue (dernière exécution)

| attendue          |   n |   corrects |
|:------------------|----:|-----------:|
| clarifier         |   4 |          4 |
| identifier        |  30 |         28 |
| modifier_rdv      |   8 |          6 |
| proposer_MG       |   5 |          5 |
| repondre_FAQ      |  10 |         10 |
| script_urgence    |  15 |         15 |
| transferer_humain |  17 |         17 |

## Erreurs (dernière exécution)

| id    | texte                                 | attendue     | obtenue    | prestation_attendue   | prestation_obtenue   |   p_frustration |
|:------|:--------------------------------------|:-------------|:-----------|:----------------------|:---------------------|----------------:|
| DA038 | نحب نعمل fibroscopie متاع المعدة      | identifier   | clarifier  | GAS-02                |                      |               0 |
| DA041 | نحب certificat médical للسبور         | identifier   | clarifier  | MG-03                 |                      |               0 |
| DA057 | عندي موعد نهار الخميس و نحب نأخرو     | modifier_rdv | clarifier  |                       |                      |               0 |
| DA062 | الموعد متاعي مع طبيب السنان نحب نبدلو | modifier_rdv | identifier |                       | DEN-01               |               0 |
