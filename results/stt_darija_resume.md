# Extension dialecte — STT sur le darija tunisien

Généré par `scripts/eval_stt_darija.py`. Darija : LinTO (CC BY 4.0), split **test** officiel, clips ≤ 30 s, au plus 40 par source (graine 42), sur cuda. Le modèle darija a été entraîné sur le split train de LinTO ; ses auteurs déclarent le test disjoint. Sortie bornée (anti-boucle).
WER darija calculé après la normalisation orthographique du modèle (variantes d'écriture qui ne sont pas des erreurs de reconnaissance).

## Résultats

| variante   | jeu    |   n |   WER |   CER |   confiance_moy |   latence_moy_s |   RTF |
|:-----------|:-------|----:|------:|------:|----------------:|----------------:|------:|
| prod-fr    | darija | 160 | 142.5 | 116.1 |            0.4  |            1.2  |  0.31 |
| prod-fr    | fr     |  24 |   3.7 |   1.1 |            0.91 |            0.43 |  0.11 |
| small-ar   | darija | 160 |  79.5 |  44.8 |            0.55 |            0.41 |  0.11 |
| derja-ar   | darija | 160 |  45.3 |  25.9 |            0.85 |            0.78 |  0.2  |
| derja-ar   | fr     |  24 |  27.2 |  17.4 |            0.82 |            0.32 |  0.08 |
| derja-fr   | fr     |  24 |   9.8 |   3.2 |            0.84 |            0.28 |  0.07 |
| bilingue   | darija | 160 |  47.3 |  25   |            0.84 |            0.87 |  0.23 |
| bilingue   | fr     |  24 |   3.7 |   1.1 |            0.91 |            0.36 |  0.09 |

## WER darija par source

| source              |   bilingue |   derja-ar |   prod-fr |   small-ar |
|:--------------------|-----------:|-----------:|----------:|-----------:|
| AmenyKH             |       77.3 |       78   |     151.5 |       76.3 |
| ApprendreLeTunisien |       32.1 |       32.1 |     135.8 |       75.5 |
| TunSwitchCS         |       36.1 |       30.5 |     117.9 |       88.5 |
| TunSwitchTO         |       30.8 |       30.8 |     173.4 |       68.9 |

## Identification de la langue (whisper small, production)

| jeu    |   n |   détecté ar |   détecté fr |   détecté en |   détecté pl |
|:-------|----:|-------------:|-------------:|-------------:|-------------:|
| darija | 160 |          110 |           25 |            6 |            3 |
| fr     |  24 |            0 |           24 |            0 |            0 |

## Aiguillage du pipeline bilingue

| jeu    |   n |   → modèle fr |   → modèle darija |
|:-------|----:|--------------:|------------------:|
| darija | 160 |             7 |               153 |
| fr     |  24 |            24 |                 0 |

## Exemples (darija)

| id                 | ref      | derja-ar   | prod-fr           |
|:-------------------|:---------|:-----------|:------------------|
| 1132               | أربعطاش  | أربعطاش    | 14.               |
| 5cham_18014        | خشم      | خشم        | Chuchel.          |
| 5etem_2054         | خاتم     | خاتم       | Hatem.            |
| 7a99a_31299        | حقة      | حقا        | Haka.             |
| Bellaroussia_31432 | بلاروسيا | بلا روسيا  | Belle la Russie ! |
| Okrania_31416      | أكرانيا  | أكرانيا    | Okrania.          |
