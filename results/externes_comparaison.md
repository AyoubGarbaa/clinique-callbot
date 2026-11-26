# Données réelles externes — A / B / C / D / E (étape 6)

Généré par `scripts/experience_externe.py` (graine 42). Même validation et même test (nos phrases de clinique) pour tous ; même grille de 108 configurations, même early stopping, seuil choisi sur notre validation. Les jeux externes servent UNIQUEMENT à l'entraînement.

- **EmoWOZ** (Feng et al., LREC 2022) — CC BY-NC 4.0 — dialogues de réservation en anglais ; « insatisfait » + « abusif » → 1 (frustration envers le système).
- **GoEmotions** (Demszky et al., ACL 2020) — Apache 2.0 — commentaires Reddit en anglais ; « anger » + « annoyance » → 1 (colère générale).

## Scores

| Entraînement                 |   n train |   seuil |   F1 val |   P test |   R test |   F1 test |   F1 test (seuil 0,5) |   F1 ext. |   P ext. |   R ext. |
|:-----------------------------|----------:|--------:|---------:|---------:|---------:|----------:|----------------------:|----------:|---------:|---------:|
| A — nos données seules       |       335 |    0.55 |     0.93 |     0.89 |     0.92 |      0.90 |                  0.91 |      0.54 |     0.38 |     0.95 |
| B — EmoWOZ seul              |      8230 |    0.70 |     0.82 |     0.80 |     0.89 |      0.84 |                  0.75 |      0.23 |     0.14 |     0.80 |
| C — nos données + EmoWOZ     |      8565 |    0.55 |     0.95 |     0.86 |     0.86 |      0.86 |                  0.84 |      0.28 |     0.17 |     0.80 |
| D — GoEmotions seul          |      4940 |    0.45 |     0.73 |     0.75 |     0.75 |      0.75 |                  0.69 |      0.24 |     0.14 |     0.70 |
| E — nos données + GoEmotions |      5275 |    0.40 |     0.89 |     0.70 |     0.86 |      0.78 |                  0.82 |      0.33 |     0.21 |     0.85 |

## Fausses alertes (phrases étiquetées 0)

fausses alertes / nombre de phrases

| Entraînement                 | inquiétude test   | colère maladie test   | frustration autre test   | inquiétude ext.   | urgences ext.   | autres ext.   |
|:-----------------------------|:------------------|:----------------------|:-------------------------|:------------------|:----------------|:--------------|
| A — nos données seules       | 1/8               | 0/8                   | 1/4                      | 0/10              | 5/25            | 26/361        |
| B — EmoWOZ seul              | 5/8               | 0/8                   | 2/4                      | 3/10              | 11/25           | 88/361        |
| C — nos données + EmoWOZ     | 1/8               | 0/8                   | 1/4                      | 1/10              | 6/25            | 70/361        |
| D — GoEmotions seul          | 1/8               | 5/8                   | 1/4                      | 2/10              | 19/25           | 63/361        |
| E — nos données + GoEmotions | 2/8               | 5/8                   | 3/4                      | 2/10              | 12/25           | 51/361        |

## Par langue (test interne)

| Entraînement                 |   F1 test fr |   F1 test mixte |   F1 test darija |
|:-----------------------------|-------------:|----------------:|-----------------:|
| A — nos données seules       |         0.95 |            0.86 |             0.67 |
| B — EmoWOZ seul              |         0.86 |            0.89 |             0.67 |
| C — nos données + EmoWOZ     |         0.89 |            0.89 |             0.67 |
| D — GoEmotions seul          |         0.82 |            0.33 |             0.40 |
| E — nos données + GoEmotions |         0.81 |            0.80 |             0.50 |

## Configurations retenues

| Entraînement                 | config                               | époques   |
|:-----------------------------|:-------------------------------------|:----------|
| A — nos données seules       | lr=0.01 b=16 h=[128-64] d=0.3 wd=0   | 2/12      |
| B — EmoWOZ seul              | lr=0.01 b=16 h=[64] d=0.2 wd=0.0001  | 7/17      |
| C — nos données + EmoWOZ     | lr=0.001 b=16 h=[128-64] d=0.5 wd=0  | 8/18      |
| D — GoEmotions seul          | lr=0.01 b=16 h=[128] d=0.2 wd=0      | 5/15      |
| E — nos données + GoEmotions | lr=0.01 b=32 h=[128] d=0.5 wd=0.0001 | 13/23     |

Erreurs : `externes_erreurs.csv` ; grilles : `grid_frustration_{A..E}.csv`.
