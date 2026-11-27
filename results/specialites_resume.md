# Classifieur de spécialité — résultats (étape 7 / modèle 2)

Généré par `scripts/train_specialites.py` (graine 42, 189 s).

## Données

- `data/phrases/specialites.csv` : 777 phrases, 20 spécialités ; découpage par groupe : train 542 · val 126 · test 109. Les symptômes seuls sont étiquetés MG (strate `MG_symptomes`).
- Test externe : 281 phrases « nouveau RDV » des 416 (étape 2). Pour les 20 phrases ambiguës, toute spécialité attendue est acceptée.
- Embeddings gelés : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dim.).

| strate       |   train |   val |   test |
|:-------------|--------:|------:|-------:|
| CAR          |      25 |     6 |      5 |
| CHI          |      25 |     6 |      5 |
| DEN          |      25 |     6 |      5 |
| DER          |      25 |     6 |      5 |
| END          |      25 |     6 |      5 |
| GAS          |      25 |     6 |      5 |
| GYN          |      25 |     6 |      5 |
| IMG          |      25 |     6 |      5 |
| KIN          |      25 |     6 |      5 |
| LAB          |      25 |     5 |      5 |
| MG           |      25 |     6 |      5 |
| MG_symptomes |      42 |     9 |      9 |
| NEU          |      25 |     6 |      5 |
| OPH          |      25 |     6 |      5 |
| ORL          |      25 |     6 |      5 |
| ORT          |      25 |     5 |      5 |
| PED          |      25 |     6 |      5 |
| PNE          |      25 |     5 |      5 |
| PSY          |      25 |     6 |      5 |
| RHU          |      25 |     6 |      5 |
| URO          |      25 |     6 |      5 |

## Grille (108 configurations, F1 macro de validation)

Meilleure : **lr=0.001 b=32 h=[128] d=0.5 wd=0.0001** — 51 860 paramètres. F1 macro val 0.611 ; meilleure époque 68 / 78.

|   rang |    lr |   batch |   couches |   dropout |   weight_decay |   f1_macro_val |   perte_val |   meilleure_epoque |
|-------:|------:|--------:|----------:|----------:|---------------:|---------------:|------------:|-------------------:|
|      1 | 0.001 |      32 |       128 |       0.5 |         0.0001 |         0.6109 |      1.4367 |                 68 |
|      2 | 0.001 |      32 |        64 |       0.3 |         0      |         0.6089 |      1.5129 |                 77 |
|      3 | 0.001 |      16 |       128 |       0.5 |         0      |         0.6075 |      1.4534 |                 53 |
|      4 | 0.01  |      32 |        64 |       0.5 |         0.0001 |         0.6063 |      1.4679 |                 11 |
|      5 | 0.001 |      16 |       128 |       0.5 |         0.0001 |         0.606  |      1.4522 |                 53 |
|      6 | 0.01  |      16 |        64 |       0.2 |         0.0001 |         0.6057 |      1.5525 |                 11 |
|      7 | 0.01  |      16 |        64 |       0.3 |         0      |         0.605  |      1.5694 |                  9 |
|      8 | 0.01  |      32 |        64 |       0.5 |         0      |         0.6044 |      1.4939 |                 11 |
|      9 | 0.001 |      32 |        64 |       0.2 |         0.0001 |         0.6001 |      1.4996 |                 77 |
|     10 | 0.01  |      16 |        64 |       0.5 |         0.0001 |         0.5984 |      1.4932 |                 11 |

Validation croisée 5 plis : F1 macro **0.576 ± 0.037** (plis : 0.596, 0.638, 0.556, 0.545, 0.543). Régression logistique (C=100) : F1 macro val 0.640.

**Seuil de confiance : 0.6** (critère fixé à l'avance : plus petit seuil où les prédictions acceptées sont justes à ≥ 90% sur la validation ; validation : 90% justes, 50% acceptées).

## Test (un seul passage)

« couverture » = part des phrases où la méthode donne une réponse ; « justes si acceptée » = précision sur ces phrases ; top-1 / top-3 comptent une abstention comme une erreur. « symptômes → spécialiste » doit être 0.

### test interne

| Méthode                                            |   top-1 |   top-3 |   F1 macro |   couverture |   justes si acceptée | symptômes → spécialiste   |
|:---------------------------------------------------|--------:|--------:|-----------:|-------------:|---------------------:|:--------------------------|
| Gazetteer seul (Bot étape 5)                       |    0.64 |    0.73 |       0.70 |         0.85 |                 0.75 | 0/9                       |
| Régression logistique (C=100)                      |    0.45 |    0.73 |       0.45 |         1.00 |                 0.45 | 5/9                       |
| MLP seul, sans seuil                               |    0.52 |    0.70 |       0.50 |         1.00 |                 0.52 | 3/9                       |
| MLP seul, seuil 0.6                                |    0.28 |    0.30 |       0.38 |         0.31 |                 0.88 | 2/9                       |
| Gazetteer, puis MLP si rien trouvé (NON gardé)     |    0.67 |    0.80 |       0.70 |         0.90 |                 0.74 | 0/9                       |
| Gazetteer + MLP gardé : MG si rien trouvé (retenu) |    0.66 |    0.75 |       0.70 |         0.87 |                 0.76 | 0/9                       |

### 416 « nouveau RDV »

| Méthode                                            |   top-1 |   top-3 |   F1 macro |   couverture |   justes si acceptée | symptômes → spécialiste   |
|:---------------------------------------------------|--------:|--------:|-----------:|-------------:|---------------------:|:--------------------------|
| Gazetteer seul (Bot étape 5)                       |    0.99 |    1.00 |       0.98 |         1.00 |                 0.99 | 0/15                      |
| Régression logistique (C=100)                      |    0.60 |    0.78 |       0.56 |         1.00 |                 0.60 | 5/15                      |
| MLP seul, sans seuil                               |    0.57 |    0.75 |       0.54 |         1.00 |                 0.57 | 4/15                      |
| MLP seul, seuil 0.6                                |    0.43 |    0.46 |       0.54 |         0.49 |                 0.88 | 2/15                      |
| Gazetteer, puis MLP si rien trouvé (NON gardé)     |    0.99 |    1.00 |       0.98 |         1.00 |                 0.99 | 0/15                      |
| Gazetteer + MLP gardé : MG si rien trouvé (retenu) |    0.99 |    1.00 |       0.98 |         1.00 |                 0.99 | 0/15                      |

### Test interne par sous-groupe (MLP sans seuil vs gazetteer)

| sous-groupe             |   n |   MLP top-1 |   gazetteer top-1 |
|:------------------------|----:|------------:|------------------:|
| source = manuel         |  71 |        0.48 |              0.63 |
| source = gabarit        |  30 |        0.57 |              0.70 |
| source = gabarit+fautes |   8 |        0.75 |              0.50 |
| langue = fr             |  60 |        0.68 |              0.70 |
| langue = mixte          |  32 |        0.38 |              0.78 |
| langue = darija         |  17 |        0.24 |              0.18 |
| gazetteer = 1           |  70 |        0.56 |              1.00 |
| gazetteer = 0           |  39 |        0.46 |              0.00 |

« gazetteer = 0 » : phrases où le Bot de l'étape 5 ne trouve PAS la bonne spécialité — c'est là que le modèle doit apporter quelque chose.

Figures : `specialites_courbes.png`, `specialites_confusion.png`. Erreurs : `specialites_erreurs.csv`.
