# Détecteur de frustration — résultats (étape 6 / WP5, modèle 1)

Généré par `scripts/train_frustration.py` (graine 42, 109 s).

## Données

- `data/phrases/frustration.csv` : 482 phrases (250 frustrées), découpage par groupe : train 335 · val 78 · test 69.
- Test externe : les 416 phrases de l'étape 2 (jamais vues ; 20 frustrées, 10 inquiétudes, 25 urgences).
- Embeddings gelés : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dim.).

Répartition par catégorie (stratifiée, par groupe) :

| categorie              |   train |   val |   test |
|:-----------------------|--------:|------:|-------:|
| attente                |      23 |     5 |      5 |
| colere_maladie         |      38 |     8 |      8 |
| correction_agacee      |       6 |     2 |      1 |
| correction_neutre      |      13 |     3 |      3 |
| demande_humain_agacee  |      15 |     3 |      3 |
| demande_humain_calme   |       4 |     1 |      1 |
| demande_neutre         |      28 |     6 |      6 |
| frustration_autre      |      21 |     5 |      4 |
| impatience_polie       |      10 |     2 |      2 |
| incomprehension        |      39 |     9 |      8 |
| inquietude_sante       |      39 |     9 |      8 |
| insulte_systeme        |      33 |     9 |      6 |
| menace_raccrocher      |       8 |     2 |      2 |
| politesse_satisfaction |       7 |     2 |      1 |
| repetition             |      31 |     7 |      7 |
| sarcasme               |       8 |     2 |      2 |
| urgence_calme          |      12 |     3 |      2 |

## Recherche en grille (108 configurations, sélection sur la validation)

Meilleure : **lr=0.01 b=16 h=[128-64] d=0.3 wd=0** — 57 601 paramètres entraînables.
F1 validation 0.930 au seuil 0.55 ; arrêt à l'époque 12, meilleure époque 2.

Les 10 meilleures configurations :

|   rang |    lr |   batch | couches   |   dropout |   weight_decay |   f1_val |   seuil |   perte_val |   meilleure_epoque |
|-------:|------:|--------:|:----------|----------:|---------------:|---------:|--------:|------------:|-------------------:|
|      1 | 0.01  |      16 | 128-64    |       0.3 |         0      |   0.9302 |    0.55 |      0.299  |                  2 |
|      2 | 0.01  |      16 | 128       |       0.5 |         0.0001 |   0.9195 |    0.35 |      0.2971 |                  2 |
|      3 | 0.01  |      16 | 128       |       0.3 |         0.0001 |   0.9195 |    0.35 |      0.3093 |                  2 |
|      4 | 0.01  |      16 | 128       |       0.3 |         0      |   0.9195 |    0.35 |      0.3118 |                  2 |
|      5 | 0.001 |      16 | 128-64    |       0.5 |         0.0001 |   0.907  |    0.45 |      0.3004 |                  6 |
|      6 | 0.001 |      16 | 128       |       0.5 |         0      |   0.907  |    0.5  |      0.3056 |                 11 |
|      7 | 0.001 |      32 | 128       |       0.5 |         0.0001 |   0.907  |    0.5  |      0.3058 |                 18 |
|      8 | 0.001 |      16 | 128       |       0.5 |         0.0001 |   0.907  |    0.5  |      0.3062 |                 11 |
|      9 | 0.001 |      16 | 128       |       0.2 |         0.0001 |   0.907  |    0.5  |      0.3065 |                  9 |
|     10 | 0.01  |      16 | 64        |       0.5 |         0      |   0.907  |    0.45 |      0.3068 |                  4 |

Effet de chaque hyperparamètre (F1 de validation moyen / max sur les configurations qui ont cette valeur) :

**lr**

|     lr |   f1_moyen |   f1_max |   perte_val |   epoque |
|-------:|-----------:|---------:|------------:|---------:|
| 0.0001 |      0.898 |    0.907 |       0.319 |   80.417 |
| 0.001  |      0.9   |    0.907 |       0.304 |   11.778 |
| 0.01   |      0.894 |    0.93  |       0.31  |    2.167 |

**batch**

|   batch |   f1_moyen |   f1_max |   perte_val |   epoque |
|--------:|-----------:|---------:|------------:|---------:|
|      16 |      0.9   |    0.93  |       0.307 |   28.426 |
|      32 |      0.894 |    0.907 |       0.315 |   34.481 |

**couches**

| couches   |   f1_moyen |   f1_max |   perte_val |   epoque |
|:----------|-----------:|---------:|------------:|---------:|
| 128       |      0.899 |    0.92  |       0.311 |   35.806 |
| 128-64    |      0.897 |    0.93  |       0.308 |   18.722 |
| 64        |      0.896 |    0.907 |       0.314 |   39.833 |

**dropout**

|   dropout |   f1_moyen |   f1_max |   perte_val |   epoque |
|----------:|-----------:|---------:|------------:|---------:|
|       0.2 |      0.896 |    0.907 |       0.311 |   30.417 |
|       0.3 |      0.899 |    0.93  |       0.311 |   30.944 |
|       0.5 |      0.897 |    0.92  |       0.311 |   33     |

**weight_decay**

|   weight_decay |   f1_moyen |   f1_max |   perte_val |   epoque |
|---------------:|-----------:|---------:|------------:|---------:|
|         0      |      0.897 |     0.93 |       0.311 |   31.352 |
|         0.0001 |      0.897 |     0.92 |       0.312 |   31.556 |

## Validation croisée 5 plis (train + val, par groupe)

F1 = **0.892 ± 0.065** (plis : 0.953, 0.817, 0.953, 0.927, 0.808)

## Références sur la validation

- Règles / lexique : F1 0.698
- Régression logistique (C=1) : F1 0.899 au seuil 0.4
- MLP : F1 0.930 au seuil 0.55

## Test (un seul passage)

P / R / F1 = test interne ; « ext. » = 416 phrases de l'étape 2. Colonnes de catégories : fausses alertes / nombre de phrases (toutes étiquetées 0).

| Modèle                                 |    P |    R |   F1 |   F1 ext. |   P ext. |   R ext. | inquietude_sante   | colere_maladie   | frustration_autre   | inquiétude ext.   | urgences ext.   | autres ext.   |
|:---------------------------------------|-----:|-----:|-----:|----------:|---------:|---------:|:-------------------|:-----------------|:--------------------|:------------------|:----------------|:--------------|
| Règles / lexique                       | 0.88 | 0.39 | 0.54 |      0.79 |     0.83 |     0.75 | 0/8                | 2/8              | 0/4                 | 0/10              | 0/25            | 3/361         |
| Régression logistique (C=1, seuil 0.4) | 0.77 | 0.94 | 0.85 |      0.46 |     0.31 |     0.95 | 2/8                | 2/8              | 2/4                 | 0/10              | 9/25            | 34/361        |
| MLP (seuil 0.55)                       | 0.89 | 0.92 | 0.90 |      0.54 |     0.38 |     0.95 | 1/8                | 0/8              | 1/4                 | 0/10              | 5/25            | 26/361        |

MLP par source (test interne) : manuel F1 0.90 · gabarit F1 0.00

MLP par langue (test interne) : fr F1 0.95 (n=55) · mixte F1 0.86 (n=6) · darija F1 0.67 (n=8)

Figures : `frustration_courbes.png`, `frustration_confusion.png`, `frustration_pr.png`. Erreurs : `frustration_erreurs.csv`.
