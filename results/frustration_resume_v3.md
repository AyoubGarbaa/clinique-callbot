# Détecteur de frustration — résultats v3 (étape 6 / WP5, modèle 1)

v3 = mêmes données que la v2 (532 phrases), modèle d'embeddings `intfloat/multilingual-e5-base` choisi par `scripts/experience_embeddings.py` (validation croisée uniquement). Résultats des versions précédentes : `frustration_resume_v1.md`, `frustration_resume_v2.md` ; comparaison : `frustration_historique.md`.

Généré par `scripts/train_frustration.py` (graine 42, 145 s).

## Données

- `data/phrases/frustration.csv` : 532 phrases (250 frustrées), découpage par groupe : train 370 · val 86 · test 76.
- Test externe : les 416 phrases de l'étape 2 (jamais utilisées pour entraîner ni pour choisir le seuil, mais PLUS inédites depuis la v2 : leurs erreurs ont guidé l'ajout des questions pratiques ; le vrai test inédit est `holdout_securite.csv`, voir `routage_resume.md` ; {int(yext.sum())} frustrées, 10 inquiétudes, 25 urgences).
- Embeddings gelés : `intfloat/multilingual-e5-base` (768 dim.).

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
| vie_pratique           |      35 |     8 |      7 |

## Recherche en grille (108 configurations, sélection sur la validation)

Meilleure : **lr=0.01 b=16 h=[128-64] d=0.5 wd=0.0001** — 106 753 paramètres entraînables.
F1 validation 0.916 au seuil 0.55 ; arrêt à l'époque 39, meilleure époque 29.

Les 10 meilleures configurations :

|   rang |    lr |   batch | couches   |   dropout |   weight_decay |   f1_val |   seuil |   perte_val |   meilleure_epoque |
|-------:|------:|--------:|:----------|----------:|---------------:|---------:|--------:|------------:|-------------------:|
|      1 | 0.01  |      16 | 128-64    |       0.5 |         0.0001 |   0.9157 |    0.55 |      0.2852 |                 29 |
|      2 | 0.01  |      32 | 64        |       0.5 |         0.0001 |   0.9111 |    0.3  |      0.2524 |                 37 |
|      3 | 0.001 |      16 | 64        |       0.2 |         0.0001 |   0.9111 |    0.3  |      0.2592 |                 82 |
|      4 | 0.001 |      16 | 64        |       0.5 |         0.0001 |   0.9111 |    0.3  |      0.2607 |                 88 |
|      5 | 0.001 |      16 | 64        |       0.3 |         0.0001 |   0.9111 |    0.3  |      0.2617 |                 72 |
|      6 | 0.001 |      16 | 128       |       0.3 |         0.0001 |   0.9111 |    0.3  |      0.2622 |                 58 |
|      7 | 0.001 |      16 | 128       |       0.2 |         0.0001 |   0.9111 |    0.3  |      0.2625 |                 58 |
|      8 | 0.001 |      32 | 128       |       0.2 |         0.0001 |   0.9111 |    0.3  |      0.2636 |                 93 |
|      9 | 0.01  |      32 | 128-64    |       0.2 |         0      |   0.9111 |    0.3  |      0.2643 |                  7 |
|     10 | 0.001 |      16 | 64        |       0.5 |         0      |   0.9111 |    0.3  |      0.266  |                 83 |

Effet de chaque hyperparamètre (F1 de validation moyen / max sur les configurations qui ont cette valeur) :

**lr**

|     lr |   f1_moyen |   f1_max |   perte_val |   epoque |
|-------:|-----------:|---------:|------------:|---------:|
| 0.0001 |      0.856 |    0.911 |       0.418 |   99.833 |
| 0.001  |      0.902 |    0.911 |       0.272 |   62.444 |
| 0.01   |      0.894 |    0.916 |       0.28  |   16.25  |

**batch**

|   batch |   f1_moyen |   f1_max |   perte_val |   epoque |
|--------:|-----------:|---------:|------------:|---------:|
|      16 |      0.89  |    0.916 |       0.315 |   55.907 |
|      32 |      0.878 |    0.911 |       0.332 |   63.111 |

**couches**

| couches   |   f1_moyen |   f1_max |   perte_val |   epoque |
|:----------|-----------:|---------:|------------:|---------:|
| 128       |      0.883 |    0.911 |       0.329 |   62.444 |
| 128-64    |      0.892 |    0.916 |       0.293 |   46.25  |
| 64        |      0.878 |    0.911 |       0.348 |   69.833 |

**dropout**

|   dropout |   f1_moyen |   f1_max |   perte_val |   epoque |
|----------:|-----------:|---------:|------------:|---------:|
|       0.2 |      0.887 |    0.911 |       0.317 |   57.361 |
|       0.3 |      0.883 |    0.911 |       0.324 |   57.889 |
|       0.5 |      0.882 |    0.916 |       0.33  |   63.278 |

**weight_decay**

|   weight_decay |   f1_moyen |   f1_max |   perte_val |   epoque |
|---------------:|-----------:|---------:|------------:|---------:|
|         0      |      0.884 |    0.911 |       0.327 |   58.278 |
|         0.0001 |      0.885 |    0.916 |       0.32  |   60.741 |

## Validation croisée 5 plis (train + val, par groupe)

F1 = **0.942 ± 0.025** (plis : 0.918, 0.966, 0.955, 0.966, 0.907)

## Références sur la validation

- Règles / lexique : F1 0.698
- Régression logistique (C=100) : F1 0.891 au seuil 0.3
- MLP : F1 0.916 au seuil 0.55

## Test (un seul passage)

P / R / F1 = test interne ; « ext. » = 416 phrases de l'étape 2. Colonnes de catégories : fausses alertes / nombre de phrases (toutes étiquetées 0).

| Modèle                                   |    P |    R |   F1 |   F1 ext. |   P ext. |   R ext. | inquietude_sante   | colere_maladie   | frustration_autre   | inquiétude ext.   | urgences ext.   | autres ext.   |
|:-----------------------------------------|-----:|-----:|-----:|----------:|---------:|---------:|:-------------------|:-----------------|:--------------------|:------------------|:----------------|:--------------|
| Règles / lexique                         | 0.88 | 0.39 | 0.54 |      0.79 |     0.83 |     0.75 | 0/8                | 2/8              | 0/4                 | 0/10              | 0/25            | 3/361         |
| Régression logistique (C=100, seuil 0.3) | 0.81 | 0.97 | 0.89 |      0.58 |     0.41 |     0.95 | 1/8                | 2/8              | 1/4                 | 1/10              | 11/25           | 15/361        |
| MLP (seuil 0.55)                         | 0.83 | 0.83 | 0.83 |      0.72 |     0.60 |     0.90 | 1/8                | 2/8              | 1/4                 | 1/10              | 6/25            | 5/361         |

MLP par source (test interne) : manuel F1 0.83 · gabarit F1 0.00

MLP par langue (test interne) : fr F1 0.88 (n=60) · mixte F1 0.67 (n=7) · darija F1 0.67 (n=9)

Figures : `frustration_courbes_v3.png`, `frustration_confusion_v3.png`, `frustration_pr_v3.png`. Erreurs : `frustration_erreurs_v3.csv`.
