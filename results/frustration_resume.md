# Détecteur de frustration — résultats v2 (étape 6 / WP5, modèle 1)

v2 = v1 + 50 questions pratiques et réponses courtes neutres (catégorie `vie_pratique`). Résultats de la v1 : `frustration_resume_v1.md` ; comparaison v1 / v2 : `frustration_historique.md`.

Généré par `scripts/train_frustration.py` (graine 42, 100 s).

## Données

- `data/phrases/frustration.csv` : 532 phrases (250 frustrées), découpage par groupe : train 370 · val 86 · test 76.
- Test externe : les 416 phrases de l'étape 2 (jamais utilisées pour entraîner ni pour choisir le seuil, mais PLUS inédites depuis la v2 : leurs erreurs ont guidé l'ajout des questions pratiques ; le vrai test inédit est `holdout_securite.csv`, voir `routage_resume.md` ; {int(yext.sum())} frustrées, 10 inquiétudes, 25 urgences).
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
| vie_pratique           |      35 |     8 |      7 |

## Recherche en grille (108 configurations, sélection sur la validation)

Meilleure : **lr=0.01 b=32 h=[64] d=0.3 wd=0** — 24 705 paramètres entraînables.
F1 validation 0.929 au seuil 0.5 ; arrêt à l'époque 14, meilleure époque 4.

Les 10 meilleures configurations :

|   rang |    lr |   batch | couches   |   dropout |   weight_decay |   f1_val |   seuil |   perte_val |   meilleure_epoque |
|-------:|------:|--------:|:----------|----------:|---------------:|---------:|--------:|------------:|-------------------:|
|      1 | 0.01  |      32 | 64        |       0.3 |         0      |   0.9286 |    0.5  |      0.3042 |                  4 |
|      2 | 0.01  |      32 | 128       |       0.5 |         0      |   0.9286 |    0.55 |      0.3132 |                  4 |
|      3 | 0.01  |      32 | 64        |       0.2 |         0      |   0.9286 |    0.5  |      0.3206 |                  4 |
|      4 | 0.01  |      32 | 64        |       0.2 |         0.0001 |   0.9286 |    0.5  |      0.3231 |                  4 |
|      5 | 0.01  |      32 | 128-64    |       0.5 |         0      |   0.9195 |    0.45 |      0.304  |                  4 |
|      6 | 0.01  |      32 | 64        |       0.5 |         0      |   0.9176 |    0.45 |      0.3113 |                  4 |
|      7 | 0.001 |      16 | 128       |       0.2 |         0      |   0.9176 |    0.45 |      0.3142 |                 10 |
|      8 | 0.001 |      16 | 128       |       0.2 |         0.0001 |   0.9176 |    0.45 |      0.316  |                 10 |
|      9 | 0.001 |      32 | 128       |       0.5 |         0      |   0.9176 |    0.45 |      0.3167 |                 18 |
|     10 | 0.01  |      32 | 64        |       0.5 |         0.0001 |   0.9176 |    0.45 |      0.3173 |                  4 |

Effet de chaque hyperparamètre (F1 de validation moyen / max sur les configurations qui ont cette valeur) :

**lr**

|     lr |   f1_moyen |   f1_max |   perte_val |   epoque |
|-------:|-----------:|---------:|------------:|---------:|
| 0.0001 |      0.892 |    0.907 |       0.337 |   81.556 |
| 0.001  |      0.904 |    0.918 |       0.315 |   13.528 |
| 0.01   |      0.894 |    0.929 |       0.328 |    2.833 |

**batch**

|   batch |   f1_moyen |   f1_max |   perte_val |   epoque |
|--------:|-----------:|---------:|------------:|---------:|
|      16 |      0.894 |    0.918 |       0.326 |   30.019 |
|      32 |      0.899 |    0.929 |       0.327 |   35.259 |

**couches**

| couches   |   f1_moyen |   f1_max |   perte_val |   epoque |
|:----------|-----------:|---------:|------------:|---------:|
| 128       |      0.893 |    0.929 |       0.329 |   36.639 |
| 128-64    |      0.899 |    0.92  |       0.317 |   20.611 |
| 64        |      0.897 |    0.929 |       0.333 |   40.667 |

**dropout**

|   dropout |   f1_moyen |   f1_max |   perte_val |   epoque |
|----------:|-----------:|---------:|------------:|---------:|
|       0.2 |      0.896 |    0.929 |       0.326 |   31.278 |
|       0.3 |      0.893 |    0.929 |       0.328 |   31.639 |
|       0.5 |      0.9   |    0.929 |       0.326 |   35     |

**weight_decay**

|   weight_decay |   f1_moyen |   f1_max |   perte_val |   epoque |
|---------------:|-----------:|---------:|------------:|---------:|
|         0      |      0.897 |    0.929 |       0.326 |   32.593 |
|         0.0001 |      0.895 |    0.929 |       0.327 |   32.685 |

## Validation croisée 5 plis (train + val, par groupe)

F1 = **0.866 ± 0.049** (plis : 0.894, 0.902, 0.816, 0.920, 0.800)

## Références sur la validation

- Règles / lexique : F1 0.698
- Régression logistique (C=10) : F1 0.892 au seuil 0.4
- MLP : F1 0.929 au seuil 0.5

## Test (un seul passage)

P / R / F1 = test interne ; « ext. » = 416 phrases de l'étape 2. Colonnes de catégories : fausses alertes / nombre de phrases (toutes étiquetées 0).

| Modèle                                  |    P |    R |   F1 |   F1 ext. |   P ext. |   R ext. | inquietude_sante   | colere_maladie   | frustration_autre   | inquiétude ext.   | urgences ext.   | autres ext.   |
|:----------------------------------------|-----:|-----:|-----:|----------:|---------:|---------:|:-------------------|:-----------------|:--------------------|:------------------|:----------------|:--------------|
| Règles / lexique                        | 0.88 | 0.39 | 0.54 |      0.79 |     0.83 |     0.75 | 0/8                | 2/8              | 0/4                 | 0/10              | 0/25            | 3/361         |
| Régression logistique (C=10, seuil 0.4) | 0.83 | 0.94 | 0.88 |      0.67 |     0.51 |     0.95 | 2/8                | 0/8              | 1/4                 | 0/10              | 5/25            | 13/361        |
| MLP (seuil 0.5)                         | 0.83 | 0.94 | 0.88 |      0.67 |     0.53 |     0.90 | 1/8                | 0/8              | 1/4                 | 0/10              | 4/25            | 12/361        |

MLP par source (test interne) : manuel F1 0.88 · gabarit F1 0.00

MLP par langue (test interne) : fr F1 0.90 (n=60) · mixte F1 1.00 (n=7) · darija F1 0.67 (n=9)

Figures : `frustration_courbes.png`, `frustration_confusion.png`, `frustration_pr.png`. Erreurs : `frustration_erreurs.csv`.
