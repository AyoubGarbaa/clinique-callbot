# Modèles d'embeddings pour le détecteur de frustration (étape 6)

Généré par `scripts/experience_embeddings.py`. Mêmes données (v2, 532 phrases), même découpage, même grille de 108 configurations, graine 42. **Sélection sur la validation et la validation croisée seulement** : test interne, 416 phrases et holdout ne sont pas regardés ici.

| modèle                                                      |   dim |   F1 val |   F1 CV moyen |   F1 CV écart-type |   F1 val fr |   F1 val mixte |   F1 val darija |   seuil |   ms / phrase |
|:------------------------------------------------------------|------:|---------:|--------------:|-------------------:|------------:|---------------:|----------------:|--------:|--------------:|
| intfloat/multilingual-e5-base                               |   768 |    0.916 |         0.942 |              0.025 |       0.951 |          0.667 |           0.875 |   0.550 |        53.200 |
| sentence-transformers/LaBSE                                 |   768 |    0.921 |         0.909 |              0.028 |       0.939 |          1.000 |           0.824 |   0.350 |        53.300 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 |   384 |    0.929 |         0.866 |              0.049 |       0.921 |          1.000 |           0.933 |   0.500 |        18.100 |

Effectifs de validation par langue : fr 66, mixte 6, darija 14 (le F1 darija repose sur très peu de phrases).

## Configurations retenues

| modèle                                                      | config                                  |   durée (s) |
|:------------------------------------------------------------|:----------------------------------------|------------:|
| intfloat/multilingual-e5-base                               | lr=0.01 b=16 h=[128-64] d=0.5 wd=0.0001 |         134 |
| sentence-transformers/LaBSE                                 | lr=0.0001 b=16 h=[128] d=0.5 wd=0       |         104 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | lr=0.01 b=32 h=[64] d=0.3 wd=0          |          93 |

