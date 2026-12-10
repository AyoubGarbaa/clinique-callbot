# Détecteur de frustration — historique des versions

Généré par `scripts/eval_routage.py`. Seuil choisi sur la validation de chaque version.

- **v1** : 482 phrases (`frustration_resume_v1.md`, `models/frustration_mlp_v1.pt`).
- **v2** (en production) : + 50 questions pratiques et réponses courtes neutres (`frustration_resume.md`, `models/frustration_mlp.pt`).
- **v3** (non retenue) : mêmes données que la v2, embeddings `intfloat/multilingual-e5-base` au lieu de MiniLM, choisis sur la validation croisée (`embeddings_comparaison.md`, `frustration_resume_v3.md`, `models/frustration_mlp_v3.pt`). Meilleure en français, nettement moins bonne sur le test inédit en dialecte (holdout_v2).

« test interne » = test de la v2 (69 anciennes phrases, identiques au test de la v1, + 7 nouvelles que la v1 n'a jamais vues). « 416 » = phrases de l'étape 2, **plus complètement inédites** (erreurs de la v1 regardées avant la v2). « holdout » = `holdout_securite.csv`, inédit pour la v2, plus tout à fait pour la v3 (ses erreurs en dialecte ont motivé la v3). « holdout_v2 » = `holdout_v2.csv`, 35 phrases en dialecte, le test inédit de la v3.

## Détecteur seul : précision, rappel, F1

| version   |   seuil |   P test interne |   R test interne |   P 416 |   R 416 |   P holdout |   R holdout |   P holdout_v2 |   R holdout_v2 |   F1 test interne |   F1 416 |   F1 holdout |   F1 holdout_v2 |
|:----------|--------:|-----------------:|-----------------:|--------:|--------:|------------:|------------:|---------------:|---------------:|------------------:|---------:|-------------:|----------------:|
| v1        |    0.55 |             0.82 |             0.92 |    0.38 |    0.95 |        0.48 |        0.70 |           0.59 |           0.87 |              0.87 |     0.54 |         0.57 |            0.70 |
| v2        |    0.50 |             0.83 |             0.94 |    0.53 |    0.90 |        0.64 |        0.70 |           0.60 |           0.80 |              0.88 |     0.67 |         0.67 |            0.69 |
| v3        |    0.55 |             0.83 |             0.83 |    0.60 |    0.90 |        0.72 |        0.78 |           0.60 |           0.40 |              0.83 |     0.72 |         0.75 |            0.48 |

## Dans le routeur : transferts en trop, sécurité

| version   |   transferts en trop 416 |   dont détecteur 416 | urgences → script 416   |   transferts en trop holdout |   dont détecteur holdout | urgences → script holdout   |   transferts en trop holdout_v2 |   dont détecteur holdout_v2 | urgences → script holdout_v2   |
|:----------|-------------------------:|---------------------:|:------------------------|-----------------------------:|-------------------------:|:----------------------------|--------------------------------:|----------------------------:|:-------------------------------|
| v1        |                       17 |                   17 | 25/25                   |                           12 |                       10 | 25/25                       |                               8 |                           8 | 5/5                            |
| v2        |                        8 |                    8 | 25/25                   |                            7 |                        4 | 25/25                       |                               6 |                           6 | 5/5                            |
| v3        |                        5 |                    5 | 25/25                   |                            5 |                        2 | 25/25                       |                               2 |                           2 | 5/5                            |

