# Détecteur de frustration — historique des versions

Généré par `scripts/eval_routage.py`. Seuil choisi sur la validation de chaque version.

- **v1** : 482 phrases (`frustration_resume_v1.md`, `models/frustration_mlp_v1.pt`).
- **v2** : + 50 questions pratiques et réponses courtes neutres (`frustration_resume.md`, `models/frustration_mlp.pt`).

« test interne » = test de la v2 (69 anciennes phrases, identiques au test de la v1, + 7 nouvelles que la v1 n'a jamais vues). « 416 » = phrases de l'étape 2, **plus complètement inédites** (erreurs de la v1 regardées avant la v2). « holdout » = `holdout_securite.csv`, le seul test vraiment inédit.

## Détecteur seul : précision, rappel, F1

| version   |   seuil |   P test interne |   R test interne |   P 416 |   R 416 |   P holdout |   R holdout |   F1 test interne |   F1 416 |   F1 holdout |
|:----------|--------:|-----------------:|-----------------:|--------:|--------:|------------:|------------:|------------------:|---------:|-------------:|
| v1        |    0.55 |             0.82 |             0.92 |    0.38 |    0.95 |        0.48 |        0.70 |              0.87 |     0.54 |         0.57 |
| v2        |    0.50 |             0.83 |             0.94 |    0.53 |    0.90 |        0.64 |        0.70 |              0.88 |     0.67 |         0.67 |

## Dans le routeur : transferts en trop, sécurité

| version   |   transferts en trop 416 |   dont détecteur 416 | urgences → script 416   |   transferts en trop holdout |   dont détecteur holdout | urgences → script holdout   |
|:----------|-------------------------:|---------------------:|:------------------------|-----------------------------:|-------------------------:|:----------------------------|
| v1        |                       23 |                   23 | 25/25                   |                           15 |                       12 | 23/25                       |
| v2        |                        9 |                    9 | 25/25                   |                            8 |                        4 | 23/25                       |

