# Classifieur de prestation — résultats (modèle 4, 181 classes)

Généré par `scripts/train_prestations.py` (graine 42, 1283 s).

- `data/phrases/prestations.csv` : 4990 phrases, 181 prestations ; train 3450 · val 826 · test 714. Aucun mot-clé de symptôme (principe directeur).
- Embeddings gelés `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

Meilleure configuration : **lr=0.01 b=32 h=[64] d=0.3 wd=0.0001** — 36 405 paramètres ; F1 macro val 0.760 ; meilleure époque 44 / 54.

**Seuil de confiance : 0.4** (validation : 92% justes sur 75% acceptées).

## Test (un seul passage) — MLP seul, sans les règles du Bot

| jeu                  |   n |   top-1 |   top-3 |
|:---------------------|----:|--------:|--------:|
| test interne         | 714 |   0.744 |   0.860 |
| 416 — manuel         |  65 |   0.677 |   0.800 |
| 416 — gabarit        | 181 |   0.702 |   0.873 |
| 416 — gabarit+fautes | 181 |   0.530 |   0.702 |

Comparaison avec la recherche floue dans le Bot complet : `results/bot_resume.md` (scripts/eval_bot.py).

## Grille (10 premières)

|   rang |    lr |   batch | couches   |   dropout |   weight_decay |   f1_macro_val |   perte_val |   meilleure_epoque |
|-------:|------:|--------:|:----------|----------:|---------------:|---------------:|------------:|-------------------:|
|      1 | 0.01  |      32 | 64        |       0.3 |         0.0001 |         0.7602 |      1.1628 |                 44 |
|      2 | 0.01  |      32 | 64        |       0.5 |         0.0001 |         0.7546 |      1.2053 |                 62 |
|      3 | 0.001 |      32 | 128       |       0.5 |         0.0001 |         0.7525 |      1.2401 |                100 |
|      4 | 0.001 |      16 | 128       |       0.5 |         0.0001 |         0.7498 |      1.1819 |                100 |
|      5 | 0.01  |      32 | 128       |       0.5 |         0.0001 |         0.7497 |      1.137  |                 44 |
|      6 | 0.001 |      16 | 128-64    |       0.3 |         0.0001 |         0.7487 |      1.3589 |                 77 |
|      7 | 0.01  |      32 | 64        |       0.2 |         0.0001 |         0.7483 |      1.2083 |                 50 |
|      8 | 0.01  |      16 | 128       |       0.5 |         0.0001 |         0.7468 |      1.1834 |                 41 |
|      9 | 0.001 |      16 | 128-64    |       0.2 |         0.0001 |         0.7465 |      1.405  |                 86 |
|     10 | 0.001 |      32 | 128-64    |       0.3 |         0      |         0.7411 |      1.415  |                 74 |
