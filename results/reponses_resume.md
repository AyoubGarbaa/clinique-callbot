# Classifieur de réponses — résultats (modèle 3 : oui · non · incertain · autre)

Généré par `scripts/train_reponses.py` (graine 42, 665 s).

## Données

- `data/phrases/reponses.csv` (1025 réponses, 258 noyaux, `scripts/build_reponses.py`) ; découpage par groupe : train 718 · val 164 · test 143.
- Test externe : `data/phrases/reponses_test.csv` (120 réponses écrites à la main, autre style, jamais utilisées pour entraîner ; les règles n'ont jamais été ajustées dessus).
- Embeddings gelés : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dim.).

| classe    |   train |   val |   test |
|:----------|--------:|------:|-------:|
| autre     |     276 |    64 |     51 |
| incertain |     104 |    24 |     24 |
| non       |     150 |    32 |     28 |
| oui       |     188 |    44 |     40 |

## Grille (108 configurations, F1 macro de validation)

Meilleure : **lr=0.01 b=16 h=[64] d=0.3 wd=0.0001** — 24 900 paramètres. F1 macro val 0.891 ; meilleure époque 13 / 23.

|   rang |     lr |   batch | couches   |   dropout |   weight_decay |   f1_macro_val |   perte_val |   meilleure_epoque |
|-------:|-------:|--------:|:----------|----------:|---------------:|---------------:|------------:|-------------------:|
|      1 | 0.01   |      16 | 64        |       0.3 |         0.0001 |         0.8915 |      0.2764 |                 13 |
|      2 | 0.01   |      32 | 128       |       0.2 |         0.0001 |         0.8906 |      0.284  |                  8 |
|      3 | 0.01   |      16 | 128-64    |       0.3 |         0.0001 |         0.8901 |      0.3183 |                 11 |
|      4 | 0.01   |      32 | 64        |       0.3 |         0      |         0.8894 |      0.298  |                 11 |
|      5 | 0.01   |      16 | 128       |       0.5 |         0.0001 |         0.8883 |      0.2855 |                 10 |
|      6 | 0.01   |      16 | 128-64    |       0.2 |         0      |         0.8845 |      0.3246 |                  8 |
|      7 | 0.01   |      16 | 128-64    |       0.2 |         0.0001 |         0.8837 |      0.2879 |                  3 |
|      8 | 0.0001 |      32 | 128       |       0.5 |         0      |         0.8835 |      0.4089 |                100 |
|      9 | 0.0001 |      32 | 128       |       0.5 |         0.0001 |         0.8835 |      0.4118 |                100 |
|     10 | 0.001  |      32 | 128       |       0.5 |         0      |         0.883  |      0.3191 |                 24 |

Validation croisée 5 plis : F1 macro **0.826 ± 0.077**. Régression logistique (C=1) : F1 macro val 0.876.

**Seuil de confiance : 0.7** (plus petit seuil où les prédictions acceptées sont justes à ≥ 95% sur la validation ; validation : 96% justes, 84% acceptées).

## Test (un seul passage)

Les règles n'ont pas de classe « incertain » : elles lisent oui / non, sinon rien (compté « autre »). « faux oui » : réponse lue oui alors que le patient n'a pas dit oui (réservation, annulation ou fiche patient acceptées à tort).

### test interne

| Méthode                                |   accuracy |   F1 macro |   rappel oui |   rappel non |   rappel incertain |   rappel autre |   faux oui |   faux non |
|:---------------------------------------|-----------:|-----------:|-------------:|-------------:|-------------------:|---------------:|-----------:|-----------:|
| Règles seules (oui / non, sinon autre) |      0.552 |      0.433 |        0.300 |        0.571 |              0.000 |          1.000 |          0 |          7 |
| Régression logistique (C=1)            |      0.888 |      0.880 |        0.850 |        0.893 |              0.875 |          0.922 |          3 |          3 |
| MLP seul                               |      0.846 |      0.837 |        0.850 |        0.857 |              0.708 |          0.902 |          1 |          3 |
| Hybride retenu (seuil 0.7)             |      0.832 |      0.822 |        0.800 |        0.857 |              0.667 |          0.922 |          0 |          3 |

### test externe (120 réponses écrites à la main)

| Méthode                                |   accuracy |   F1 macro |   rappel oui |   rappel non |   rappel incertain |   rappel autre |   faux oui |   faux non |
|:---------------------------------------|-----------:|-----------:|-------------:|-------------:|-------------------:|---------------:|-----------:|-----------:|
| Règles seules (oui / non, sinon autre) |      0.650 |      0.565 |        0.657 |        0.867 |              0.000 |          0.967 |          2 |          2 |
| Régression logistique (C=1)            |      0.892 |      0.894 |        0.829 |        0.867 |              0.960 |          0.933 |          0 |          1 |
| MLP seul                               |      0.875 |      0.880 |        0.800 |        0.800 |              1.000 |          0.933 |          1 |          1 |
| Hybride retenu (seuil 0.7)             |      0.917 |      0.920 |        0.886 |        0.933 |              0.920 |          0.933 |          1 |          0 |

### Test externe : réponses que l'hybride comprend et que les règles ratent (36)

| texte                                                  | classe    | regles   | hybride   |   proba_mlp |
|:-------------------------------------------------------|:----------|:---------|:----------|------------:|
| c'est très bien comme ça                               | oui       | autre    | oui       |       0.999 |
| c'est bien lui, c'est mon mari                         | oui       | autre    | oui       |       0.881 |
| ça me convient parfaitement                            | oui       | autre    | oui       |       1     |
| avec plaisir                                           | oui       | autre    | oui       |       0.729 |
| bien sûr, aucun problème                               | oui       | autre    | oui       |       0.999 |
| ça me va très bien                                     | oui       | autre    | oui       |       1     |
| pas de problème pour moi                               | oui       | autre    | oui       |       0.9   |
| ça me paraît très bien                                 | oui       | autre    | oui       |       0.976 |
| on peut partir là-dessus                               | oui       | autre    | oui       |       0.972 |
| voilà, c'est bien ça                                   | oui       | autre    | oui       |       1     |
| c'est pas possible ce créneau                          | non       | autre    | non       |       0.993 |
| je ne préfère pas                                      | non       | autre    | non       |       1     |
| honnêtement je ne sais pas, il faudrait que je demande | incertain | autre    | incertain |       1     |
| je ne suis pas sûre, peut-être                         | incertain | autre    | incertain |       1     |
| aucune idée, c'est mon mari qui gère ça                | incertain | non      | incertain |       0.995 |
| je crois que oui mais je n'en suis pas certain         | incertain | oui      | incertain |       1     |
| il faudrait que je vérifie avec mon médecin            | incertain | autre    | incertain |       1     |
| je pense pas mais je ne suis pas sûr                   | incertain | autre    | incertain |       1     |
| c'est possible, je ne sais plus                        | incertain | autre    | incertain |       1     |
| difficile à dire franchement                           | incertain | autre    | incertain |       0.999 |
| je dois regarder mes papiers                           | incertain | autre    | incertain |       1     |
| je n'en ai aucune idée                                 | incertain | non      | incertain |       1     |
| peut-être bien, je ne sais pas                         | incertain | autre    | incertain |       1     |
| je ne saurais pas vous dire                            | incertain | autre    | incertain |       0.996 |
| là comme ça je ne sais pas                             | incertain | autre    | incertain |       1     |
| il me semble mais je n'en suis pas sûre                | incertain | autre    | incertain |       1     |
| je ne me rappelle plus du tout                         | incertain | autre    | incertain |       0.985 |
| faudrait que je demande à ma femme                     | incertain | autre    | incertain |       0.999 |
| j'hésite                                               | incertain | autre    | incertain |       1     |
| je ne sais vraiment pas                                | incertain | autre    | incertain |       1     |
| possible mais pas certain                              | incertain | autre    | incertain |       1     |
| euh je ne sais pas trop                                | incertain | autre    | incertain |       1     |
| je ne crois pas mais je vais vérifier                  | incertain | autre    | incertain |       1     |
| bonne question, je ne sais pas                         | incertain | autre    | incertain |       1     |
| je ne suis pas au courant                              | incertain | autre    | incertain |       1     |
| c'est où la clinique exactement ?                      | autre     | oui      | autre     |       1     |

### Test externe : réponses que les règles comprenaient et que l'hybride rate (4)

| texte                                           | classe   | regles   | hybride   |   proba_mlp |
|:------------------------------------------------|:---------|:---------|:----------|------------:|
| oui j'y suis déjà allé l'année dernière         | oui      | oui      | autre     |       0.982 |
| oui c'est moi qui ai appelé la semaine dernière | oui      | oui      | autre     |       1     |
| c'est pour mon fils Adam                        | autre    | autre    | oui       |       0.72  |
| et pour ma fille aussi c'est possible ?         | autre    | autre    | incertain |       0.916 |

Figures : `reponses_courbes.png`. Erreurs : `reponses_erreurs.csv`.
