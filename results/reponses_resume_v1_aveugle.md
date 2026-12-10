# Classifieur de réponses — résultats (modèle 3 : oui · non · incertain · autre)

Généré par `scripts/train_reponses.py` (graine 42, 399 s).

## Données

- `data/phrases/reponses.csv` (921 réponses, 232 noyaux, `scripts/build_reponses.py`) ; découpage par groupe : train 646 · val 148 · test 127.
- Test externe : `data/phrases/reponses_test.csv` (120 réponses écrites à la main, autre style, jamais utilisées pour entraîner ; les règles n'ont jamais été ajustées dessus).
- Embeddings gelés : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dim.).

| classe    |   train |   val |   test |
|:----------|--------:|------:|-------:|
| autre     |     216 |    52 |     39 |
| incertain |      92 |    20 |     20 |
| non       |     150 |    32 |     28 |
| oui       |     188 |    44 |     40 |

## Grille (108 configurations, F1 macro de validation)

Meilleure : **lr=0.01 b=16 h=[128] d=0.5 wd=0.0001** — 49 796 paramètres. F1 macro val 0.922 ; meilleure époque 18 / 28.

|   rang |    lr |   batch | couches   |   dropout |   weight_decay |   f1_macro_val |   perte_val |   meilleure_epoque |
|-------:|------:|--------:|:----------|----------:|---------------:|---------------:|------------:|-------------------:|
|      1 | 0.01  |      16 | 128       |       0.5 |         0.0001 |         0.9223 |      0.2794 |                 18 |
|      2 | 0.001 |      16 | 128-64    |       0.5 |         0      |         0.9178 |      0.292  |                 14 |
|      3 | 0.001 |      16 | 128-64    |       0.2 |         0.0001 |         0.9114 |      0.307  |                 14 |
|      4 | 0.01  |      32 | 64        |       0.5 |         0.0001 |         0.9111 |      0.3013 |                 21 |
|      5 | 0.01  |      32 | 128-64    |       0.2 |         0.0001 |         0.9067 |      0.3718 |                  2 |
|      6 | 0.01  |      32 | 64        |       0.2 |         0      |         0.9048 |      0.3204 |                  3 |
|      7 | 0.01  |      32 | 64        |       0.3 |         0      |         0.9048 |      0.3294 |                  3 |
|      8 | 0.01  |      32 | 64        |       0.3 |         0.0001 |         0.9048 |      0.3358 |                  3 |
|      9 | 0.001 |      32 | 64        |       0.5 |         0      |         0.9045 |      0.338  |                 40 |
|     10 | 0.001 |      32 | 64        |       0.5 |         0.0001 |         0.9045 |      0.3389 |                 40 |

Validation croisée 5 plis : F1 macro **0.870 ± 0.048**. Régression logistique (C=10) : F1 macro val 0.868.

**Seuil de confiance : 0.6** (plus petit seuil où les prédictions acceptées sont justes à ≥ 95% sur la validation ; validation : 95% justes, 90% acceptées).

## Test (un seul passage)

Les règles n'ont pas de classe « incertain » : elles lisent oui / non, sinon rien (compté « autre »). « faux oui » : réponse lue oui alors que le patient n'a pas dit oui (réservation, annulation ou fiche patient acceptées à tort).

### test interne

| Méthode                                |   accuracy |   F1 macro |   rappel oui |   rappel non |   rappel incertain |   rappel autre |   faux oui |   faux non |
|:---------------------------------------|-----------:|-----------:|-------------:|-------------:|-------------------:|---------------:|-----------:|-----------:|
| Règles seules (oui / non, sinon autre) |      0.496 |      0.395 |        0.300 |        0.429 |              0.000 |          1.000 |          0 |          3 |
| Régression logistique (C=10)           |      0.937 |      0.932 |        0.900 |        0.964 |              1.000 |          0.923 |          1 |          1 |
| MLP seul                               |      0.882 |      0.881 |        0.800 |        1.000 |              1.000 |          0.821 |          2 |          4 |
| Hybride retenu (seuil 0.6)             |      0.913 |      0.913 |        0.825 |        0.964 |              1.000 |          0.923 |          0 |          2 |

### test externe (120 réponses écrites à la main)

| Méthode                                |   accuracy |   F1 macro |   rappel oui |   rappel non |   rappel incertain |   rappel autre |   faux oui |   faux non |
|:---------------------------------------|-----------:|-----------:|-------------:|-------------:|-------------------:|---------------:|-----------:|-----------:|
| Règles seules (oui / non, sinon autre) |      0.650 |      0.565 |        0.657 |        0.867 |              0.000 |          0.967 |          2 |          2 |
| Régression logistique (C=10)           |      0.883 |      0.881 |        0.914 |        0.867 |              0.920 |          0.833 |          2 |          1 |
| MLP seul                               |      0.850 |      0.847 |        0.886 |        0.867 |              0.920 |          0.733 |          2 |          2 |
| Hybride retenu (seuil 0.6)             |      0.892 |      0.888 |        0.943 |        0.933 |              0.920 |          0.767 |          3 |          1 |

### Test externe : réponses que l'hybride comprend et que les règles ratent (36)

| texte                                                  | classe    | regles   | hybride   |   proba_mlp |
|:-------------------------------------------------------|:----------|:---------|:----------|------------:|
| c'est très bien comme ça                               | oui       | autre    | oui       |       1     |
| c'est bien lui, c'est mon mari                         | oui       | autre    | oui       |       0.999 |
| allez-y annulez, je rappellerai plus tard              | oui       | autre    | oui       |       0.773 |
| ça me convient parfaitement                            | oui       | autre    | oui       |       1     |
| bien sûr, aucun problème                               | oui       | autre    | oui       |       1     |
| ça me va très bien                                     | oui       | autre    | oui       |       1     |
| ça me paraît très bien                                 | oui       | autre    | oui       |       0.999 |
| on peut partir là-dessus                               | oui       | autre    | oui       |       0.998 |
| je suis partant                                        | oui       | autre    | oui       |       0.921 |
| voilà, c'est bien ça                                   | oui       | autre    | oui       |       1     |
| c'est pas possible ce créneau                          | non       | autre    | non       |       0.978 |
| je ne préfère pas                                      | non       | autre    | non       |       0.999 |
| hors de question                                       | non       | autre    | non       |       0.923 |
| honnêtement je ne sais pas, il faudrait que je demande | incertain | autre    | incertain |       1     |
| je ne suis pas sûre, peut-être                         | incertain | autre    | incertain |       1     |
| aucune idée, c'est mon mari qui gère ça                | incertain | non      | incertain |       0.998 |
| je crois que oui mais je n'en suis pas certain         | incertain | oui      | incertain |       1     |
| je ne me souviens pas si j'y suis déjà allée           | incertain | autre    | incertain |       0.999 |
| il faudrait que je vérifie avec mon médecin            | incertain | autre    | incertain |       1     |
| je pense pas mais je ne suis pas sûr                   | incertain | autre    | incertain |       1     |
| c'est possible, je ne sais plus                        | incertain | autre    | incertain |       1     |
| difficile à dire franchement                           | incertain | autre    | incertain |       1     |
| je n'en ai aucune idée                                 | incertain | non      | incertain |       1     |
| peut-être bien, je ne sais pas                         | incertain | autre    | incertain |       1     |
| je ne saurais pas vous dire                            | incertain | autre    | incertain |       1     |
| là comme ça je ne sais pas                             | incertain | autre    | incertain |       1     |
| il me semble mais je n'en suis pas sûre                | incertain | autre    | incertain |       1     |
| je ne me rappelle plus du tout                         | incertain | autre    | incertain |       1     |
| faudrait que je demande à ma femme                     | incertain | autre    | incertain |       0.943 |
| j'hésite                                               | incertain | autre    | incertain |       1     |
| je ne sais vraiment pas                                | incertain | autre    | incertain |       1     |
| possible mais pas certain                              | incertain | autre    | incertain |       1     |
| euh je ne sais pas trop                                | incertain | autre    | incertain |       1     |
| je ne crois pas mais je vais vérifier                  | incertain | autre    | incertain |       1     |
| bonne question, je ne sais pas                         | incertain | autre    | incertain |       1     |
| je ne suis pas au courant                              | incertain | autre    | incertain |       1     |

### Test externe : réponses que les règles comprenaient et que l'hybride rate (7)

| texte                                                  | classe   | regles   | hybride   |   proba_mlp |
|:-------------------------------------------------------|:---------|:---------|:----------|------------:|
| non c'est trop tôt pour moi                            | non      | non      | incertain |       0.643 |
| c'est pour mon fils Adam                               | autre    | autre    | oui       |       0.912 |
| excusez-moi, je n'ai pas entendu                       | autre    | autre    | incertain |       0.951 |
| je voudrais aussi prendre rendez-vous chez le dentiste | autre    | autre    | incertain |       0.924 |
| et pour ma fille aussi c'est possible ?                | autre    | autre    | incertain |       0.996 |
| je vous entends mal                                    | autre    | autre    | incertain |       0.973 |
| le troisième s'il vous plaît                           | autre    | autre    | incertain |       0.975 |

Figures : `reponses_courbes.png`. Erreurs : `reponses_erreurs.csv`.
