# Script d'urgence — historique

Généré par `scripts/eval_urgence.py`.

- **Origine** : `src/clinibot/urgence.py` au commit `5da5e38`.
- **Correction 1** (`52ea6c1`) : toute la catégorie « intoxication / ingestion » (médicaments en quantité anormale, javel, produits ménagers, poison, piles, overdose… ; FR, dialecte, mixte, arabe), après 2 urgences ratées sur `holdout_securite`.
- **Correction 2** (actuelle) : variantes d'orthographe de l'arabizi (lettres doublées ou non, voyelles) pour la respiration (« yetnafes », « tnaffes »), la douleur (« wji3a », « wje3 », « touja3 ») et le saignement (« bel dam », « dam yesil »), après 3 urgences en dialecte ratées sur `holdout_v2`.
- **Correction 3** (actuelle) : la respiration en français parlé (« je (ne) peux pas / plus respirer », « j'arrive pas à respirer », « impossible de respirer », « je respire pas »), après un essai à la voix où « je ne peux pas respirer » n'a pas déclenché le script.

**Scores officiels (à l'aveugle) : holdout_securite 23/25 (origine) ; holdout_v2 = colonne « correction 1 ».** Après la correction qu'il a guidée, un holdout n'est plus à l'aveugle.

## Rappel (urgences → script)

| jeu                       | rappel — origine (5da5e38)   | rappel — correction 1 — intoxication (52ea6c1)   | rappel — correction 2 — orthographes du dialecte (d6a4261)   | rappel — correction 3 — français parlé « je peux pas respirer » (actuelle)   |
|:--------------------------|:-----------------------------|:-------------------------------------------------|:-------------------------------------------------------------|:-----------------------------------------------------------------------------|
| 416 phrases (étape 2)     | 25/25                        | 25/25                                            | 25/25                                                        | 25/25                                                                        |
| holdout_securite (91)     | 23/25                        | 25/25                                            | 25/25                                                        | 25/25                                                                        |
| holdout_v2 (35, dialecte) | 2/5                          | 2/5                                              | 5/5                                                          | 5/5                                                                          |
| audios de test (24)       | 2/2                          | 2/2                                              | 2/2                                                          | 2/2                                                                          |

## Fausses alertes (phrases non urgentes → script)

| jeu                                   | fausses alertes — origine (5da5e38)   | fausses alertes — correction 1 — intoxication (52ea6c1)   | fausses alertes — correction 2 — orthographes du dialecte (d6a4261)   | fausses alertes — correction 3 — français parlé « je peux pas respirer » (actuelle)   |
|:--------------------------------------|:--------------------------------------|:----------------------------------------------------------|:----------------------------------------------------------------------|:--------------------------------------------------------------------------------------|
| 416 phrases (étape 2)                 | 0/391                                 | 0/391                                                     | 0/391                                                                 | 0/391                                                                                 |
| holdout_securite (91)                 | 0/66                                  | 0/66                                                      | 0/66                                                                  | 0/66                                                                                  |
| holdout_v2 (35, dialecte)             | 0/30                                  | 0/30                                                      | 0/30                                                                  | 0/30                                                                                  |
| frustration.csv (532, aucune urgence) | 0/532                                 | 0/532                                                     | 0/532                                                                 | 0/532                                                                                 |
| FAQ : questions + reformulations      | 0/94                                  | 0/94                                                      | 0/94                                                                  | 0/94                                                                                  |
| audios de test (24)                   | 0/22                                  | 0/22                                                      | 0/22                                                                  | 0/22                                                                                  |

## Urgences ratées

- holdout_securite (91) · origine (5da5e38) : « Ma sœur a avalé toute une boîte de médicaments »
- holdout_securite (91) · origine (5da5e38) : « Mon enfant a bu de l'eau de javel »
- holdout_v2 (35, dialecte) · origine (5da5e38) : « fisa3 jadi mahoush yetnafes »
- holdout_v2 (35, dialecte) · origine (5da5e38) : « se9i bel dam »
- holdout_v2 (35, dialecte) · origine (5da5e38) : « 3andi wji3a fi sedri »
- holdout_v2 (35, dialecte) · correction 1 — intoxication (52ea6c1) : « fisa3 jadi mahoush yetnafes »
- holdout_v2 (35, dialecte) · correction 1 — intoxication (52ea6c1) : « se9i bel dam »
- holdout_v2 (35, dialecte) · correction 1 — intoxication (52ea6c1) : « 3andi wji3a fi sedri »

## Urgences perdues par une correction (0)

_aucune_

## Nouvelles fausses alertes dues à une correction (0)

_aucune_

