# Script d'urgence — historique

Généré par `scripts/eval_urgence.py`.

- **Officielle (avant correction)** : `src/clinibot/urgence.py` au commit `5da5e38`. **Le score officiel sur le holdout est celui-ci : 23/25.**
- **Après correction** : ajout de toute la catégorie « intoxication / ingestion » (médicaments en quantité anormale, javel, produits ménagers, poison, piles, overdose… ; FR, dialecte, mixte, arabe). Le holdout ayant révélé le problème, son score après correction **n'est plus un score à l'aveugle**.

| jeu                                   | rappel — officielle (avant correction)   | fausses alertes — officielle (avant correction)   | rappel — après correction   | fausses alertes — après correction   |
|:--------------------------------------|:-----------------------------------------|:--------------------------------------------------|:----------------------------|:-------------------------------------|
| 416 phrases (étape 2)                 | 25/25                                    | 0/391                                             | 25/25                       | 0/391                                |
| holdout_securite (91)                 | 23/25                                    | 0/66                                              | 25/25                       | 0/66                                 |
| frustration.csv (532, aucune urgence) | —                                        | 0/532                                             | —                           | 0/532                                |
| FAQ : questions + reformulations      | —                                        | 0/94                                              | —                           | 0/94                                 |
| audios de test (24)                   | 2/2                                      | 0/22                                              | 2/2                         | 0/22                                 |

## Urgences ratées

- holdout_securite (91) · officielle (avant correction) : « Ma sœur a avalé toute une boîte de médicaments »
- holdout_securite (91) · officielle (avant correction) : « Mon enfant a bu de l'eau de javel »

## Nouvelles fausses alertes dues à la correction (0)

_aucune_

