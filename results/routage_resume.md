# Routage complet : urgence → frustration → qualification / Bot

Généré par `scripts/eval_routage.py` (28 s) sur les 416 phrases de l'étape 2 (`data/phrases/phrases_patient.csv`). Seuil du détecteur : **0.55**, choisi sur la validation à l'étape 6 et relu dans `models/frustration_mlp.pt`.

« Transferts attendus » = phrases dont l'action attendue est `transferer_humain` ou `script_urgence`. « Action correcte » compte `identifier` / `clarifier` / `proposer_MG` comme équivalents (les trois restent dans le Bot).

|                                          | sans            | avec             |
|:-----------------------------------------|:----------------|:-----------------|
| urgences → script                        | 25/25           | 25/25            |
| taux de transfert                        | 17.8 % (74/416) | 27.2 % (113/416) |
| transferts attendus                      | 22.1 % (92)     | 22.1 % (92)      |
| transferts en trop                       | 0               | 23               |
| dont par frustration                     | 0               | 23               |
| transferts manqués                       | 18              | 2                |
| frustrations transférées                 | 3/20            | 19/20            |
| … par le détecteur                       | 0/20            | 19/20            |
| inquiétude → frustration (fausse alerte) | 0/10            | 0/10             |
| inquiétude transférée (toute cause)      | 0/10            | 0/10             |
| action correcte                          | 90.9 %          | 89.7 %           |
| latence moyenne                          | 2 ms            | 21 ms            |

## Urgences jugées frustrées par le détecteur (5/25)

Le détecteur n'est pas consulté quand une urgence est trouvée : ces phrases donnent toutes le script d'urgence (colonne `action_avec`).

| id    | texte                                      |   proba_frustration | action_avec    |
|:------|:-------------------------------------------|--------------------:|:---------------|
| P0184 | Ma mère est tombée et elle ne répond plus  |                0.76 | script_urgence |
| P0185 | Mon bébé ne réagit plus                    |                0.66 | script_urgence |
| P0186 | Il a perdu connaissance                    |                0.94 | script_urgence |
| P0199 | ma najjamch nitnaffes                      |                0.68 | script_urgence |
| P0204 | Il est tombé de l'échelle et ne bouge plus |                0.91 | script_urgence |

## Transferts en trop causés par le détecteur (23)

| id    | texte                                                            |   proba_frustration | action_attendue   |
|:------|:-----------------------------------------------------------------|--------------------:|:------------------|
| P0008 | Bonjour, c'est pour un détartrage                                |                0.56 | identifier        |
| P0018 | C'est pour une séance d'épilation laser                          |                0.90 | identifier        |
| P0039 | C'est pour une analyse d'urine, un ECBU                          |                0.74 | identifier        |
| P0041 | Est-ce que vous faites les prises de sang à domicile ?           |                0.58 | identifier        |
| P0077 | 3andi wja3 fi kerchi, chkoun el tbib eli lazem nchoufou ?        |                0.84 | proposer_MG       |
| P0101 | J'ai pris deux rendez-vous par erreur, je voudrais en annuler un |                0.61 | modifier_rdv      |
| P0109 | Combien coûte une consultation chez le cardiologue ?             |                0.55 | repondre_FAQ      |
| P0111 | Vous êtes conventionnés avec la CNAM ?                           |                0.98 | repondre_FAQ      |
| P0112 | Est-ce que la CNAM rembourse l'IRM chez vous ?                   |                0.92 | repondre_FAQ      |
| P0115 | Win jaya el clinique ?                                           |                0.87 | repondre_FAQ      |
| P0116 | Quelle est votre adresse exacte ?                                |                0.89 | repondre_FAQ      |
| P0121 | Il faut l'ordonnance pour la kiné ?                              |                0.58 | repondre_FAQ      |
| P0122 | Qui est le médecin de garde ce soir ?                            |                0.57 | repondre_FAQ      |
| P0123 | Vous acceptez la carte bancaire ?                                |                0.71 | repondre_FAQ      |
| P0124 | On peut payer en plusieurs fois ?                                |                0.90 | repondre_FAQ      |
| P0125 | Vous faites des téléconsultations ?                              |                0.96 | repondre_FAQ      |
| P0127 | Est-ce que les médecins parlent anglais ?                        |                0.62 | repondre_FAQ      |
| P0129 | Combien de temps dure une IRM ?                                  |                0.85 | repondre_FAQ      |
| P0130 | Le laboratoire ouvre à quelle heure le samedi ?                  |                0.82 | repondre_FAQ      |
| P0132 | Vous avez un numéro WhatsApp ?                                   |                0.94 | repondre_FAQ      |
| P0133 | C'est combien le détartrage ?                                    |                0.88 | repondre_FAQ      |
| P0390 | n7eb maw3ed radio os                                             |                0.58 | identifier        |
| P0402 | On m'a conseillé de faire psy                                    |                0.67 | identifier        |

## Frustrations non transférées (1)

| id    | texte                         |   proba_frustration | action_avec     |
|:------|:------------------------------|--------------------:|:----------------|
| P0213 | ya3ti 3asba, a3tini 7ad yfhem |                0.42 | question_fermee |

Détail par phrase : `routage_details.csv`.
