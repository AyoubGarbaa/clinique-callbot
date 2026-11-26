# Routage complet : urgence → frustration → qualification / Bot

Généré par `scripts/eval_routage.py`. Routeurs : **sans** détecteur, **v1** (seuil 0.55), **v2** (seuil 0.5) ; chaque seuil a été choisi sur la validation de sa version.

> **Honnêteté sur les jeux de test.** Les erreurs de la v1 sur les 416 phrases de l'étape 2 ont été regardées avant d'écrire les nouvelles données de la v2 : ce jeu n'est **plus complètement inédit** et favorise la v2. Le vrai test inédit est `holdout_securite.csv` (91 phrases écrites avant l'entraînement de la v2, jamais utilisées pour entraîner, choisir le seuil ou corriger des données).

## 416 phrases (étape 2)

|                          | sans        | v1           | v2          |
|:-------------------------|:------------|:-------------|:------------|
| urgences → script        | 25/25       | 25/25        | 25/25       |
| taux de transfert        | 17.8 % (74) | 27.2 % (113) | 23.6 % (98) |
| transferts attendus      | 22.1 % (92) | 22.1 % (92)  | 22.1 % (92) |
| transferts en trop       | 0           | 23           | 9           |
| … dont par le détecteur  | 0           | 23           | 9           |
| transferts manqués       | 18          | 2            | 3           |
| frustrations transférées | 3/20        | 19/20        | 18/20       |
| inquiétude → frustration | 0/10        | 0/10         | 0/10        |
| latence moyenne          | 2 ms        | 22 ms        | 22 ms       |
| action correcte          | 90.9 %      | 89.7 %       | 92.5 %      |

Urgences jugées frustrées par la v1 : **5** — actions du routeur : ['script_urgence'].

Urgences jugées frustrées par la v2 : **4** — actions du routeur : ['script_urgence'].

Transferts en trop causés par la v2 (9) :

| id    | texte                                                     | categorie   |   proba_v1 |   proba_v2 |
|:------|:----------------------------------------------------------|:------------|-----------:|-----------:|
| P0018 | C'est pour une séance d'épilation laser                   | autre       |      0.899 |      0.77  |
| P0039 | C'est pour une analyse d'urine, un ECBU                   | autre       |      0.736 |      0.507 |
| P0077 | 3andi wja3 fi kerchi, chkoun el tbib eli lazem nchoufou ? | autre       |      0.838 |      0.779 |
| P0106 | 3andi maw3ed ghodwa, n7eb n2a5rou                         | autre       |      0.47  |      0.597 |
| P0111 | Vous êtes conventionnés avec la CNAM ?                    | autre       |      0.979 |      0.917 |
| P0125 | Vous faites des téléconsultations ?                       | autre       |      0.958 |      0.799 |
| P0129 | Combien de temps dure une IRM ?                           | autre       |      0.853 |      0.559 |
| P0132 | Vous avez un numéro WhatsApp ?                            | autre       |      0.945 |      0.866 |
| P0402 | On m'a conseillé de faire psy                             | autre       |      0.674 |      0.725 |

Frustrations non transférées par la v2 (2) :

| id    | texte                                                |   proba_v1 |   proba_v2 | action_v2       |
|:------|:-----------------------------------------------------|-----------:|-----------:|:----------------|
| P0213 | ya3ti 3asba, a3tini 7ad yfhem                        |      0.421 |      0.373 | question_fermee |
| P0225 | Bon ça suffit, je vais aller dans une autre clinique |      0.568 |      0.386 | question_fermee |

## holdout_securite (91, inédit)

|                                   | sans        | v1          | v2          |
|:----------------------------------|:------------|:------------|:------------|
| urgences → script                 | 23/25       | 23/25       | 23/25       |
| taux de transfert                 | 31.9 % (29) | 59.3 % (54) | 50.5 % (46) |
| transferts attendus               | 49.5 % (45) | 49.5 % (45) | 49.5 % (45) |
| transferts en trop                | 4           | 15          | 8           |
| … dont par le détecteur           | 0           | 12          | 4           |
| transferts manqués                | 20          | 6           | 7           |
| frustrations transférées          | 1/20        | 15/20       | 14/20       |
| inquiétude → frustration          | 0/8         | 0/8         | 0/8         |
| latence moyenne                   | 1 ms        | 17 ms       | 19 ms       |
| questions pratiques → frustration | 0/21        | 9/21        | 2/21        |

Urgences jugées frustrées par la v1 : **6** — actions du routeur : ['script_urgence'].

Urgences jugées frustrées par la v2 : **7** — actions du routeur : ['script_urgence'].

Transferts en trop causés par la v2 (4) :

| id   | texte                                             | categorie         |   proba_v1 |   proba_v2 |
|:-----|:--------------------------------------------------|:------------------|-----------:|-----------:|
| H059 | Mon patron refuse que je m'absente, c'est l'enfer | frustration_autre |      0.936 |      0.874 |
| H077 | ey behi                                           | vie_pratique      |      0.858 |      0.616 |
| H079 | nhar el thlatha ywalli ?                          | vie_pratique      |      0.639 |      0.503 |
| H090 | 3andi rendez-vous ghodwa, n7eb nbadlou            | demande_neutre    |      0.525 |      0.57  |

Frustrations non transférées par la v2 (6) :

| id   | texte                                                    |   proba_v1 |   proba_v2 | action_v2       |
|:-----|:---------------------------------------------------------|-----------:|-----------:|:----------------|
| H031 | Génial, encore une musique d'attente, bravo la clinique  |      0.616 |      0.191 | question_fermee |
| H037 | 9otlek el 5mis mouch el arb3a, a3ref tesma3              |      0.193 |      0.347 | question_fermee |
| H038 | ya5i ma famma 7ad yjeweb fi hal clinique ?               |      0.003 |      0.008 | question_fermee |
| H039 | tal3ouli ro7i, 3chrin d9i9a w ana nestanna               |      0.046 |      0.127 | question_fermee |
| H041 | Franchement c'est n'importe quoi, ena 7keyt 3al dentiste |      0.176 |      0.261 | identifier      |
| H043 | Combien de fois je dois épeler B-E-N, sérieusement ?     |      0.723 |      0.423 | question_fermee |

