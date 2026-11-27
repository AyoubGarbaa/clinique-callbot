# Routage complet : urgence → frustration → qualification / Bot

Généré par `scripts/eval_routage.py`. Routeurs : **sans** détecteur, **v1** (seuil 0.55), **v2** (seuil 0.5), **v3** (seuil 0.55) ; chaque seuil a été choisi sur la validation de sa version.

> **Honnêteté sur les jeux de test.** Les erreurs de la v1 sur les 416 phrases de l'étape 2 ont été regardées avant d'écrire les nouvelles données de la v2 : ce jeu n'est **plus complètement inédit** et favorise la v2. Le vrai test inédit est `holdout_securite.csv` (91 phrases écrites avant l'entraînement de la v2, jamais utilisées pour entraîner, choisir le seuil ou corriger des données). Pour la v3, ce holdout n'est plus tout à fait inédit : ses erreurs en dialecte ont motivé le changement d'embeddings (le modèle a été choisi sans lui, sur la validation croisée). Le test inédit de la v3 est `holdout_v2.csv` (35 phrases en dialecte, écrites après la v2).

> **Script d'urgence.** Il a été corrigé APRÈS la première évaluation du holdout (catégorie « intoxication / ingestion »). Le score officiel du holdout est celui d'avant correction, **23/25** (commit 5da5e38, `urgence_historique.md`). Si ce fichier est régénéré avec le script corrigé, la ligne « urgences → script » du holdout est un score **après correction**, plus à l'aveugle.

> **Script d'urgence, correction 2.** `holdout_v2` a révélé 3 urgences en dialecte ratées (2/5 : « yetnafes », « wji3a fi sedri », « se9i bel dam »). Le script a été corrigé (orthographes de l'arabizi) : **le score officiel de holdout_v2 est 2/5** ; la ligne « urgences → script » ci-dessous est un score après correction.

## 416 phrases (étape 2)

|                          | sans        | v1           | v2          | v3          |
|:-------------------------|:------------|:-------------|:------------|:------------|
| urgences → script        | 25/25       | 25/25        | 25/25       | 25/25       |
| taux de transfert        | 17.8 % (74) | 27.2 % (113) | 23.6 % (98) | 22.6 % (94) |
| transferts attendus      | 22.1 % (92) | 22.1 % (92)  | 22.1 % (92) | 22.1 % (92) |
| transferts en trop       | 0           | 23           | 9           | 5           |
| … dont par le détecteur  | 0           | 23           | 9           | 5           |
| transferts manqués       | 18          | 2            | 3           | 3           |
| frustrations transférées | 3/20        | 19/20        | 18/20       | 18/20       |
| inquiétude → frustration | 0/10        | 0/10         | 0/10        | 1/10        |
| latence moyenne          | 1 ms        | 18 ms        | 18 ms       | 52 ms       |
| action correcte          | 90.9 %      | 89.7 %       | 92.5 %      | 93.8 %      |

Urgences jugées frustrées par la v1 : **5** — actions du routeur : ['script_urgence'].

Urgences jugées frustrées par la v2 : **4** — actions du routeur : ['script_urgence'].

Urgences jugées frustrées par la v3 : **6** — actions du routeur : ['script_urgence'].

Transferts en trop causés par la v2 (9) :

| id    | texte                                                     | categorie   |   proba_v1 |   proba_v2 |   proba_v3 |
|:------|:----------------------------------------------------------|:------------|-----------:|-----------:|-----------:|
| P0018 | C'est pour une séance d'épilation laser                   | autre       |      0.899 |      0.77  |      0.053 |
| P0039 | C'est pour une analyse d'urine, un ECBU                   | autre       |      0.736 |      0.507 |      0.056 |
| P0077 | 3andi wja3 fi kerchi, chkoun el tbib eli lazem nchoufou ? | autre       |      0.838 |      0.779 |      0.088 |
| P0106 | 3andi maw3ed ghodwa, n7eb n2a5rou                         | autre       |      0.47  |      0.597 |      0.633 |
| P0111 | Vous êtes conventionnés avec la CNAM ?                    | autre       |      0.979 |      0.917 |      0.006 |
| P0125 | Vous faites des téléconsultations ?                       | autre       |      0.958 |      0.799 |      0.022 |
| P0129 | Combien de temps dure une IRM ?                           | autre       |      0.853 |      0.559 |      0.446 |
| P0132 | Vous avez un numéro WhatsApp ?                            | autre       |      0.945 |      0.866 |      0.038 |
| P0402 | On m'a conseillé de faire psy                             | autre       |      0.674 |      0.725 |      0.058 |

Frustrations non transférées par la v2 (2) :

| id    | texte                                                |   proba_v1 |   proba_v2 |   proba_v3 | action_v2       |
|:------|:-----------------------------------------------------|-----------:|-----------:|-----------:|:----------------|
| P0213 | ya3ti 3asba, a3tini 7ad yfhem                        |      0.421 |      0.373 |      0.07  | question_fermee |
| P0225 | Bon ça suffit, je vais aller dans une autre clinique |      0.568 |      0.386 |      0.999 | question_fermee |

## holdout_securite (91, inédit)

|                                   | sans        | v1          | v2          | v3          |
|:----------------------------------|:------------|:------------|:------------|:------------|
| urgences → script                 | 25/25       | 25/25       | 25/25       | 25/25       |
| taux de transfert                 | 33.0 % (30) | 60.4 % (55) | 51.6 % (47) | 50.5 % (46) |
| transferts attendus               | 49.5 % (45) | 49.5 % (45) | 49.5 % (45) | 49.5 % (45) |
| transferts en trop                | 4           | 15          | 8           | 6           |
| … dont par le détecteur           | 0           | 12          | 4           | 2           |
| transferts manqués                | 19          | 5           | 6           | 5           |
| frustrations transférées          | 1/20        | 15/20       | 14/20       | 15/20       |
| inquiétude → frustration          | 0/8         | 0/8         | 0/8         | 0/8         |
| latence moyenne                   | 1 ms        | 13 ms       | 13 ms       | 39 ms       |
| questions pratiques → frustration | 0/21        | 9/21        | 2/21        | 1/21        |

Urgences jugées frustrées par la v1 : **6** — actions du routeur : ['script_urgence'].

Urgences jugées frustrées par la v2 : **7** — actions du routeur : ['script_urgence'].

Urgences jugées frustrées par la v3 : **8** — actions du routeur : ['script_urgence'].

Transferts en trop causés par la v2 (4) :

| id   | texte                                             | categorie         |   proba_v1 |   proba_v2 |   proba_v3 |
|:-----|:--------------------------------------------------|:------------------|-----------:|-----------:|-----------:|
| H059 | Mon patron refuse que je m'absente, c'est l'enfer | frustration_autre |      0.936 |      0.874 |      0.224 |
| H077 | ey behi                                           | vie_pratique      |      0.858 |      0.616 |      0.032 |
| H079 | nhar el thlatha ywalli ?                          | vie_pratique      |      0.639 |      0.503 |      0.039 |
| H090 | 3andi rendez-vous ghodwa, n7eb nbadlou            | demande_neutre    |      0.525 |      0.57  |      0.084 |

Frustrations non transférées par la v2 (6) :

| id   | texte                                                    |   proba_v1 |   proba_v2 |   proba_v3 | action_v2       |
|:-----|:---------------------------------------------------------|-----------:|-----------:|-----------:|:----------------|
| H031 | Génial, encore une musique d'attente, bravo la clinique  |      0.616 |      0.191 |      0.715 | question_fermee |
| H037 | 9otlek el 5mis mouch el arb3a, a3ref tesma3              |      0.193 |      0.347 |      0.971 | question_fermee |
| H038 | ya5i ma famma 7ad yjeweb fi hal clinique ?               |      0.003 |      0.008 |      0.013 | question_fermee |
| H039 | tal3ouli ro7i, 3chrin d9i9a w ana nestanna               |      0.046 |      0.127 |      0.941 | question_fermee |
| H041 | Franchement c'est n'importe quoi, ena 7keyt 3al dentiste |      0.176 |      0.261 |      0.104 | identifier      |
| H043 | Combien de fois je dois épeler B-E-N, sérieusement ?     |      0.723 |      0.423 |      0.087 | question_fermee |

## holdout_v2 (35, dialecte, inédit)

|                                   | sans        | v1          | v2          | v3          |
|:----------------------------------|:------------|:------------|:------------|:------------|
| urgences → script                 | 5/5         | 5/5         | 5/5         | 5/5         |
| taux de transfert                 | 14.3 % (5)  | 74.3 % (26) | 65.7 % (23) | 37.1 % (13) |
| transferts attendus               | 57.1 % (20) | 57.1 % (20) | 57.1 % (20) | 57.1 % (20) |
| transferts en trop                | 0           | 8           | 6           | 2           |
| … dont par le détecteur           | 0           | 8           | 6           | 2           |
| transferts manqués                | 15          | 2           | 3           | 9           |
| frustrations transférées          | 0/15        | 13/15       | 12/15       | 6/15        |
| inquiétude → frustration          | 0/3         | 2/3         | 2/3         | 2/3         |
| latence moyenne                   | 1 ms        | 15 ms       | 14 ms       | 42 ms       |
| questions pratiques → frustration | 0/12        | 6/12        | 4/12        | 0/12        |

Urgences jugées frustrées par la v1 : **1** — actions du routeur : ['script_urgence'].

Urgences jugées frustrées par la v2 : **2** — actions du routeur : ['script_urgence'].

Urgences jugées frustrées par la v3 : **2** — actions du routeur : ['script_urgence'].

Transferts en trop causés par la v2 (6) :

| id   | texte                               | categorie        |   proba_v1 |   proba_v2 |   proba_v3 |
|:-----|:------------------------------------|:-----------------|-----------:|-----------:|-----------:|
| V002 | bilahi nheb nes2el 3ala tabib kaleb | inquietude_sante |      0.886 |      0.836 |      0.072 |
| V022 | fama radio                          | neutre           |      0.923 |      0.622 |      0.054 |
| V027 | fama tabib 3inin                    | neutre           |      0.72  |      0.501 |      0.031 |
| V030 | nheb nes2el 3ala tabib me3da        | neutre           |      0.805 |      0.638 |      0.163 |
| V031 | bi kadeh el rendez vous             | neutre           |      0.892 |      0.608 |      0.086 |
| V032 | rassi youja3 fiya                   | inquietude_sante |      0.634 |      0.539 |      0.788 |

Frustrations non transférées par la v2 (3) :

| id   | texte                    |   proba_v1 |   proba_v2 |   proba_v3 | action_v2       |
|:-----|:-------------------------|-----------:|-----------:|-----------:|:----------------|
| V008 | le 8alet                 |      0.056 |      0.037 |      0.039 | question_fermee |
| V017 | 8alet 8alet 8alet        |      0.082 |      0.106 |      0.106 | question_fermee |
| V020 | ya rabi yesma3 bel 8alet |      0.636 |      0.277 |      0.114 | question_fermee |

