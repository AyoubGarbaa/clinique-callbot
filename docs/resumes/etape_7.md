# Étape 7 — Classifieur de spécialité (modèle 2, extension) : résumé

## La tâche

Phrase du patient → la spécialité de ce qu'il **demande** (20 codes de `specialites.csv`).
Le Bot de l'étape 5 (gazetteer + RapidFuzz) identifie déjà 98,5 % des phrases des 416, mais
il échoue quand le patient **décrit** sa demande sans le mot du catalogue (« vérifier si j'ai
besoin de nouveaux verres »), en dialecte, ou avec des fautes. Le modèle doit aider là.

Principe directeur : une phrase qui ne décrit **que des symptômes**, même avec un organe
(« j'ai mal au genou »), est étiquetée **MG**. Le modèle ne doit jamais orienter vers un
spécialiste à partir de symptômes.

## Les données (`scripts/build_specialites.py` → `data/phrases/specialites.csv`)

777 phrases fictives : 35–36 par spécialité, plus 60 phrases de **symptômes seuls** (→ MG).
- 12 objets de demande par spécialité (« un test d'audition pour mon grand-père »), placés dans
  2 cadres tirés au hasard (« Je voudrais un rendez-vous pour … ») ; la moitié des 2e variantes
  reçoit une faute de transcription simulée (lettre supprimée, doublée, inversée) ;
- 4 phrases françaises et 8 en dialecte / mélange écrites entières par spécialité ;
- symptômes seuls : 36 FR, 18 dialecte, 6 mélange, couvrant tous les organes.

Toutes les variantes d'un objet ont le même **groupe** et restent du même côté du découpage
70 / 15 / 15 (stratifié par spécialité, et MG-symptômes à part). Une phrase trop proche
(RapidFuzz ≥ 90) des 416 ou des deux holdouts est refusée (3 refusées). La colonne
`gazetteer` indique si le Bot de l'étape 5 trouve déjà la bonne spécialité : **68 %** des
phrases (47 % des symptômes seuls : les autres, souvent en dialecte, ne sont pas reconnues).

> Le dialecte a été écrit sans locuteur natif : à relire.

## Le modèle (`scripts/train_specialites.py`)

Mêmes embeddings gelés que le détecteur de frustration v2 (MiniLM, meilleurs en dialecte à
l'étape 6), MLP 384 → [h] → 20, entropie croisée pondérée par classe (`src/clinibot/training.py`,
partagé avec le modèle 1, maintenant aussi multi-classe). Grille de 108 configurations notée par
le **F1 macro de validation**, early stopping, graine 42.

- Meilleure : lr = 1e-3, batch 32, [128], dropout 0,5, wd 1e-4 — 51 860 paramètres.
- F1 macro : validation 0,61 ; **validation croisée 5 plis 0,58 ± 0,04**.
- Seuil de confiance (critère fixé avant les résultats : plus petit seuil où les prédictions
  acceptées sont justes à ≥ 90 % sur la validation) : **0,60**, qui n'accepte que 50 % des phrases.

## Résultats (un seul passage sur le test, `results/specialites_resume.md`)

| Méthode | test interne top-1 | top-3 | symptômes → spécialiste | 416 top-1 | symptômes → spécialiste |
|---|---|---|---|---|---|
| Gazetteer seul (Bot étape 5) | 0,64 | 0,73 | 0/9 | **0,99** | 0/15 |
| Régression logistique | 0,45 | 0,73 | **5/9** | 0,60 | **5/15** |
| MLP seul, sans seuil | 0,52 | 0,70 | **3/9** | 0,57 | **4/15** |
| MLP seul, seuil 0,60 | 0,28 | 0,30 | **2/9** | 0,43 | **2/15** |
| Gazetteer, puis MLP si rien trouvé (non gardé) | 0,67 | 0,80 | 0/9 | 0,99 | 0/15 |
| **Gazetteer + MLP gardé (retenu)** | **0,66** | 0,75 | **0/9** | **0,99** | **0/15** |

Par sous-groupe (test interne) : le MLP est correct en français (0,68, gazetteer 0,70), faible en
mélange (0,38) et en dialecte (0,24, gazetteer 0,18). Sur les phrases que le gazetteer rate, le
MLP en retrouve 46 %.

**Le résultat principal est un résultat de sécurité.** Seul, le MLP choisit un spécialiste à
partir de symptômes, et il est sûr de lui : « J'ai mal au ventre depuis trois jours, je ne sais
pas quel médecin voir » → gastro-entérologie **0,87** ; « J'ai une tache sur la peau qui
gratte » → dermatologie **0,81**. Les embeddings placent « ventre » près de la gastro, quelle
que soit l'étiquette : 42 phrases de symptômes étiquetées MG à l'entraînement n'y suffisent pas.
Le principe directeur ne peut pas être confié à un modèle appris ; il doit être garanti par
**construction**.

## Branchement dans le Bot : sous garde (`src/clinibot/bot.py`, `src/clinibot/specialite.py`)

Le classifieur n'agit que dans **un** cas : le gazetteer ne reconnaît **rien**. Si le
classifieur dit **MG** avec une confiance ≥ 0,60, le Bot propose la médecine générale ;
sinon il demande, comme avant. Il n'ajoute **jamais** une spécialité que le patient n'a pas
nommée. Le Routeur charge le classifieur s'il est entraîné (comme le détecteur de frustration).

Exemples : « kerchi youja3ni barcha » (j'ai très mal au ventre) et « jeldi yekelni » (ma peau
gratte) passaient en « Pouvez-vous préciser ? » ; ils reçoivent maintenant la proposition de
médecine générale. « Je voudrais un ECG » ne change pas.

**Comment la garde a été choisie (honnêteté).** La règle « jamais de spécialité non nommée »
découle du principe directeur, mais elle a été écrite **après** avoir lu les erreurs du test
(symptômes → spécialiste). Deux variantes ont ensuite été comparées sur la **validation** :

| Variante (validation) | top-1 | symptômes → MG |
|---|---|---|
| gazetteer seul | 0,683 | 0,67 |
| MG si rien trouvé (retenue) | 0,690 | 0,78 |
| réordonner les candidats du Bot quand il hésite | 0,706 | 0,67 |
| les deux | 0,714 | 0,78 |

« Réordonner » est meilleure sur la validation, mais elle a été **écartée** : elle change 12
phrases des 416, dont 10 en pire, parce qu'elle fait passer la spécialité devinée avant l'acte
**nommé** (« Holter » → MG, « kiné genou » → orthopédie, « ta7lil sokkor » → endocrinologie).
Même règle que pour le script d'urgence : un ajout ne doit pas dégrader ce qui marchait.

Bot complet (`results/bot_resume.md`, variante ajoutée) : 98,5 % / 100 % / 96,1 % de top-1
(manuel / gabarit / gabarit+fautes), aucune erreur confiante de plus, symptômes → spécialiste
toujours 0 %. Le classifieur ne coûte que quand rien n'est reconnu (un embedding, ~15 ms).
Tests de la garde (`tests/test_wp4.py`) : un faux classifieur sûr à 99 % d'une spécialité ne
la fait jamais apparaître ; 191 tests passent.

## Bilan

Le gain mesurable est modeste : +2 points de top-1 sur le test interne, 0 sur les 416, et
davantage de symptômes en dialecte dirigés vers la médecine générale. Ce que l'étape apporte
surtout au rapport : la preuve chiffrée qu’un classifieur de spécialité **appris** viole le
principe directeur, et un branchement qui le rend sûr par construction. Pour faire mieux : plus
de phrases en dialecte et en mélange (le MLP y est à 0,24 / 0,38), et le LLM de secours de
l'étape 8, limité lui aussi aux candidats du gazetteer.
