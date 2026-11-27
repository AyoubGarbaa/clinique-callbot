# Étape 6 — Détecteur de frustration (WP5, modèle 1) : résumé

Résumé rédigé des choix et des résultats de l'étape 6. Il remplace l'export brut de la
conversation (`resume.txt`), qui couvrait surtout les étapes 3 à 5 (déjà documentées dans
`docs/etape3_wp2_parole.md`, `docs/etape4_wp3_qualification.md`, `docs/etape5_wp4_bot.md`).

## La tâche

Classer une phrase du patient : **1** = frustré **envers le système** (incompréhension,
répétition, attente, sarcasme, menace de raccrocher, insulte au robot, impatience polie…),
**0** sinon. Les cas difficiles demandés par le README sont étiquetés **0** : inquiétude de
santé, colère contre la maladie (« j'en ai marre de ce mal de dos »), frustration envers autre
chose (les bouchons). Cible : F1 ≥ 0,80.

## Les données (`scripts/build_frustration.py` → `data/phrases/frustration.csv`)

- 482 phrases fictives : 250 frustrées, 232 non ; 230 écrites à la main, 252 générées par
  gabarits ; français, darija et mélange.
- Dont 56 inquiétudes de santé, 54 colères contre la maladie, 30 frustrations « autres ».
- **Pas de fuite entre train et test.** Les variantes d'une même phrase (« Bon, vous ne
  comprenez rien » / « Franchement, vous ne comprenez rien ») partagent un `groupe`, et le
  découpage garde un groupe entier du même côté : train 335 · val 78 · test 69. Sinon le test
  mesurerait la mémoire, pas la généralisation.
- **Doublons supprimés sur le texte normalisé** : « … vous ne m'écoutez pas » et « … pas ! »
  sont la même phrase.
- **Test externe jamais vu** : les 416 phrases de l'étape 2 (20 frustrées) ne servent jamais à
  l'entraînement. Le script vérifie qu'aucune phrase n'y est commune ; deux l'étaient et ont été
  réécrites. Ce test mesure les fausses alertes sur de vraies phrases du pipeline.

## Le modèle (`scripts/train_frustration.py`, `src/clinibot/training.py`)

- Embeddings **gelés** `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions) + petit MLP
  entraîné par nous.
- Recherche en grille de 108 configurations : lr {0,0001 ; 0,001 ; 0,01} × batch {16 ; 32}
  × couches {64 ; 128 ; 128-64} × dropout {0,2 ; 0,3 ; 0,5} × weight decay {0 ; 0,0001}.
- Early stopping sur la validation (patience 10, 100 époques max), graine 42, seuil de décision
  choisi sur la validation, test utilisé **une seule fois**.
- Meilleure configuration : lr=0,01, batch 16, couches 128-64, dropout 0,3, wd 0
  (57 601 paramètres).

| Modèle | F1 validation | F1 test | F1 test externe (étape 2) |
|---|---|---|---|
| Règles / lexique | 0,70 | 0,54 | 0,79 |
| Régression logistique | 0,90 | 0,85 | 0,46 |
| **MLP retenu** | **0,93** | **0,90** | **0,54** |

Validation croisée 5 plis : F1 = 0,892 ± 0,065. Détail, courbes, matrice de confusion :
`results/frustration_resume.md`.

**Point faible** : sur les 416 phrases de l'étape 2, la précision n'est que de 0,38 ; 5 urgences
sur 25 et 26 autres phrases sur 361 déclenchent une fausse alerte. Le darija reste le plus
difficile (F1 0,67 sur 8 phrases de test).

## Expérience : des données réelles externes aident-elles ?

Deux jeux réels **en anglais**, utilisés **uniquement pour l'entraînement** ; validation et
test restent nos phrases de clinique. Ils ne sont pas versionnés (`data/externe/` est ignoré) ;
`scripts/build_emowoz.py` et `scripts/build_goemotions.py` les reconstruisent.

- **EmoWOZ** (Feng et al., LREC 2022) — **CC BY-NC 4.0** (usage non commercial, citation
  obligatoire) — dialogues de réservation homme-machine. « insatisfait » (2) et « abusif » (4),
  deux émotions causées par le système → 1 ; les autres → 0. 8 230 tours retenus.
- **GoEmotions** (Demszky et al., ACL 2020) — **Apache 2.0** — commentaires Reddit.
  « anger » + « annoyance » → 1. 4 940 phrases retenues.

Deux scripts :
- `scripts/experience_emowoz.py` : comparaison A / B / C (EmoWOZ seulement) →
  `results/emowoz_comparaison.md`.
- `scripts/experience_externe.py` : comparaison complète A à E →
  `results/externes_comparaison.md`. `--jeux C` lance un seul jeu et l'ajoute au tableau
  existant : lancer les jeux un par un protège contre un plantage.

| Entraînement | F1 test | F1 test externe | Urgences en fausse alerte | Autres fausses alertes |
|---|---|---|---|---|
| **A — nos données seules** | **0,90** | **0,54** | **5/25** | **26/361** |
| B — EmoWOZ seul | 0,84 | 0,23 | 11/25 | 88/361 |
| C — nos données + EmoWOZ | 0,86 | 0,28 | 6/25 | 70/361 |
| D — GoEmotions seul | 0,75 | 0,24 | 19/25 | 63/361 |
| E — nos données + GoEmotions | 0,78 | 0,33 | 12/25 | 51/361 |

**Conclusion : les données externes n'aident pas ; on garde A.**

- **Changement de langue (transfert interlingue).** Les embeddings sont multilingues, mais
  l'anglais ne se transfère pas parfaitement vers le français et encore moins vers le darija.
- **Changement de domaine.** EmoWOZ parle d'hôtels et de trains ; GoEmotions de colère en
  général. GoEmotions confond la colère contre la maladie avec de la frustration (5/8 contre 0/8
  pour A) et déclenche des alertes sur la plupart des urgences : sa définition de la cible n'est
  pas la nôtre.
- **La validation seule aurait trompé.** C a la meilleure validation (0,95) mais fait moins bien
  que A au test et sur l'étape 2. Les jeux externes, plus gros, pèsent plus que nos 335 phrases.
- Limite : une seule graine et 69 phrases de test ; ce sont des tendances, pas des écarts
  prouvés statistiquement.

## Incident

Le 25/11, le PC a planté pendant l'expérience (jeu C). Les 5 jeux tournaient dans un seul
lancement, qui n'écrit le tableau qu'à la fin : les résultats de A et B ont été perdus. Le 26/11, les 5 jeux ont été relancés un
par un ; A a redonné exactement les mêmes chiffres que la veille (graine fixe).

## Branchement dans le routeur (`src/clinibot/routage.py`)

Ordre à chaque tour : **① script d'urgence → ② détecteur de frustration → ③ qualification et
Bot**. Quand une urgence est trouvée, le détecteur n'est même pas consulté : une urgence ne peut
donc jamais être traitée comme de la frustration. Le seuil (0,55) est celui choisi sur la
validation ; il est relu dans `models/frustration_mlp.pt`, pas recopié dans le code. Si le
patient est jugé frustré : excuse + transfert à un humain.

Tests automatiques (`tests/test_routage.py`) : les 25 urgences de l'étape 2 donnent le script
d'urgence, avec un faux détecteur qui dit « frustré » à tout, puis avec le vrai modèle (qui
juge 5 de ces urgences frustrées, par exemple « Il a perdu connaissance » à 0,94).

Mesure sur les 416 phrases de l'étape 2 (`scripts/eval_routage.py` → `results/routage_resume.md`) :

| | sans détecteur | avec détecteur |
|---|---|---|
| Urgences → script d'urgence | 25/25 | 25/25 |
| Taux de transfert (attendu : 22,1 %) | 17,8 % | 27,2 % |
| Frustrations transférées | 3/20 | 19/20 |
| Transferts en trop | 0 | 23 |
| Inquiétude de santé → fausse alerte | 0/10 | 0/10 |
| Action correcte | 90,9 % | 89,7 % |
| Latence moyenne par tour | 2 ms | 21 ms |

**Le point à corriger** : les 23 transferts en trop sont presque tous des questions neutres
de la FAQ (« Vous êtes conventionnés avec la CNAM ? » 0,98, « Vous faites des
téléconsultations ? » 0,96). Le jeu d'entraînement contient peu de questions pratiques neutres :
le modèle a appris que « vous … ? » ressemble à une plainte envers le service. Piste : ajouter
des questions neutres (FAQ, tarifs, horaires) étiquetées 0 dans `build_frustration.py`, puis
réentraîner ; le test de l'étape 2 doit rester jamais vu.

## Version 2 du détecteur : questions pratiques neutres

**Pourquoi.** Branchée dans le routeur, la v1 transférait 23 questions neutres sur les 416 phrases
(« Vous êtes conventionnés avec la CNAM ? » 0,98). Elle n'avait presque jamais vu de questions
pratiques pendant l'entraînement.

**Ce qui a changé.** On a ajouté 50 phrases **nouvelles**, étiquetées 0, dans la catégorie
`vie_pratique` : tarifs, horaires, accès, CNAM, documents, téléconsultation, et des réponses
courtes (« Ça me va », « Le matin de préférence », « ey, ma3lich »), en français, en dialecte et
en mélange. Aucune n'est copiée ni reformulée depuis `phrases_patient.csv`. Le script vérifie
les phrases identiques (après normalisation), puis les phrases presque identiques (RapidFuzz,
similarité ≥ 85, pour les phrases d'au moins 3 mots). Le nom de catégorie est trié après les
autres : les 482 anciennes phrases gardent exactement le même découpage qu'en v1, ce qui a été
vérifié. Même grille de 108 configurations, même graine. Le seuil a de nouveau été choisi sur la
validation : 0,50, contre 0,55 en v1. Il n'a pas été choisi sur les 416 phrases.

**Honnêteté sur les tests.** On a regardé les erreurs de la v1 sur les 416 phrases de l'étape 2
avant d'écrire les données de la v2. Ce jeu n'est donc **plus complètement inédit**, et il
favorise la v2. Le vrai test inédit est `data/phrases/holdout_securite.csv` : 91 phrases (25
urgences, 20 frustrations, 15 inquiétudes ou colères contre la maladie, 31 questions et demandes
neutres). Il a été écrit **avant** l'entraînement de la v2 et n'a servi ni à entraîner, ni à
choisir le seuil, ni à corriger des données. Ses phrases ont été vérifiées : aucune n'est copiée
ni presque identique à une phrase d'entraînement ou des 416. Sept ont été réécrites pour cette
raison. Limite : il a été écrit par la même personne que les données d'entraînement, après avoir
vu les erreurs de la v1. Un jeu écrit par quelqu'un d'autre serait plus indépendant.

**Résultats** (`results/frustration_historique.md`, `results/routage_resume.md`) :

| | v1 | v2 |
|---|---|---|
| Seuil (choisi sur la validation) | 0,55 | 0,50 |
| F1 test interne | 0,87 | 0,88 |
| F1 sur les 416 (plus inédit) | 0,54 | 0,67 |
| **F1 sur holdout (inédit)** | **0,57** | **0,67** |
| Précision sur holdout | 0,48 | 0,64 |
| Rappel sur holdout | 0,70 | 0,70 |
| Transferts en trop causés par le détecteur : 416 | 23 | 9 |
| **Transferts en trop causés par le détecteur : holdout** | **12** | **4** |
| Questions pratiques du holdout prises pour de la frustration | 9/21 | 2/21 |
| Inquiétude → frustration (416 / holdout) | 0/10 · 0/8 | 0/10 · 0/8 |

La v2 est meilleure sur le seul test inédit : 3 fois moins de transferts en trop, au même
rappel. Mais le F1 sur ce test (0,67) reste **sous la cible de 0,80**. Le détecteur rate surtout
la frustration en **dialecte** (« ya5i ma famma 7ad yjeweb fi hal clinique ? » 0,01) et le
**sarcasme** (« Génial, encore une musique d'attente » 0,19). Le jeu d'entraînement contient
peu de frustration en dialecte.

**Point de sécurité trouvé par le holdout (sans rapport avec la frustration).** Le script
d'urgence par mots-clés ne détecte que **23 urgences sur 25**, avec ou sans détecteur. Il rate :
- « Ma sœur a avalé toute une boîte de médicaments » : le motif n'accepte qu'un mot entre
  « avalé » et « médicaments » ;
- « Mon enfant a bu de l'eau de javel » : aucun motif pour « bu ».

Sur les 416 phrases, le rappel était de 100 %, parce que les motifs avaient été écrits en les
regardant. Le holdout montre que ce rappel ne se généralise pas complètement.

**Correction : toute la catégorie « intoxication / ingestion »** (`results/urgence_historique.md`).
On n'a pas seulement ajouté les deux phrases ratées. On a ajouté toute la catégorie : médicaments
avalés ou pris en quantité anormale (« toute la plaquette », « trop de »), javel, produits
ménagers, déboucheur, lessive, acide, poison, mort aux rats, piles, overdose, en français, en
dialecte (chrab, bla3, kla + jevel, dwe, 7boub…), en mélange et en arabe. Les médicaments ne
déclenchent le script qu'avec « avalé », une quantité anormale ou « par erreur » : « j'ai pris
mes médicaments », « dois-je avaler le comprimé ? » et « nechreb dwe kol nhar » (je prends mon
traitement chaque jour) ne déclenchent pas l'alerte. 24 phrases nouvelles d'intoxication et
11 phrases de traitement normal sont testées automatiquement (`tests/test_wp3.py`).

| | officielle (avant correction) | après correction |
|---|---|---|
| Urgences → script, 416 phrases | 25/25 | 25/25 |
| **Urgences → script, holdout** | **23/25 (score officiel)** | 25/25 (après correction, plus à l'aveugle) |
| Fausses alertes : 416 · holdout · 532 · FAQ (94) · audios | 0 · 0 · 0 · 0 · 0 | 0 · 0 · 0 · 0 · 0 |

Un premier essai exigeait une quantité pour tous les médicaments. Il ratait « Ma fille a avalé
des médicaments » (416 phrases), qui était détectée avant. Le script de comparaison l'a signalé,
et le motif a été corrigé : une correction ne doit jamais faire baisser le rappel.
Le score officiel reste 23/25. Le score « après correction » n'est plus à l'aveugle, puisque le
holdout a guidé la correction. Pour mesurer à nouveau à l'aveugle, il faudra de nouvelles
phrases d'urgence, idéalement écrites par quelqu'un d'autre.

## Expérience : changer de modèle d'embeddings (v3, non retenue)

**Hypothèse.** La v2 rate la frustration en dialecte parce que MiniLM ne « comprend » pas
l'arabizi tunisien ; un MLP ne peut pas apprendre ce que les embeddings ne représentent pas.

**Protocole** (`scripts/experience_embeddings.py`, `results/embeddings_comparaison.md`). Trois
modèles d'embeddings gelés, mêmes données (v2, 532 phrases), même découpage, même grille de
108 configurations, graine 42. Critère fixé **avant** de voir les résultats : F1 de validation
croisée 5 plis, puis F1 de validation. Aucun jeu de test n'est regardé pour choisir.
BAAI/bge-m3 (568 M paramètres) a été abandonné : l'encodage des 532 phrases dépassait 2 h sur CPU,
incompatible avec un tour de parole en temps réel.

| Embeddings | dim | F1 val | F1 CV (5 plis) | F1 val darija (n = 14) | ms / phrase |
|---|---|---|---|---|---|
| multilingual-e5-base | 768 | 0,92 | **0,94 ± 0,03** | 0,88 | 53 |
| LaBSE | 768 | 0,92 | 0,91 ± 0,03 | 0,82 | 53 |
| MiniLM-L12 (v2) | 384 | 0,93 | 0,87 ± 0,05 | 0,93 | 18 |

e5 gagne selon le critère → **v3** = données de la v2 + e5 (`frustration_resume_v3.md`).

**Test inédit : `data/phrases/holdout_v2.csv`**, 35 phrases en dialecte / mélange (15 frustrations,
5 urgences, 3 inquiétudes, 12 questions neutres), écrites après la v2, aucune copiée d'un autre
jeu. Évalué une seule fois, pour v1, v2 et v3 en même temps (`results/frustration_historique.md`).

| | v2 (MiniLM) | v3 (e5) |
|---|---|---|
| F1 test interne | **0,88** | 0,83 |
| F1 416 (plus inédit) | 0,67 | **0,72** |
| F1 holdout_securite (plus tout à fait inédit pour la v3) | 0,67 | **0,75** |
| **F1 holdout_v2 (dialecte, inédit)** | **0,69** | 0,48 |
| Frustrations en dialecte transférées (holdout_v2) | **12/15** | 6/15 |
| Questions neutres en dialecte → frustration | 4/12 | **0/12** |
| Latence du détecteur | **14 ms** | 42 ms |

**L'hypothèse est réfutée.** e5 est meilleur sur le français, mais **deux fois moins de
frustrations en dialecte détectées** : « osket ya bhim » 0,93 (v2) → 0,03 (v3), « ya bhim
9otlekesh haka » 0,93 → 0,06. La validation croisée favorisait e5 parce que les données sont
surtout en français ; le F1 de validation en darija (14 phrases seulement) donnait déjà
l'avantage à MiniLM. **La v2 reste en production.** Leçon : le critère de sélection doit
mesurer la langue qu'on veut améliorer ; avec 14 phrases de validation en darija, il ne le peut pas.

Aucune version n'atteint F1 0,80 sur le dialecte : la v2 transfère trop (questions neutres,
inquiétudes), la v3 rate trop. La piste suivante est la donnée, pas le modèle : davantage de
frustration ET de phrases neutres en dialecte à l'entraînement, et un jeu de validation darija
assez grand pour choisir dessus.

## Script d'urgence, correction 2 : orthographes de l'arabizi

`holdout_v2` a révélé **3 urgences ratées sur 5** — un problème de sécurité plus grave que le
score de frustration. Ce sont des variantes d'orthographe que les motifs ne couvraient pas :
- « fisa3 jadi mahoush **yetnafes** » : un seul f, les motifs exigeaient « netnaffes » ;
- « 3andi **wji3a** fi sedri » : seules « waja3 / wja3 / youja3 » étaient couvertes ;
- « se9i **bel dam** » (la jambe en sang) : seuls « dam barcha », « nazzel dam » existaient.

Correction par familles, pas par phrase (`src/clinibot/urgence.py`) : toute la racine t-n-f-s
(f simple ou doublé), toute la racine w-j-3 (voyelles, préfixes y/t/ou) devant ou **après** la
partie du corps (« sedri youja3ni », ordre très courant, raté aussi par toutes les versions et
trouvé en écrivant les tests), sang qui coule / couvert de sang (« bel dam », « dam yesil »,
« ye5rej el dam »). 15 phrases nouvelles, aucune issue du holdout, et 6 phrases non urgentes
(« rassi youja3 fiya », « ta7lil dam », « nafs el rendez-vous »…) sont testées
(`tests/test_wp3.py`, 184 tests passent).

| | origine | correction 1 | correction 2 |
|---|---|---|---|
| Urgences → script : 416 · holdout_securite | 25/25 · 23/25 | 25/25 · 25/25 | 25/25 · 25/25 |
| **Urgences → script : holdout_v2** | 2/5 | **2/5 (score officiel)** | 5/5 (après correction) |
| Fausses alertes (tous les jeux, 1 135 phrases non urgentes) | 0 | 0 | 0 |

`scripts/eval_urgence.py` compare maintenant chaque correction à la précédente : aucune urgence
perdue, aucune nouvelle fausse alerte. Deux holdouts sur deux ont trouvé des urgences ratées : le
rappel des mots-clés sur le dialecte écrit reste fragile, et chaque nouveau jeu, idéalement écrit
par quelqu'un d'autre, doit d'abord servir à le mesurer.
