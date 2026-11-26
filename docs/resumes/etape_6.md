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
