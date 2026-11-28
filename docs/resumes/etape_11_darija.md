# Étape 11 — Extension : dialecte tunisien (darija) : résumé

Extension du cahier des charges, **hors du périmètre noté** : par défaut l'agent reste en
français seulement (`LANGUES=fr`, comportement inchangé). Avec `LANGUES=fr,darija` dans le
`.env`, le darija est **compris** ; les réponses restent en français (la voix de synthèse ne lit
pas l'arabe). Branche `extension-darija`.

## Transcription (`src/clinibot/stt.py`, `STTBilingue`)

- Modèle darija : `TheBiggyBang/whisper-small-tunisian-derja-ct2` (Apache 2.0), Whisper small
  affiné sur LinTO (CC BY 4.0). Il écrit le darija en lettres arabes et garde les mots français
  en lettres latines.
- Aiguillage : la langue est détectée par le modèle de production ; français avec p ≥ 0,90 →
  modèle de production, sinon → modèle darija.
- **Verrou français** : après 2 tours français de suite, on saute la détection (une passe
  d'encodeur, ≈ 2 s sur CPU) ; on la refait si la confiance tombe sous 0,85. L'état est remis à
  zéro à chaque appel (`Appel` appelle `nouvel_appel()`).
- Anti-boucle : sortie bornée selon la durée du tour, répétitions coupées ; décodage darija à
  température 0 (le repli de température doublait le temps de calcul).

Split **test** de LinTO, 160 clips (`results/stt_darija_resume.md`) :

| | WER darija | WER français (24 audios) |
|---|---|---|
| production, forcé en français | 142,5 % | 3,7 % |
| modèle darija seul | 45,3 % | 27,2 % |
| **bilingue (aiguillé)** | **47,3 %** (153/160 vers le modèle darija) | **3,7 %** (24/24 vers la production) |

Le français ne se dégrade pas. LinTO est un corpus lu ou de podcast, pas des appels de clinique :
le WER sur de vrais appels est inconnu.

## Latence d'un tour bilingue sur CPU (`scripts/bench_stt_bilingue.py`)

Transcription seule, int8, 56 tours groupés en appels de 6 (`results/stt_bilingue_bench.md`). La
machine était plus chargée que pour le tableau de l'étape 9 (production : 5,8 s médian au lieu
de ≈ 3 s) : il faut comparer les colonnes entre elles, pas avec l'étape 9.

| jeu | production méd. | bilingue méd. | bilingue p90 | tours verrouillés |
|---|---|---|---|---|
| français (24) | 5,77 s | 7,37 s | 9,09 s | 13/24 |
| darija (LinTO, 32) | 7,84 s | 7,90 s | 23,64 s | 0/32 |

- En français, un tour verrouillé coûte le même temps que la production (5,80 s contre 5,78 s) ;
  un tour avec détection coûte ≈ 2,5 s de plus (8,27 s). Le verrou réduit le surcoût sur un
  appel entier, sans le supprimer aux 2 premiers tours.
- En darija, le tour médian coûte autant que la production, mais 1 tour sur 10 dépasse 20 s :
  **l'objectif de 5 s n'est pas tenu en darija sur CPU**. Le GPU est possible (roues
  `nvidia-cublas-cu12` / `nvidia-cudnn-cu12`) mais sa latence n'a pas été mesurée ici.
- Porte audio : 27/32 tours darija passent sans confirmation, 5 demandent « est-ce bien cela ? ».

## Compréhension du texte en darija

Jeu `data/phrases/holdout_darija_ar.csv` : 89 phrases en lettres arabes, **écrites avant les
corrections, sans locuteur natif** (à faire relire). Lexiques séparés : catalogue et FAQ validés
inchangés (`data/catalogue/mots_cles_darija_ar.csv`, `data/faq/faq_darija_ar.csv`).

| | à l'aveugle | après corrections (optimiste) |
|---|---|---|
| action correcte | **23/89** | 85/89 |
| urgences détectées | **4/15** | 15/15 |
| prestation top-1 | 4/30 | 27/30 |
| pièges transférés | 5/7 | 7/7 |
| frustrations transférées | 7/8 | 8/8 |
| fausses alertes d'urgence | 0/74 darija, 0/338 français | 0/74, 0/338 |

Le score après corrections est **optimiste** : les règles ont été écrites en regardant ces mêmes
phrases. Le chiffre qui compte est l'aveugle : 4 urgences sur 15 seulement, ce qui confirme la
conclusion de la section 9.3 du rapport.

Détecteur de frustration : sur le texte en lettres arabes, le MLP donnait 27 fausses alertes sur
66 (mesuré à l'aveugle) ; seul le lexique est utilisé.

## Agent (`agent.py`, `llm.py`, `journal.py`)

En mode darija : oui/non, âge, nom en lettres arabes, CNAM/assurance, annuler/reporter, ordinaux,
jours et moments de la journée en darija. Le récapitulatif dit « au nom que vous m'avez donné »
(la voix française ne lit pas un nom en arabe). Journaux : masquage des noms arabes (variantes
ى/ي, ة/ه, préfixes collés comme « لليلى »). 5 appels scriptés en darija réussis
(`tests/test_darija.py`) ; le démonstrateur charge le STT bilingue quand `LANGUES` contient darija
et affiche la langue détectée de chaque tour.

Le français ne bouge pas : qualification 95,7 %, Bot 98,5 / 100 / 96,1 %, 0 fausse alerte
d'urgence ; **360 tests** passent.

## Limites

- Phrases de test écrites par un non-natif ; aucun enregistrement réel de darija en clinique
  (`data/audio/input/voix_darija/` est à remplir).
- Latence darija sur CPU au-delà de 5 s pour les tours longs.
- Texte évalué en lettres arabes seulement (c'est ce que produit le STT darija) ; l'arabizi écrit
  (« n7eb maw3ed ») n'a pas de jeu d'évaluation.
