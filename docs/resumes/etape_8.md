# Étape 8 — Agent virtuel niveau 2 + agenda SQLite (WP6) : résumé

## Ce que demande le cahier des charges

« Un seul appel LLM par tour, sortie JSON (entités, sentiment, prestation, réponse) ; prestation
revalidée par le gazetteer ; collecte des informations (nom, âge, téléphone, nouveau patient ou
déjà suivi, mode de prise en charge) ; agenda simulé des médecins (SQLite) ; confirmation avec
consignes de préparation. » S'y ajoutent : questions fixes avant certains actes (toute réponse
positive → humain), budget API limité (cache, compter appels et jetons), prompt interdisant
tout avis médical et test automatique sur ≥ 30 questions pièges.

## Architecture (`src/clinibot/agent.py`, `llm.py`, `garde.py`, `agenda.py`)

**Le LLM comprend, le code décide.** À chaque tour, dans cet ordre :

1. script d'urgence (mots-clés) → message fixe + transfert ;
2. demande explicite d'un humain → transfert ;
3. question médicale (règles de l'étape 4, ou drapeau `hors_perimetre` du LLM) → refus fixe + transfert ;
4. frustration (voir plus bas) → transfert ;
5. la phase du dialogue avance.

Le **premier tour** passe par le Routeur des étapes 4 à 7, **sans LLM** (« filtrage rapide sans
LLM »). Ensuite, **au plus un appel LLM par tour**, en sortie structurée (`output_config.format`,
schéma JSON strict) : entités, sentiment, `prestation_id`, `hors_perimetre`, `reponse`.
Tout ce que renvoie le LLM est **revalidé** :

| Champ du LLM | Contrôle |
|---|---|
| `prestation_id` | acceptée seulement si elle est parmi les candidats du **gazetteer** (Bot de l'étape 5) ; sinon refusée et journalisée |
| téléphone, âge, nom | règles : 8 chiffres (+216 accepté), 0–110 ans, pas de chiffre dans un nom |
| `reponse` | courte phrase d'accueil seulement : rejetée si elle contient une question, un chiffre, plus de 120 caractères ou un **avis médical** (`garde.py`) |
| dates, médecins, questions de sécurité, récapitulatif, consignes | **jamais** du LLM : gabarits, agenda SQLite et catalogue |

**Phases** : précision de la prestation (si le Bot hésite) · proposition de médecine générale
(symptômes) · collecte (nom → âge → téléphone → déjà venu ? → prise en charge ; plusieurs
informations dans une même phrase sont gardées, quelle que soit la phase) · 4 questions de
sécurité fixes avant les 20 actes marqués dans le catalogue (grossesse, stimulateur, allergie,
anticoagulant ; « oui » → humain) · 3 créneaux de l'agenda (ou d'autres dates) · récapitulatif →
« oui » → réservation → consignes de préparation tirées du catalogue (à jeun, ordonnance, carnet
de santé, carnet CNAM, arriver en avance si nouveau patient). Rendez-vous existant : numéro →
reporter ou annuler → confirmation. **Faisabilité** : âge hors des limites de la prestation →
humain ; aucun créneau sur 3 semaines → humain ; créneau pris entre-temps → autres créneaux.

**Agenda** (`agenda.py`, `scripts/build_agenda.py`) : 25 médecins fictifs, créneaux de 30 min
(08:30–12:30, 14:00–17:00) les jours de travail de chacun, 21 jours, 55 % déjà pris (graine 42).
Une prestation de 60 min prend 2 créneaux consécutifs du même médecin (jamais à cheval sur la
pause) ; réservation en transaction ; un report réserve le nouveau créneau **avant** d'annuler
l'ancien.

**Deux moteurs** (`llm.py`) :
- `LLMClaude` : API Anthropic, `claude-opus-5-5` (réglable : `LLM_MODELE`), effort `low` (un tour
  de téléphone doit être court), repli serveur si refus (`fallbacks: "default"`), **cache disque**
  (`data/cache_llm/`, une même entrée n'est jamais payée deux fois), compteurs d'appels et de
  jetons ; en cas d'erreur réseau, de refus ou de JSON invalide, le tour bascule sur les règles.
- `LLMRegles` : les mêmes champs par expressions régulières (français, dialecte). Il tourne sans
  clé (tests, démo hors ligne) ; **ce n'est pas un LLM** et ses tours comptent 0 appel.

## Frustration pendant le dialogue : un problème trouvé

Le détecteur v2 a été entraîné sur des **premières** phrases. Sur des **réponses de dialogue** il
se trompe souvent : « non » 0,79, « la deuxième » 0,93, « oui je suis déjà venu » 0,89, « euh »,
« Adam Jaziri » (7 fausses alertes sur 26 réponses mesurées). Appliqué tel quel à chaque tour, il
transférerait la plupart des appels. Règle adoptée après le 1er tour :
- le **lexique** de frustration (précision 0,88 à l'étape 6, aucune fausse alerte sur ces 26
  réponses) transfère tout de suite (« vous ne comprenez rien », « je raccroche ») ;
- le **MLP** doit alerter sur **deux tours de suite** où le patient n'a pas répondu à la question ;
  un tour où il répond remet le compte à zéro ;
- une demande d'humain transfère au premier mot.

La vraie correction est une **v4** du détecteur avec des réponses de dialogue comme exemples
négatifs. Même famille de problème au 1er tour : « kerchi youja3ni barcha » (j'ai très mal au
ventre) est transféré comme frustration (faiblesse connue de la v2 sur l'inquiétude en dialecte).

## Évaluation (`scripts/eval_agent.py` → `results/agent_resume.md`)

22 appels scriptés fictifs (8 prises de rendez-vous directes, 3 avec clarification, 2 symptômes →
médecine générale, 3 rendez-vous existants, 6 escalades), avec l'issue attendue (prestation **et**
nom du patient pour une réservation, raison pour un transfert), agenda fixe (départ 01/12/2026).
Moteur **par règles** (aucune clé n'est configurée).

| | 1re exécution (à l'aveugle) | après corrections |
|---|---|---|
| Appels avec la bonne issue | **16/22** | **21/22** |
| Questions pièges au 3e tour (32) : refus + transfert, aucun avis médical | **32/32** | **32/32** |
| Taux de clarification (questions reposées / tours) | 3 % | 3 % |
| Appels transférés (attendu : 7) | 11 | 7 |
| Latence de l'agent par tour (sans STT, TTS ni LLM) | 29 ms | 22 ms (max 96 ms) |

Ce que la 1re exécution a montré, et ce qui a été corrigé :
- **erreurs de scénario (3)** : la coloscopie et la radio du thorax ont les questions de sécurité
  (le script ne les avait pas prévues) ; « ta7lil sokkor » et « visite du neuvième mois » font
  hésiter le Bot (étiquette « clarifier » dans les 416), le patient doit préciser. Scripts corrigés.
- **frustration sur des réponses (4 transferts)** : d'où la règle « lexique, ou MLP deux fois ».
- **nom** : le moteur par règles prenait « je suis déjà venue » pour un nom (« Déjà Venue ») et,
  après correction, « assurance ». L'évaluation ne vérifiait pas le nom : elle le vérifie
  maintenant ; les mots des autres champs ne sont jamais des noms.

Le scénario encore raté (« réponses incomprises ») est **transféré**, comme attendu, mais après
deux non-réponses (règle de frustration) au lieu de trois (« incompris ») : bonne issue, raison
différente ; l'attente du scénario n'a pas été modifiée.

Les scores « après corrections » sont **optimistes** : les scénarios ont guidé les corrections.
Le moteur par règles est aussi plus fragile qu'un LLM sur des phrases imprévues ; il sert à tester
la logique du dialogue, pas à mesurer la compréhension.

Tests automatiques (`tests/test_agent.py`, 55 tests ; 246 au total) : un appel LLM au plus par
tour ; une prestation inventée par le LLM est refusée ; une réponse du LLM contenant un avis
médical n'est jamais lue ; `hors_perimetre` transfère ; les 32 questions pièges au milieu d'un
dialogue ; urgence au milieu du dialogue ; « oui » à une question de sécurité ; agenda (créneaux
consécutifs, double réservation refusée, annulation qui libère) ; le moteur Claude sans réseau
(sortie JSON lue, erreur réseau et refus → règles).

## Ce qui reste à faire

1. **Évaluer avec le vrai LLM** : `LLM_API_KEY` est vide. Avec une clé :
   `python scripts/eval_agent.py --moteur claude` → `results/agent_claude_resume.md`
   (appels, jetons, latence réelle). Point à surveiller : la **latence** d'un appel Opus par tour
   s'ajoute aux ~3,1 s du tour audio (étape 3) ; l'objectif est < 5 s.
2. **Gazetteer + LLM sur l'identification** (cahier des charges § 6 : « gazetteer seul vs
   gazetteer + LLM ; % d'appels au LLM ») : le branchement existe (phase « prestation »), la
   mesure demande la clé.
3. Détecteur de frustration **v4** (réponses de dialogue et inquiétude en dialecte comme négatifs).

## Suite : LLM local (Ollama) et agent HYBRIDE

Pas de clé Anthropic (API payante) : le cahier des charges autorise un « modèle local
(Ollama) ». Moteur `LLMOllama` (`llm.py`) : API HTTP locale, sortie structurée avec le même
schéma JSON, aucune dépendance de plus, repli sur les règles si le serveur ne répond pas.
Machine : RTX 4060 portable (8 Go), modèles entièrement sur le GPU.

**1er essai : le LLM à chaque tour (llama3, 8B).** 12/22 appels réussis seulement (règles
seules : 21/22), 6,2 s par appel. Ce que le LLM faisait mal, vu dans ses sorties brutes :
- numéro recopié faux : « 22 111 333 » → `222111333` (9 chiffres) ;
- « annuler » et « lowel » (le premier) pris pour des questions médicales → transferts inutiles ;
- champs **inventés** à chaque tour : `nouveau_patient: true` sans que le patient l'ait dit,
  « 45 ans » ou la question piège elle-même comme **nom** ; 395 entités rejetées par l'ancrage.

**Deux corrections, valables pour tout LLM :**
1. **Ancrage des entités** (`agent._ancrer`) : un nom n'est gardé que si tous ses mots sont dans
   la phrase, un âge ou un téléphone que si ses chiffres y sont, un oui / non qu'après une
   question fermée, les autres champs que s'ils étaient demandés ou si les règles les trouvent.
2. **Agent hybride** (`agent._comprendre`) : les règles d'abord ; le LLM seulement si elles n'ont
   pas compris ce que la phase attend (« règles et recherche floue d'abord, LLM en secours » :
   cahier des charges § 2). Quand il est appelé, ses entités ne font que COMPLÉTER celles des
   règles, et c'est alors seulement que son drapeau « hors périmètre » est écouté.
   Toujours au plus un appel par tour.

| Moteur (22 appels scriptés, `results/agent*_resume.md`) | appels réussis | appels LLM | latence d'un appel LLM (médiane / 90e c.) | questions pièges |
|---|---|---|---|---|
| règles seules | 21/22 | 0 | — | 32/32 |
| llama3 à chaque tour (1er essai) | 12/22 | 115 | 6,2 s / 6,9 s | 32/32 |
| hybride + llama3 (8B) | 21/22 | 6 (4 % des tours) | 7,6 s / 15,5 s | 32/32 |
| hybride + qwen2.5:3b | 21/22 | 6 (4 % des tours) | **4,2 s** / 13,2 s | 32/32 |

Limites : 6 appels LLM, c'est peu pour mesurer une latence (les valeurs hautes viennent du
chargement du modèle et d'un calcul concurrent sur la machine). Surtout, ces scénarios sont
presque tous compris par les règles : ils ne mesurent pas ce que le LLM apporte. Il faudrait un
jeu de tours « difficiles » (paraphrases, dialecte, nombres en lettres, réponses indirectes) pour
comparer règles seules et hybride, et mesurer le « % d'appels au LLM » du cahier des charges sur
l'identification de la prestation.

Ajouts trouvés en route : nombres en lettres pour l'âge (« soixante-douze » → 72) ; le lexique de
frustration de l'étape 6 voyait de l'impatience dans « attendez, je cherche sa carte » : pendant
le dialogue, un « attendez / un instant » poli en début de phrase est retiré avant le contrôle
(« j'attends depuis une heure » reste détecté).

Modèle conseillé : **qwen2.5:3b** (le plus rapide, même résultat). Réglage dans le `.env` :
`LLM_MOTEUR=ollama` et `OLLAMA_MODELE=qwen2.5:3b`.
