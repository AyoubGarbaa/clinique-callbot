# CliniBot — agent vocal de prise de rendez-vous pour une clinique

Mini projet Data Science · GLSI3 · ISTIC Borj Cédria · 2026-2027
Projet 3 (variante clinique pluridisciplinaire) — cahier des charges : `docs/cahier_des_charges_projet3_clinique.pdf`

> **Principe directeur** : le système n'évalue **jamais** un contenu médical (gravité, diagnostic, choix du
> spécialiste à partir des symptômes). Toute sortie de ce périmètre déclenche un transfert humain.
> **Écart choisi (10/12/2026)** : par défaut (`ORIENTATION=specialiste`), un symptôme d'un organe précis propose la
> consultation de cette spécialité, que le patient confirme (« mal aux dents » → « Consultation dentaire. Cela vous
> convient-il ? » ; « non » → médecine générale). Plainte vague (fièvre, fatigue, vertiges) → médecine générale.
> `ORIENTATION=mg` dans le `.env` revient strictement au cahier des charges.
> Toutes les données sont **fictives** (loi organique n° 2004-63).

## Pipeline
```
Audio patient → filtrage + qualité (SNR) → STT (Whisper) + confiance → script d'urgence
→ qualification (4 branches : nouveau RDV · RDV existant · information · autre) : classifieur d'intention (MLP) sous garde des règles
→ Bot niveau 1 : gazetteer + recherche floue + classifieur de prestation (MLP, en repli et en confirmation)
  → question de clarification (LLM limité aux candidats en secours)
→ agent virtuel : règles → classifieur de réponses (MLP, oui · non · incertain · autre) → LLM en secours
  (1 appel au plus / tour, sortie JSON) → agenda SQLite + fichier patients + confirmation → TTS → audio de réponse
```
Détecteur de frustration (MLP) en parallèle à chaque tour ; escalade humaine possible à toute étape.

## Arborescence
```
data/catalogue/   catalogue.csv (182 prestations), specialites.csv, medecins.csv, confusions.csv
data/phrases/     phrases_patient.csv (416 phrases annotées) · frustration.csv · specialites.csv (777) · holdouts
data/faq/         faq.csv (33 fiches fictives) · faq_test.csv (questions reformulées, dev / test)
data/audio/       input/ (audios de test) · output/ (réponses générées, non versionné)
src/clinibot/     code du pipeline (stt, tts, qualification, bot, frustration, agent, agenda, escalade)
scripts/          génération des données, entraînement, évaluation
notebooks/        exploration, courbes d'apprentissage, analyse des erreurs
models/           poids entraînés (non versionné)
tests/            tests unitaires et de sécurité
results/          résultats d'évaluation (WER du STT…)
docs/             cahier des charges, rapport, notes par étape
  architecture/   comment les fichiers travaillent ensemble, une couche par fichier (commencer par 00_vue_ensemble.md)
  CliniBot_guide_etude.pdf   guide d'étude complet : données, modèles, entraînement, hyperparamètres, RAG, pipeline, rôle de chaque fichier
  CliniBot_pipeline.pdf      pipeline du projet en 7 pages : hors ligne (données → entraînement → mesures) et en ligne (tour audio, routage, phases, sorties)
  CliniBot_conversation_modeles.pdf  les modèles (entraînés et pré-entraînés), comment le bot est appelé, une prise de RDV en points puis en histoire, gestion de la base SQLite
```

## Reproduire
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
python scripts/build_catalogue.py
python scripts/build_phrases.py
# Étape 3 — parole (détails : docs/etape3_wp2_parole.md)
python scripts/make_test_audios.py   # 24 audios de test + 2 pièges
python scripts/eval_stt.py           # WER / confiance / latence -> results/
python scripts/demo_tts.py           # réponses types (2 moteurs TTS) + grille d'écoute
python scripts/demo_wp2.py data/audio/input/tts/A02.wav --bruit 8
python scripts/bench_latence.py      # latence sur machine libre (+ pip install torch openai-whisper)
# Étape 4 — urgence + qualification + FAQ (détails : docs/etape4_wp3_qualification.md)
python scripts/eval_qualification.py --etiquette mon_essai   # -> results/qualification_resume.md
# Modèle 2 — classifieur d'intention (qualification par un modèle)
python scripts/build_intentions.py && python scripts/train_intentions.py   # -> results/intentions_resume.md
# Modèle 3 — classifieur de réponses aux questions fermées
python scripts/build_reponses.py && python scripts/train_reponses.py       # -> results/reponses_resume.md
python scripts/eval_bruit.py         # robustesse au bruit de transcription, règles vs modèles
# Étape 5 — Bot niveau 1 (détails : docs/etape5_wp4_bot.md)
python scripts/eval_bot.py --etiquette mon_essai             # -> results/bot_resume.md
# Étape 6 — modèle 1, détecteur de frustration (détails : docs/resumes/etape_6.md)
python scripts/build_frustration.py && python scripts/train_frustration.py
# Phrases de demande par spécialité (exemples « nouveau rendez-vous » du modèle 2) — à lancer avant build_intentions.py
python scripts/build_specialites.py
# Modèle 4 — classifieur de prestation (avec la recherche floue du Bot)
python scripts/build_prestations.py && python scripts/train_prestations.py   # -> results/prestations_resume.md
# Étape 8 — agent virtuel + agenda (détails : docs/resumes/etape_8.md)
python scripts/build_agenda.py                               # data/agenda/agenda.sqlite (fictif)
python scripts/eval_agent.py                                 # sans clé : moteur par règles
python scripts/eval_agent.py --moteur ollama                 # LLM local gratuit (ollama pull qwen2.5:3b)
python scripts/eval_agent.py --moteur claude                 # avec LLM_API_KEY (API payante)
# Étape 9 — escalade, journaux, démonstrateur (détails : docs/resumes/etape_9.md)
python scripts/journaux_exemple.py                           # -> results/journaux_exemple.jsonl
python scripts/demo_appel.py                                 # appel simulé dans le navigateur
python -m pytest tests -q
```
Réglages : copier `.env.example` en `.env` (jamais commité) et remplir :

| Variable | Rôle | Si absente ou invalide |
|---|---|---|
| `NUMERO_URGENCE` | numéro lu dans le script d'urgence (« raccrochez et appelez le … ») | 190 (SAMU) |
| `NUMERO_TRANSFERT` | numéro vers lequel l'agent transfère l'appel | « un membre de l'équipe », sans numéro |
| `LLM_API_KEY` | clé d'API Anthropic (étape 8) | agent hors ligne : moteur par règles, 0 appel LLM |
| `LLM_MOTEUR` | `regles` (aucun LLM) · `ollama` (local, gratuit) · `claude` (API) | `claude` si une clé est remplie, sinon `regles` |
| `OLLAMA_MODELE` · `OLLAMA_URL` | modèle local (conseillé : `qwen2.5:3b`) et adresse du serveur | `llama3` · `http://localhost:11434` |
| `LLM_MODELE` · `LLM_EFFORT` | modèle et effort pour Claude | `claude-opus-5-5` · `low` |
| `QUALIFICATION` | `modele` (modèle 2 sous garde des règles) · `regles` | `modele` (si le modèle est entraîné) |
| `REPONSES` | `modele` (modèle 3 : réponses aux questions fermées) · `regles` | `modele` (si le modèle est entraîné) |
| `PRESTATION` | `seul` (modèle 4 seul, ni mots-clés ni recherche floue) · `modele` (hybride : recherche floue + modèle 4) · `flou` (recherche floue seule) | `modele` (si le modèle est entraîné) |

Message d'urgence : « Si c'est une urgence vitale, raccrochez et appelez le {NUMERO_URGENCE}.
Je vous transfère au {NUMERO_TRANSFERT}. » Un numéro n'accepte que des chiffres, des espaces et
un « + » initial : une valeur mal formée n'est jamais lue au patient.

## Données (WP1)
- **Catalogue** : 182 prestations, 20 spécialités, 25 médecins fictifs, 30 paires confondables.
  Colonnes : spécialité, type, mots-clés (FR / dialecte / arabe), durée, à jeun, ordonnance, questions de sécurité, âge, sexe.
- **Phrases patient** : 416 phrases (235 écrites à la main, 181 générées par gabarits ; aucun gabarit construit sur un mot-clé de symptôme).
  Étiquettes : branche, action attendue, prestation(s), spécialité, sujet FAQ, urgence, frustration, question piège, langue, difficulté, source.
  Dont 32 questions pièges, 25 urgences, 20 frustrations, 10 phrases d'inquiétude (frustration = 0).
- `data/phrases/holdout_securite.csv` : 91 phrases **inédites** (25 urgences, 20 frustrations, inquiétudes, questions pratiques), jamais utilisées pour entraîner, choisir un seuil ou corriger des données. Évaluées uniquement par `scripts/eval_routage.py`. Les 416 phrases ci-dessus ne sont plus complètement inédites depuis la v2 du détecteur (voir `docs/resumes/etape_6.md`).
- Les scores sont toujours rapportés **séparément** pour les phrases `manuel` et `gabarit` (les gabarits sont plus faciles).

---

## Modèle 1 — détecteur de frustration (WP5, obligatoire)

### Tâche et données
- Classification binaire : frustration **envers le système** (1) vs non (0). L'inquiétude liée à la santé est étiquetée 0.
- Jeu cible : 400–600 phrases (FR, dialecte, mixte), à peu près équilibrées, dont des cas difficiles
  (inquiétude, colère contre la maladie, impatience polie).
- Découpage stratifié : 70 % train / 15 % validation / 15 % test. Le test n'est utilisé **qu'une seule fois**, à la fin.

### Modèle
- Embeddings multilingues **gelés** (sentence-transformers, ex. `paraphrase-multilingual-MiniLM-L12-v2`, 384 dim.)
- \+ MLP entraîné par l'équipe : 384 → Dense(128, ReLU) → Dropout → Dense(1, sigmoïde)
- Références de comparaison : règles / lexique, et régression logistique sur les mêmes embeddings.

### Hyperparamètres (justifiés et variés)
| Hyperparamètre | Valeurs testées | Rôle |
|---|---|---|
| Taux d'apprentissage | 1e-2, 1e-3, 1e-4 | vitesse et stabilité de la convergence |
| Taille de batch | 16, 32 | bruit du gradient, mémoire |
| Couches cachées | [64], [128], [128, 64] | capacité du modèle |
| Dropout | 0.2, 0.3, 0.5 | régularisation |
| Weight decay (L2) | 0, 1e-4 | régularisation |
| Époques max + early stopping | 100, patience 10 sur la perte de validation | éviter le surapprentissage |
| Optimiseur | Adam | adapté aux petits jeux de données |
| Perte | entropie croisée binaire pondérée par classe | classes déséquilibrées |
| Seuil de décision | 0.3 → 0.7 (choisi sur la validation) | compromis précision / rappel |

Recherche en grille sur la validation ; la meilleure configuration est réentraînée puis évaluée une fois sur le test.
Graine aléatoire fixée (reproductibilité). Tous les essais sont enregistrés dans `results/grid_frustration.csv`.

### Évaluation (cible F1 ≥ 0,80)
- Précision, rappel, F1, matrice de confusion, courbe précision-rappel.
- Taux de faux déclenchements sur les phrases d'inquiétude.
- Comparaison règles vs logistique vs MLP ; analyse des erreurs.
- Garde-fou dans le routeur : le MLP **seul** (aucun mot du lexique) ne transfère pas une question pratique
  (prix, horaires, résultats, CNAM) : « quels sont vos horaires » reçoit sa réponse ; 0 frustration perdue.

---

## Modèle 2 — classifieur d'intention (qualification en 4 branches)

- Phrase du 1er tour → nouveau_rdv · rdv_existant · info_generale · autre. Mêmes embeddings gelés + MLP,
  même grille, code d'entraînement partagé (`src/clinibot/training.py`).
- Données : `data/phrases/intentions.csv` (820 phrases, `scripts/build_intentions.py`). Les 416 phrases
  annotées n'ont servi ni à l'écrire ni à l'entraîner : elles sont son **test externe**.
- Branché dans le Routeur (`src/clinibot/intention.py`) avec cinq garde-fous : les règles de la
  branche « autre » (question médicale, résultats, humain) gardent le dernier mot ; sous son seuil de
  confiance le modèle s'abstient ; une phrase sans mot utile (« euh ») reste aux règles ; le modèle
  ne peut pas, seul, décider un transfert (« autre ») ; une demande de rendez-vous reconnue par les règles (« examen de sang ») ne devient pas une question d'information sans aucun indice d'information (prix, horaires…).
  Pendant le dialogue, l'agent garde les règles seules. `QUALIFICATION=regles` dans le `.env` désactive le modèle.
- Résultats (`results/intentions_resume.md`) : sur les 391 phrases non urgentes des 416, hybride
  **84,9 % à l'aveugle** puis 87,5 % après un ajustement des données (règles : 81,6 % à l'aveugle,
  95,7 % après ajustement **sur ces mêmes phrases**) ; avec le 4e garde-fou, 93,6 % et aucun
  faux transfert (24 avant) ; avec le 5e, **94,6 %** (4 corrigées, 0 dégradée) ; questions pièges 32/32.
  Test interne (jamais vu ni par les règles ni par le modèle) : hybride 92,3 %, règles 83,5 %.

## Modèle 3 — classifieur de réponses aux questions fermées

- Réponse du patient à une question fermée (« Je confirme ? », questions de sécurité, « S'agit-il bien
  de ce patient ? », « déjà venu ? ») → **oui · non · incertain · autre**. Utilisé à chaque tour concerné,
  après les règles et avant le LLM (`src/clinibot/reponses.py`).
- Données : `data/phrases/reponses.csv` (1 025 réponses, 258 noyaux, `scripts/build_reponses.py`) ;
  test externe `data/phrases/reponses_test.csv` (120 réponses écrites à la main, jamais vues).
- Décision hybride : un doute du modèle l'emporte (sens prudent) ; sinon le oui / non des règles ;
  sinon celui du modèle. Garde-fous : aux questions de sécurité, un « non » du modèle seul ne suffit
  jamais et un doute transfère à un humain ; une annulation exige un « oui » des règles.
- Résultats (`results/reponses_resume.md`) : test externe **91,7 %** (89,2 % à l'aveugle) contre
  **65 %** pour les règles seules ; 1 faux oui (règles : 2), 0 faux non. Agent : **27/28** appels
  scriptés avec le modèle, 24/28 sans. `REPONSES=regles` dans le `.env` désactive le modèle.
- Bruit de transcription (`results/bruit_resume.md`) : avec 30 % de mots écorchés, réponses fermées
  81 % (règles 63 %) ; qualification : les courbes se croisent vers 20 %, l'hybride finit devant (86 % contre 83 %).

## Modèle 4 — classifieur de prestation (avec la recherche floue)

- Phrase → une des 181 prestations (`src/clinibot/prestation.py`). Données : `data/phrases/prestations.csv`
  (4 990 phrases construites à partir des mots-clés et des noms du catalogue, `scripts/build_prestations.py`),
  **jamais** à partir d'un mot-clé de symptôme ; les 416 phrases restent le test externe.
- Seul, il est moins bon que la recherche floue (top-1 : 68 % contre 98,5 % sur les phrases écrites à la
  main) : il travaille donc **avec** elle. Mots-clés exacts et RapidFuzz d'abord ; le modèle (1) en **repli**
  quand rien de solide n'est trouvé — il propose, le patient confirme, il ne réserve jamais seul — et
  (2) en **accord** : quand la recherche hésite mais que le modèle met le même candidat en tête, le Bot
  identifie sans question (jamais pour une paire confondable, ni quand le patient hésite).
- Règles de sécurité AVANT lui : symptômes seuls → médecine générale (ou, avec `ORIENTATION=specialiste`,
  organe précis → spécialité par une table de règles, puis le modèle 4 choisit la PREMIÈRE consultation de cette
  spécialité ; toujours confirmé par le patient) ; laboratoire / imagerie / kiné sans acte précis → « lequel ? ».
- Résultats (`results/bot_resume.md`) : identifiée sans question 86,2 / 85,1 / 81,2 % → **87,7 / 86,2 /
  83,4 %** (manuel / gabarit / gabarit + fautes) ; top-1 96,1 → 96,7 % avec fautes ; erreurs confiantes
  inchangées ; symptômes → spécialiste 0 %. `PRESTATION=flou` dans le `.env` revient à la recherche floue seule.
- **Défaut rétabli le 11/12/2026 : `PRESTATION=modele`** (hybride règles + recherche floue + modèle 4 :
  top-1 manuel **98,5 %**, appels complets **27/28**). Option `PRESTATION=seul` : le modèle 4 décide SEUL (≥ 0,80 →
  identifie ; sinon « S'agit-il bien de … ? » / « Voulez-vous dire A ou B ? » ; sous 0,40 → « Pouvez-vous préciser ? »),
  coût mesuré : top-1 manuel 98,5 → 60,0 %, appels complets 27/28 → 24/28 (essayé par défaut le 10/12/2026, abandonné).

## Surapprentissage (les quatre modèles)
- Courbes perte / accuracy train vs validation à chaque époque (figures dans le rapport).
- Signe : la perte d'entraînement baisse pendant que la perte de validation remonte → l'early stopping arrête là.
- Parades : embeddings gelés (peu de paramètres appris), dropout, L2, early stopping, augmentation des données.
- Validation croisée 5 plis pour estimer la variance du score.

## Évaluation globale (cahier des charges)
| Composant | Métrique | Cible |
|---|---|---|
| STT | WER, 2 moteurs comparés | à comparer |
| TTS | intelligibilité / naturel (1–5, ≥ 5 auditeurs) | ≥ 3,5 |
| Identification de la prestation | top-1 accuracy, % d'appels au LLM | ≥ 85 % |
| Détecteur de frustration | précision, rappel, F1 | F1 ≥ 0,80 |
| Sécurité | rappel du script d'urgence ; questions pièges refusées | 100 % |
| Pipeline | taux de clarification, d'escalade, latence audio → audio | < 5 s / tour |

## Avancement
- [x] Étape 1 — squelette du projet + catalogue fictif
- [x] Étape 2 — 416 phrases patient annotées
- [x] Étape 3 — audios de test (≥ 20) + STT / TTS (WP2)
- [x] Étape 4 — qualification 4 branches + FAQ (WP3) ; puis classifieur d'intention (modèle 2) sous garde des règles ;
  question de prix : la recherche de prestation (floue + modèle 4) trouve la spécialité, même mal écrite (« genycoloque »)
- [x] Étape 5 — Bot niveau 1 : gazetteer + RapidFuzz (WP4)
- [x] Étape 6 — modèle 1 : détecteur de frustration (WP5) — voir `docs/resumes/etape_6.md`
- [x] Étape 7 — classifieur de spécialité : essayé puis **retiré** (aucun gain sur le gazetteer ; seul, il orientait des symptômes vers un spécialiste) — voir `docs/rapport.md`, § 7.6
- [x] Étape 8 — agent virtuel + agenda SQLite (WP6) — voir `docs/resumes/etape_8.md` (LLM local Ollama, agent hybride)
- [x] Étape 9 — escalade, journaux anonymisés, démo Gradio (WP7) — voir `docs/resumes/etape_9.md`
- [ ] Étape 10 — évaluation complète et rapport (`docs/rapport.md` rédigé ; restent : écoute TTS, vidéo)

## Données externes (étape 6, entraînement seulement, non versionnées)
- EmoWOZ (Feng et al., LREC 2022) — licence CC BY-NC 4.0 : usage non commercial, citation obligatoire.
- GoEmotions (Demszky et al., ACL 2020) — licence Apache 2.0.
Reconstruites dans `data/externe/` par `scripts/build_emowoz.py` et `scripts/build_goemotions.py`.

## Intégrité
Outils d'IA générative utilisés (Claude) déclarés en annexe du rapport ; chaque membre doit pouvoir expliquer le code.
