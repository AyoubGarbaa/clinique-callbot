# CliniBot — agent vocal de prise de rendez-vous pour une clinique

Mini projet Data Science · GLSI3 · ISTIC Borj Cédria · 2026-2027
Projet 3 (variante clinique pluridisciplinaire) — cahier des charges : `docs/cahier_des_charges_projet3_clinique.pdf`

> **Principe directeur** : le système n'évalue **jamais** un contenu médical (gravité, diagnostic, choix du
> spécialiste à partir des symptômes). Toute sortie de ce périmètre déclenche un transfert humain.
> Toutes les données sont **fictives** (loi organique n° 2004-63).

## Pipeline
```
Audio patient → filtrage + qualité (SNR) → STT (Whisper) + confiance → script d'urgence
→ qualification (4 branches : nouveau RDV · RDV existant · information · autre) : classifieur d'intention (MLP) sous garde des règles
→ Bot niveau 1 : gazetteer + recherche floue → classifieur de spécialité (MLP) → LLM en secours
→ agent virtuel (1 appel LLM / tour, sortie JSON) → agenda SQLite + confirmation → TTS → audio de réponse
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
# Modèle 3 — classifieur d'intention (qualification par un modèle)
python scripts/build_intentions.py && python scripts/train_intentions.py   # -> results/intentions_resume.md
# Étape 5 — Bot niveau 1 (détails : docs/etape5_wp4_bot.md)
python scripts/eval_bot.py --etiquette mon_essai             # -> results/bot_resume.md
# Étapes 6–7 — modèles (détails : docs/resumes/etape_6.md, etape_7.md)
python scripts/build_frustration.py && python scripts/train_frustration.py
python scripts/build_specialites.py && python scripts/train_specialites.py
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

---

## Modèle 2 — classifieur de spécialité (extension, filtre A du Bot)

### Tâche
- Classification multi-classe : phrase du patient → une des 20 spécialités.
- Les phrases ne décrivant **que des symptômes** sont étiquetées MG (médecine générale) :
  le modèle n'oriente jamais vers un spécialiste à partir de symptômes (principe directeur).

### Données
- 30–50 phrases par spécialité (~800), FR / dialecte / mixte, paraphrases et fautes de frappe.
- Découpage stratifié 70 / 15 / 15, test utilisé une seule fois.

### Modèle
- Mêmes embeddings gelés + MLP : 384 → Dense(128, ReLU) → Dropout → Dense(20, softmax).
- Perte : entropie croisée ; mêmes hyperparamètres testés que le modèle 1 ; seuil de confiance réglé sur la validation.
- Code d'entraînement partagé avec le modèle 1 : `src/clinibot/training.py`.

### Place dans le pipeline
gazetteer + recherche floue → si **rien** n'est reconnu : MLP, **sous garde** → s'il dit MG avec une probabilité ≥ seuil : proposition de médecine générale → sinon question de clarification (LLM avec candidats seulement : étape 8).
Le MLP n'ajoute **jamais** une spécialité non nommée par le patient : seul, il choisit un spécialiste à partir de symptômes (« mal au ventre depuis trois jours » → gastro à 0,87). Voir `docs/resumes/etape_7.md`.

### Évaluation
- Top-1 et top-3 accuracy, F1 macro, matrice de confusion (confusions attendues : orthopédie / rhumatologie / kiné).
- Comparaison sur le même test : gazetteer seul · MLP seul · gazetteer + MLP · gazetteer + MLP + LLM,
  avec le % d'appels au LLM et la latence.

---

## Modèle 3 — classifieur d'intention (qualification en 4 branches)

- Phrase du 1er tour → nouveau_rdv · rdv_existant · info_generale · autre. Mêmes embeddings gelés + MLP,
  même grille, code d'entraînement partagé (`src/clinibot/training.py`).
- Données : `data/phrases/intentions.csv` (820 phrases, `scripts/build_intentions.py`). Les 416 phrases
  annotées n'ont servi ni à l'écrire ni à l'entraîner : elles sont son **test externe**.
- Branché dans le Routeur (`src/clinibot/intention.py`) avec trois garde-fous : les règles de la
  branche « autre » (question médicale, résultats, humain) gardent le dernier mot ; sous son seuil de
  confiance le modèle s'abstient ; une phrase sans mot utile (« euh ») reste aux règles.
  Pendant le dialogue, l'agent garde les règles seules. `QUALIFICATION=regles` dans le `.env` désactive le modèle.
- Résultats (`results/intentions_resume.md`) : sur les 391 phrases non urgentes des 416, hybride
  **84,9 % à l'aveugle** puis 87,5 % après un ajustement des données (règles : 81,6 % à l'aveugle,
  95,7 % après ajustement **sur ces mêmes phrases**) ; questions pièges 32/32 transférées.
  Test interne (jamais vu ni par les règles ni par le modèle) : hybride 92,3 %, règles 83,5 %.

## Surapprentissage (les trois modèles)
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
- [x] Étape 4 — qualification 4 branches + FAQ (WP3) ; puis classifieur d'intention (modèle 3) sous garde des règles
- [x] Étape 5 — Bot niveau 1 : gazetteer + RapidFuzz (WP4)
- [x] Étape 6 — modèle 1 : détecteur de frustration (WP5) — voir `docs/resumes/etape_6.md`
- [x] Étape 7 — modèle 2 : classifieur de spécialité (extension), sous garde — voir `docs/resumes/etape_7.md`
- [x] Étape 8 — agent virtuel + agenda SQLite (WP6) — voir `docs/resumes/etape_8.md` (LLM local Ollama, agent hybride)
- [x] Étape 9 — escalade, journaux anonymisés, démo Gradio (WP7) — voir `docs/resumes/etape_9.md`
- [ ] Étape 10 — évaluation complète et rapport (`docs/rapport.md` rédigé ; restent : écoute TTS, vidéo)

## Données externes (étape 6, entraînement seulement, non versionnées)
- EmoWOZ (Feng et al., LREC 2022) — licence CC BY-NC 4.0 : usage non commercial, citation obligatoire.
- GoEmotions (Demszky et al., ACL 2020) — licence Apache 2.0.
Reconstruites dans `data/externe/` par `scripts/build_emowoz.py` et `scripts/build_goemotions.py`.

## Intégrité
Outils d'IA générative utilisés (Claude) déclarés en annexe du rapport ; chaque membre doit pouvoir expliquer le code.
