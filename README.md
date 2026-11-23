# CliniBot — agent vocal de prise de rendez-vous pour une clinique

Mini projet Data Science · GLSI3 · ISTIC Borj Cédria · 2026-2027
Projet 3 (variante clinique pluridisciplinaire) — cahier des charges : `docs/cahier_des_charges_projet3_clinique.pdf`

> Principe directeur : le système n'évalue **jamais** un contenu médical. Toutes les données sont **fictives**.

## Pipeline visé
Audio patient → filtrage + qualité → STT → script d'urgence → qualification (4 branches)
→ Bot (gazetteer + recherche floue + LLM en secours) → agent virtuel (1 appel LLM / tour, JSON)
→ agenda + confirmation → TTS → audio de réponse. Détecteur de frustration en parallèle ; escalade humaine à tout moment.

## Arborescence
```
data/catalogue/   catalogue.csv, specialites.csv, medecins.csv, confusions.csv (générés)
data/phrases/     phrases patient annotées (WP1)
data/audio/       audios d'entrée (input/) et réponses générées (output/, non versionné)
src/clinibot/     code du pipeline
scripts/          scripts de génération de données
notebooks/        entraînement et évaluation
tests/            tests
docs/             cahier des charges, rapport
```

## Reproduire
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_catalogue.py
```

## Avancement
- [x] Étape 1 — squelette du projet + catalogue fictif (182 prestations, 20 spécialités, 25 médecins, 30 paires confondables)
- [ ] Étape 2 — phrases patient annotées (≥ 200) + questions pièges + phrases d'urgence
- [ ] Étape 3 — audios de test (≥ 20) + STT / TTS (WP2)
- [ ] Étape 4 — qualification 4 branches + FAQ (WP3)
- [ ] Étape 5 — Bot niveau 1 : gazetteer + RapidFuzz (WP4)
- [ ] Étape 6 — détecteur de frustration (WP5)
- [ ] Étape 7 — agent virtuel + agenda SQLite (WP6)
- [ ] Étape 8 — escalade, journaux anonymisés, démo Gradio (WP7)
- [ ] Étape 9 — évaluation et rapport
