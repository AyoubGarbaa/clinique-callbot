# Architecture de CliniBot — vue d'ensemble

Ce dossier explique **comment les fichiers du projet travaillent ensemble**. Une couche par fichier :

| Fichier | Couche | Question à laquelle il répond |
|---|---|---|
| [couche_4_demonstrateur.md](couche_4_demonstrateur.md) | 4 — Démonstrateur | Comment le patient parle au bot (page web) ? |
| [couche_3_appel_audio.md](couche_3_appel_audio.md) | 3 — Appel audio | Comment la voix devient du texte, et le texte une voix ? |
| [couche_2_cerveau.md](couche_2_cerveau.md) | 2 — Cerveau (dialogue) | Qui mène la conversation, et dans quel ordre ? |
| [couche_1_specialistes.md](couche_1_specialistes.md) | 1 — Spécialistes et outils | Qui fait chaque petit travail (urgence, modèles, FAQ…) ? |

---

## L'image à retenir : une entreprise avec des services

Chaque fichier est un employé avec **un seul travail**. Il passe le travail au suivant.

```
┌───────────────────────────────────────────────────────────────┐
│  COUCHE 4 — DÉMONSTRATEUR (ce que l'on voit)                  │
│  scripts/demo_appel.py   page web Gradio                      │
└──────────────────────────────┬────────────────────────────────┘
                               ▼  audio ou texte tapé
┌───────────────────────────────────────────────────────────────┐
│  COUCHE 3 — APPEL AUDIO (son → texte → son)                   │
│  appel.py · audio_quality.py · stt.py · speech_gate.py · tts.py│
└──────────────────────────────┬────────────────────────────────┘
                               ▼  texte seulement à partir d'ici
┌───────────────────────────────────────────────────────────────┐
│  COUCHE 2 — CERVEAU (mène le dialogue)                        │
│  agent.py · routage.py · llm.py · agenda.py · escalade.py ·   │
│  journal.py                                                   │
└──────────────────────────────┬────────────────────────────────┘
                               ▼
┌───────────────────────────────────────────────────────────────┐
│  COUCHE 1 — SPÉCIALISTES ET OUTILS (un petit travail chacun)  │
│  urgence · langue · garde · qualification · faq · bot ·       │
│  medecins · frustration (M1) · intention (M2) ·               │
│  reponses (M3) · prestation (M4)                              │
│  outils communs : texte · training · config                   │
└───────────────────────────────────────────────────────────────┘
```

**Règle d'or : une couche n'appelle que les couches EN DESSOUS d'elle.** `agent.py` demande de l'aide
à `bot.py` ; `bot.py` ne demande jamais rien à l'agent. Conséquence : on peut tester chaque couche
seule (les tests de `bot.py` n'ont besoin ni de micro, ni d'agenda).

---

## Une phrase, du micro au haut-parleur

Le patient dit « Je voudrais voir le cardiologue » :

```
demo_appel.py        reçoit l'audio du navigateur
  ↓ Appel.tour_audio(audio)
appel.py             qualité (audio_quality) → Whisper (stt) → porte (speech_gate) → urgence ?
  ↓ Conversation.tour(texte)
agent.py             phase « accueil » (1re phrase)
  ↓ Routeur.router(texte)
routage.py           ① urgence  ② frustration (M1)  ③ intention (M2)  ④ Bot (+ M4)
  ↓ décision : « identifier CAR-01 »
agent.py             phase → « infos » ; question : « Quel est le nom et le prénom du patient ? »
  ↓ texte de la réponse
appel.py             tts.synthesize() → audio
demo_appel.py        joue la voix et affiche le texte
```

Les tours suivants sont plus courts : le routeur ne sert qu'à la **première** phrase ; ensuite
`agent.py` gère la phase en cours (nom → téléphone → âge… → créneau → confirmation).
**L'urgence, elle, est vérifiée à chaque tour.**

---

## Données et modèles : qui crée, qui lit

| Fichier de données | Créé par | Lu par |
|---|---|---|
| `data/catalogue/*.csv` (181 prestations, 20 spécialités, médecins) | `scripts/build_catalogue.py` | `bot.py`, `agent.py`, `medecins.py`, `stt.py` |
| `data/faq/faq.csv` (33 fiches) | écrit à la main | `faq.py` |
| `data/agenda/agenda.sqlite` (créneaux + patients) | `scripts/build_agenda.py` | `agenda.py` |
| `data/phrases/<modèle>.csv` | `scripts/build_<modèle>.py` | `scripts/train_<modèle>.py` |
| `models/<modèle>_mlp.pt` (poids entraînés) | `scripts/train_<modèle>.py` | `frustration.py`, `intention.py`, `reponses.py`, `prestation.py` |
| `data/phrases/phrases_patient.csv` (les 416) | `scripts/build_phrases.py` | tous les `scripts/eval_*.py` (test externe) |
| `.env` (numéros, clé d'API, interrupteurs) | vous | `config.py` |

**La vie d'un modèle, en 3 étapes :**

```
scripts/build_X.py   → data/phrases/X.csv     (fabriquer les exemples)
scripts/train_X.py   → models/X_mlp.pt        (entraîner, choisir les réglages, sauvegarder les poids)
                     → results/X_resume.md    (scores)
src/clinibot/X.py    charge models/X_mlp.pt quand le bot tourne
```

Le fichier `.pt` est **le pont** entre l'entraînement (fait une fois) et le bot en marche (qui ne fait
que charger les poids).

---

## Les autres dossiers

| Dossier | Rôle | Le bot l'importe-t-il ? |
|---|---|---|
| `scripts/` | outils lancés à la main : `build_*` (données), `train_*` (modèles), `eval_*` (mesures), `demo_*` | non (sauf la démo, qui importe le bot) |
| `tests/` | 422 tests automatiques : `python -m pytest tests -q` | non |
| `results/` | tous les scores repris dans le rapport | non |
| `docs/` | rapport, résumé détaillé, présentation, ce dossier | non |

---

## Interrupteurs du `.env` : chaque morceau d'IA est facultatif

| Réglage | Effet |
|---|---|
| `QUALIFICATION=regles` | modèle 2 désactivé → règles seules |
| `REPONSES=regles` | modèle 3 désactivé → règles seules |
| `PRESTATION=modele` (défaut) | hybride : règles (mots-clés) + recherche floue + modèle 4 |
| `PRESTATION=seul` | modèle 4 seul, ni mots-clés ni recherche floue |
| `PRESTATION=flou` | modèle 4 désactivé → recherche floue seule |
| `ORIENTATION=mg` | symptômes seuls → toujours médecine générale (sinon : organe précis → spécialiste, à confirmer) |
| `LLM_API_KEY` vide | pas de Claude → moteur par règles (`LLMRegles`) |

Le bot fonctionne **entièrement sur des règles** si on coupe tout. C'est ainsi qu'on a mesuré ce que
chaque modèle apporte (« avec » contre « sans »).
