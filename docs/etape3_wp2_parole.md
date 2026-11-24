# Étape 3 — WP2 : la parole (STT + qualité audio + TTS)

> Objectif du cahier des charges : *« STT avec score de confiance et WER ; qualité audio mesurée
> avant transcription (dégradé → confirmer, redemander, puis transférer). TTS : réponse de l'agent
> en fichier audio, en français (arabe en option). »*

## Vue d'ensemble d'un tour

```
 audio patient
     │
     ▼
 ① Filtrage            passe-haut 80 Hz, retrait DC, normalisation −1 dBFS      audio_quality.preprocess
     │
     ▼
 ② Qualité audio       durée, niveau, saturation, part de parole, SNR          audio_quality.assess
     │  verdict : ok / dégradé / inexploitable
     ├── inexploitable ─────────────────────────────► REDEMANDER (Whisper n'est même pas appelé)
     ▼
 ③ Whisper (STT)       texte + confiance + mots incertains                    stt.WhisperSTT
     │
     ▼
 ④ Décision            continuer / confirmer / redemander / transférer        speech_gate.SpeechGate
     │
     ▼
 (étapes 4 à 7 : qualification, Bot, agent)  ──► texte de réponse
     │
     ▼
 ⑤ TTS                 gTTS (en ligne) ou voix système (hors ligne), cache     tts.synthesize
     ▼
 audio de réponse
```

Point d'entrée unique pour la suite du projet : `clinibot.speech.process_turn(audio, stt, gate)`.

---

## ① Filtrage (`src/clinibot/audio_quality.py`)

| Opération | Pourquoi |
|---|---|
| Conversion mono 16 kHz | format attendu par Whisper |
| Retrait de la composante continue | certains micros ajoutent un décalage qui fausse les mesures d'énergie |
| Passe-haut Butterworth ordre 4 à 80 Hz | supprime ronflement secteur (50 Hz), chocs sur le micro ; la voix utile commence vers 100 Hz |
| Normalisation du pic à −1 dBFS | un patient qui parle bas et un qui parle fort arrivent au même niveau |

`sosfiltfilt` filtre dans les deux sens : aucun déphasage.

## ② Mesure de la qualité AVANT transcription

Pourquoi avant ? Whisper sur un audio vide ou très bruité **hallucine** (il invente des phrases).
Il vaut mieux détecter le problème en quelques millisecondes et redemander.

**Estimation du SNR sans signal de référence.** On n'a que l'enregistrement, pas le « bruit seul ».
On découpe en trames de 25 ms (pas de 10 ms) et on calcule l'énergie de chaque trame avec
`librosa.feature.rms`. Dans une phrase il y a toujours des micro-pauses :

* 10ᵉ centile des énergies ≈ bruit de fond seul (P_bruit) ;
* 90ᵉ centile ≈ parole + bruit (P_parole+bruit) ;
* **SNR = 10 · log₁₀((P_parole+bruit − P_bruit) / P_bruit)**.

Validation : sur un audio de test auquel on ajoute un bruit blanc de SNR connu, l'estimateur donne
en moyenne 21,5 / 11,6 / 6,6 / 1,7 dB sur les 24 audios pour des SNR réels de 20 / 10 / 5 / 0 dB.

**Règles de décision** (constantes en tête du module, faciles à régler) :

| Indicateur | Inexploitable si | Dégradé si |
|---|---|---|
| Durée | < 0,4 s | |
| Niveau RMS | < −50 dBFS | |
| Part de trames avec parole | < 5 % | |
| SNR estimé | < 8 dB | < 15 dB |

Le seuil de 8 dB a été choisi **à partir des mesures** (section Évaluation) : vers 6,6 dB estimés,
le WER dépasse 45 % pour tous les modèles (inutile de transcrire, on fait répéter) ; vers 11,6 dB,
le meilleur modèle reste à 19,5 % (on transcrit, puis on fait confirmer).
| Échantillons écrêtés (saturation) | | > 1 % |

## ③ Transcription Whisper + score de confiance (`src/clinibot/stt.py`)

* **Moteur** : `faster-whisper` = mêmes poids que Whisper d'OpenAI, exécutés par CTranslate2
  en int8 sur CPU (≈ 4× plus rapide, sans GPU ni PyTorch).
* **Langue forcée** en français, **filtre VAD** (supprime les silences → moins d'hallucinations).
* **Biais de domaine** : `initial_prompt` = court texte avec les 20 spécialités du catalogue et
  les actes difficiles (électrocardiogramme, échographie, IRM, CNAM…). Whisper le traite comme
  le texte « précédent », ce qui l'oriente vers la bonne orthographe.
* **Score de confiance** ∈ [0, 1] :

  `confiance = moyenne des p(mot) × (1 − no_speech_prob)`

  - `p(mot)` : probabilité que Whisper attribue à chaque mot qu'il a écrit ;
  - `no_speech_prob` : probabilité, estimée par Whisper, qu'il n'y ait *pas* de parole.

  Les mots avec p < 0,5 sont listés à part (`low_conf_words`) : utile pour faire confirmer
  précisément un nom d'acte.

## ④ Politique « confirmer → redemander → transférer » (`src/clinibot/speech_gate.py`)

Un compteur d'**échecs consécutifs** par appel :

| Situation | Action | Message (synthétisé) |
|---|---|---|
| audio ok et confiance ≥ 0,75 | **continuer** (compteur → 0) | — |
| 1er échec, on a un texte | **confirmer** | « J'ai compris : « … ». Est-ce bien cela ? » |
| 1er échec sans texte (inexploitable, confiance < 0,4) | **redemander** | « Je n'ai pas bien entendu, pouvez-vous répéter… » |
| 2e échec consécutif (ou « non » à la confirmation) | **redemander** | idem |
| 3e échec consécutif | **transférer** à l'accueil | « Je vous mets en relation… » |

Garantie : jamais plus de 3 tours perdus ; le motif « audio inexploitable » du WP7 est couvert.

## ⑤ Synthèse vocale (`src/clinibot/tts.py`)

| | gTTS | pyttsx3 (SAPI5, voix « Hortense ») |
|---|---|---|
| Qualité | voix neuronale Google, naturelle | voix système, plus robotique |
| Langues | français, **arabe** | français (pas de voix arabe installée) |
| Réseau | nécessaire | hors ligne |
| Latence mesurée | ≈ 0,5–2 s par phrase (1er appel plus long) | ≈ 0,2 s |

* **Repli automatique** : si gTTS échoue (pas de réseau), on bascule sur la voix système :
  le patient n'est jamais laissé sans réponse.
* **Cache** : fichier nommé par hachage (moteur + langue + texte). Les phrases fixes
  (redemander, transfert, script d'urgence) ne sont synthétisées qu'une fois → latence ≈ 0.
* **Évaluation** : `scripts/demo_tts.py` produit 15 réponses types et la grille d'écoute
  `docs/grille_ecoute_tts.csv` (intelligibilité et naturel de 1 à 5, ≥ 5 auditeurs, cible ≥ 3,5).

---

## Données de test (`data/audio/`)

* `test_set.csv` : **24 phrases de référence** (14 nouveau RDV, 2 RDV existant, 4 information,
  2 « autre → humain », 2 urgences), chacune avec ses **mots difficiles** (noms d'actes/spécialités).
* `input/tts/A01…A24.wav` : versions synthétiques (gTTS, accents fr-FR et fr-CA alternés).
* `input/pieges/` : `silence.wav` et `trop_court.wav` pour tester le contrôle qualité.
* `input/voix/` : y déposer **vos propres enregistrements** (`A01.wav`…) ; ils sont évalués
  automatiquement. *Recommandé : les voix de synthèse sont plus faciles que de vraies voix.*
* Versions bruitées (SNR 20 / 10 / 5 / 0 dB) recréées à la volée, graine fixe → reproductible.

## Évaluation (`scripts/eval_stt.py` → `results/`)

3 variantes × 24 audios × 5 conditions (propre, puis bruit à SNR 20 / 10 / 5 / 0 dB) = 360 transcriptions.
Détail complet : `results/stt_resume.md` et `results/stt_details.csv`.

### WER global (%) — plus c'est bas, mieux c'est

| Variante | propre | SNR 20 | SNR 10 | SNR 5 | SNR 0 |
|---|---|---|---|---|---|
| Whisper base + prompt du domaine | 9,8 | 16,7 | 41,9 | 87,4 | 133,3 |
| Whisper small (sans prompt) | 6,9 | 8,5 | 31,7 | 67,5 | 96,3 |
| **Whisper small + prompt du domaine** (retenu) | **4,1** | **6,5** | **19,5** | **44,7** | 82,5 |

*Un WER peut dépasser 100 % : sur un audio très bruité, Whisper ajoute des mots inventés (insertions).*

**Ce qu'on en conclut :**
- **Le modèle small est meilleur que base** à tous les niveaux de bruit (plus de paramètres).
- **Le prompt de vocabulaire aide beaucoup** : 6,9 → 4,1 % sur audio propre et 31,7 → 19,5 % à
  SNR 10 dB. Les noms d'actes sont mieux écrits : 72 % des « mots difficiles » sont corrects avec
  le prompt, contre 62 % sans.
- **Le bruit est l'ennemi principal** : en dessous de ~10 dB, aucun modèle n'est fiable. D'où le
  contrôle qualité avant transcription.

### Le score de confiance est-il utile ?

Corrélation de Spearman entre la confiance et le WER : **−0,79 à −0,86** selon la variante.
C'est une corrélation négative forte : quand la confiance baisse, les erreurs augmentent bien.
Le score peut donc servir à décider quand faire confirmer le patient.

### Le contrôle qualité classe-t-il bien les audios ?

| Bruit ajouté | SNR estimé moyen | Verdict (24 audios) | WER moyen tous modèles |
|---|---|---|---|
| aucun | 60 dB (plafond) | 24 ok | 10,3 % |
| SNR 20 dB | 21,5 dB | 24 ok | 18,7 % |
| SNR 10 dB | 11,6 dB | 24 dégradés → confirmer | 45,9 % |
| SNR 5 dB | 6,6 dB | 24 inexploitables → redemander (avec le seuil de 8 dB) | 94,9 % |
| SNR 0 dB | 1,7 dB | 24 inexploitables → redemander | 141,1 % |

Les verdicts suivent bien la dégradation réelle du WER.

### Erreurs typiques (audio propre)

- « hémoglobine glyquée … glycémie **à jeun** » → « … glycémie **à gens** » : « à jeun » est court
  et rare, Whisper l'entend comme des mots plus fréquents.
- « fibroscopie **œso-gastro-duodénale** » → « isogastrodiodénale » : mot très technique.
- Whisper base ajoute parfois « C'est ça ? » en fin de phrase (hallucination).

Ces erreurs portent sur des mots du domaine. La recherche floue du Bot (étape 5) devra tolérer des
écritures approchées.

### Latence et limites

- Latence moyenne de whisper-small + prompt : **≈ 4,5 s** pour une phrase de ≈ 4 s sur ce PC.
  Elle a été mesurée pendant que d'autres calculs tournaient : **à remesurer** sur machine libre.
  Avec le TTS, l'objectif < 5 s par tour est donc serré. Pistes : whisper-base sur audio propre,
  `beam_size` plus petit, GPU.
- Les audios de test sont des **voix de synthèse** : le WER réel avec de vraies voix (accent
  tunisien, hésitations, téléphone) sera plus élevé. À compléter avec des enregistrements dans
  `data/audio/input/voix/`.
- Le cahier des charges demande « 2 moteurs comparés » : ici, deux tailles de Whisper et l'effet
  du prompt. On pourra ajouter un moteur différent (Vosk ou une API) si l'enseignant l'exige.

---

## Reproduire

```bash
pip install -r requirements.txt
python scripts/make_test_audios.py        # 24 audios + 2 pièges
python scripts/eval_stt.py                # WER / confiance / latence → results/
python scripts/demo_tts.py                # réponses types + grille d'écoute
python scripts/demo_wp2.py data/audio/input/tts/A02.wav             # un tour
python scripts/demo_wp2.py data/audio/input/tts/A02.wav --bruit 8   # même tour, bruité
python -m pytest tests -q                 # tests (sans réseau ni Whisper)
```
