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

### Latence : banc sur machine libre (`scripts/bench_latence.py` → `results/latence_resume.md`)

Conditions : PC AMD, 12 cœurs logiques, CPU seulement, **aucun autre calcul en cours**, 6 fils
d'exécution pour chaque moteur. Mêmes 24 audios (≈ 4 s chacun), même prompt, `beam_size = 5`.
Une transcription d'échauffement n'est pas comptée.

**Comparer deux implémentations du même modèle :**
- **openai-whisper** : le code d'origine d'OpenAI (PyTorch, nombres en float32).
- **faster-whisper** : les **mêmes poids**, exécutés par CTranslate2, un moteur optimisé pour
  l'inférence, et ici **quantifiés en int8**. La quantification range chaque poids sur 8 bits au
  lieu de 32 : 4× moins de mémoire, calculs plus rapides, et une légère perte de précision.

| Moteur | WER propre | WER SNR 10 dB | Latence STT : moy. / 90ᵉ c. / max (s) | RTF |
|---|---|---|---|---|
| openai-whisper base (float32) | 7,7 % | 43,5 % | 4,17 / 5,10 / 5,63 | 1,06 |
| openai-whisper small (float32) | **3,7 %** | **13,8 %** | 12,18 / 13,56 / 15,34 | 3,09 |
| faster-whisper base (int8) | 9,3 % | 38,6 % | 6,23 / 10,45 / 13,13 | 1,58 |
| **faster-whisper small (int8)** | 4,1 % | 19,5 % | **3,16 / 3,45 / 3,81** | **0,80** |
| faster-whisper small (float32) | **3,7 %** | **13,8 %** | 4,17 / 4,68 / 5,13 | 1,06 |

*RTF (real-time factor)* = temps de calcul ÷ durée de l'audio. En dessous de 1, on transcrit plus
vite que le patient ne parle.

**Ce qu'on apprend :**
- **faster-whisper ne change pas le modèle** : en float32, il donne **exactement les mêmes 24
  transcriptions** que l'original, mais **3 fois plus vite** (4,2 s au lieu de 12,2 s).
- **La quantification int8** fait gagner encore 25 % de temps (4,2 → 3,2 s), pour une petite perte :
  WER 3,7 → 4,1 % sur audio propre, mais 13,8 → 19,5 % dans le bruit. C'est le prix à payer.
- **« base » n'est pas plus rapide en pratique.** Sur certaines phrases, faster-whisper base met
  jusqu'à 13 s, et ses transcriptions finissent par un « … » parasite. Hypothèse (non vérifiée) :
  Whisper juge ce segment de mauvaise qualité et le **redécode** à une « température » plus haute
  (mécanisme de repli). Le petit modèle, moins sûr de lui, déclenche ce repli plus souvent.
  En plus, il fait 2 à 3 fois plus d'erreurs.
- **Temps de chargement** : faster-whisper charge en 2 à 3 s. Les chiffres d'openai-whisper
  (139 s et 452 s dans le tableau brut) **incluent le premier téléchargement** du modèle et ne
  mesurent donc pas le chargement. Dans tous les cas, ce temps n'est payé qu'une fois, au démarrage.

**Le tour complet audio → audio** = qualité (5 ms) + STT + routage et Bot (2 ms) + TTS.
TTS mesuré : gTTS 1,07 s en moyenne (réseau, jusqu'à 2,6 s) ; pyttsx3 0,14 s (hors ligne) ;
phrase en cache ≈ 0 s.

| Moteur STT | Tour avec gTTS : moy. / 90ᵉ c. / max | Tour avec pyttsx3 | Tours < 5 s (gTTS / pyttsx3) |
|---|---|---|---|
| openai-whisper base | 5,25 / 6,63 / 7,22 s | 4,32 / 5,43 / 5,77 s | 42 % / 75 % |
| openai-whisper small | 13,26 / 15,48 / 16,47 s | 12,33 / 13,73 / 15,47 s | 0 % / 0 % |
| faster-whisper base (int8) | 7,31 / 11,98 / 13,70 s | 6,37 / 10,58 / 13,25 s | 17 % / 29 % |
| **faster-whisper small (int8)** | **4,24 / 4,98 / 5,56 s** | **3,30 / 3,69 / 3,94 s** | **92 % / 100 %** |
| faster-whisper small (float32) | 5,25 / 6,20 / 6,87 s | 4,32 / 4,83 / 5,28 s | 38 % / 92 % |

### Recommandation pour rester sous 5 s par tour

**faster-whisper small en int8** (c'est le réglage par défaut de `stt.py`) :
- c'est le **seul** moteur qui tient l'objectif, et c'est aussi le plus rapide des cinq ;
- sa précision reste proche du meilleur sur audio propre (4,1 % contre 3,7 %).

**Côté TTS**, trois réglages possibles :
- **Phrases fixes** (« pouvez-vous répéter ? », transfert, script d'urgence) : toujours en
  **cache**, donc 0 s.
- **pyttsx3** pour les réponses nouvelles : **100 %** des tours sous 5 s (max 3,9 s), mais une voix
  plus robotique.
- **gTTS** : voix plus naturelle, **92 %** des tours sous 5 s, mais quelques tours dépassent (max
  5,6 s) quand le réseau est lent.

**Limites de cette mesure :**
- Les phrases de test durent ≈ 4 s. Le temps de calcul suit la durée de l'audio (RTF 0,8) : une
  phrase de 8 s demanderait ≈ 6,4 s de STT, et dépasserait l'objectif quel que soit le TTS. Pour les
  longues phrases, pistes **non mesurées** ici : `beam_size` plus petit (1 au lieu de 5), découpage
  en morceaux, ou GPU.
- Dans le bruit, l'int8 perd en précision (19,5 % contre 13,8 % à 10 dB). Ces tours sont alors
  souvent jugés « dégradés » et le patient est invité à **confirmer**, ce qui limite le risque.

### Autres limites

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

### Nouvelle mesure du 26/11 : avec le détecteur de frustration dans le routeur

Les tableaux ci-dessus viennent de la mesure du 24/11. Depuis, le routeur appelle le détecteur de
frustration à chaque tour (étape 6). Le banc a été relancé sur une machine libre
(`results/latence_resume.md`) :

| | 24/11 | 26/11 |
|---|---|---|
| Routage + Bot, par tour | 2 ms | **38 ms** (embeddings + MLP) |
| Chargement du routeur, une fois au démarrage | — | 18 s (exclu des tours) |
| STT faster-whisper small int8 (moyenne / 90e centile / max) | 3,16 / 3,45 / 3,81 s | 2,87 / 3,09 / 3,61 s |
| Tour complet avec gTTS : moyenne, % < 5 s | 4,24 s · 92 % | 4,10 s · 88 % |
| Tour complet avec pyttsx3 : moyenne, % < 5 s | 3,30 s · 100 % | 3,14 s · 100 % |

Le détecteur ajoute environ 36 ms par tour, ce qui est négligeable devant le STT (environ 3 s).
La recommandation ne change pas : faster-whisper small int8 avec pyttsx3 (100 % des tours sous
5 s), ou avec gTTS pour une voix plus naturelle (88 % des tours sous 5 s, selon le réseau).

Deux remarques sur la mesure :
- Une première relance le même jour avait donné des temps 20 à 40 % plus longs, sur tous les
  moteurs, y compris le TTS. Elle comptait aussi le chargement du modèle d'embeddings (environ
  42 s) dans le premier tour. Le banc fait maintenant un appel d'échauffement avant de
  chronométrer, comme pour le STT. Les résultats de cette relance n'ont pas été gardés. Le
  ralentissement général venait probablement de l'état de la machine (chaleur ou mode
  d'alimentation), mais ce n'a pas été vérifié.
- Le WER de faster-whisper base int8 sur audio propre varie d'une mesure à l'autre
  (9,3 % puis 11,4 %), pour les mêmes audios. Avec int8 et plusieurs fils d'exécution, les
  résultats ne sont pas exactement reproductibles. Le modèle small, celui qu'on recommande,
  donne les mêmes WER aux deux mesures.
