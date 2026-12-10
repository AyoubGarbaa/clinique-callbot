# Couche 3 — L'appel audio (son → texte → son)

← [Vue d'ensemble](00_vue_ensemble.md) · Au-dessus : [4 — Démonstrateur](couche_4_demonstrateur.md) ·
En dessous : [2 — Cerveau](couche_2_cerveau.md)

**Rôle** : tout ce qui touche au **son**. Elle reçoit la voix du patient, la transforme en texte
fiable (ou fait répéter), donne le texte au cerveau, puis transforme la réponse en voix.
**Le cerveau (couche 2) ne voit jamais d'audio** : seulement du texte.

## Les fichiers

| Fichier | Rôle en une ligne | Fonctions / classes clés | Bibliothèques |
|---|---|---|---|
| `appel.py` | le **standard** : enchaîne toutes les étapes d'un tour | `Appel.tour_audio()`, `Appel.tour_texte()`, `TourAudio` | NumPy |
| `audio_quality.py` | l'audio est-il exploitable ? | `load_audio()`, `preprocess()`, `estimate_snr()`, `assess()` → `QualityReport` | soundfile, SciPy, librosa, NumPy |
| `stt.py` | voix → texte (Whisper) + confiance | `WhisperSTT.transcribe()` → `Transcription`, `build_domain_prompt()` | faster-whisper |
| `speech_gate.py` | la **porte** : continuer, confirmer, redemander ou transférer | `SpeechGate.before_stt()`, `after_stt()`, `Action` | — |
| `tts.py` | texte → voix (avec cache) | `synthesize()` → `TTSResult` | gTTS, pyttsx3 |
| `speech.py` | version simplifiée d'un tour audio (démo WP2) | `process_turn()` | — |
| `wer.py` | taux d'erreur de mots, pour évaluer Whisper | `wer()`, `corpus_wer()` | (jiwer dans les tests) |

## Le chemin d'un tour audio : `Appel.tour_audio(audio)`

```
audio
 │
 ├─① audio_quality.assess(audio)          durée, niveau, SNR → « ok » / « dégradé » / « inexploitable »
 │    └─ speech_gate.before_stt()         inexploitable → « Pouvez-vous répéter ? » (Whisper pas appelé)
 │
 ├─② stt.transcribe(audio)                texte + confiance (0 à 1)
 │
 ├─③ urgence.detecter_urgence(texte)      SÉCURITÉ : une urgence passe TOUT DE SUITE,
 │                                        même si la transcription est douteuse
 │
 ├─④ une confirmation était attendue ?    → _reponse_confirmation() (« oui » / « non, c'est … »)
 │
 ├─⑤ réponse au nom ? (_nom_acceptable)   les noms propres ont toujours une confiance basse :
 │                                        acceptés sans confirmation (relus au récapitulatif)
 │
 ├─⑥ numéro attendu sans aucun chiffre ?  (_numero_sans_chiffre) pas de confirmation inutile :
 │                                        l'agent redemande directement
 │
 ├─⑦ speech_gate.after_stt()              confiance ≥ 0,75 → CONTINUER
 │                                        1er doute → CONFIRMER « J'ai compris : … Est-ce bien cela ? »
 │                                        2e → REDEMANDER · 3e → TRANSFÉRER
 │
 ├─⑧ Conversation.tour(texte)             → COUCHE 2 (le cerveau)
 │
 └─⑨ tts.synthesize(réponse)              → audio de la réponse
```

`tour_texte(texte)` fait la même chose **sans** ①②⑦ (pas d'audio), mais gère aussi une confirmation
en attente : si l'on tape « oui » après « J'ai compris : … ? », c'est la phrase audio qui part à l'agent.

## Pourquoi chaque étape existe

| Étape | Problème qu'elle évite |
|---|---|
| Qualité avant Whisper | sur du silence ou du bruit, Whisper **invente** des phrases |
| Prompt de domaine (`build_domain_prompt`) | Whisper écrit « échographie », « ORL » au lieu d'homophones (WER 6,9 → 4,1 %) |
| Langue forcée « fr » | pas de détection de langue (plus rapide, moins d'erreurs) |
| Porte à 3 essais | jamais plus de 3 tours perdus : au 3e échec, un humain |
| Urgence avant la porte | on ne fait pas confirmer « il ne respire plus » |
| Cache TTS (empreinte SHA-1) | les phrases fixes ne sont synthétisées qu'une fois |
| Repli gTTS → pyttsx3 | sans Internet, la voix système prend le relais |

## Ce qu'elle appelle, ce qui l'appelle

```
appelée par :  scripts/demo_appel.py (couche 4), tests/test_wp7.py
appelle    :  agent.Conversation.tour()      (couche 2)
              urgence.detecter_urgence()     (couche 1, sécurité)
              llm.LLMRegles                  (couche 2, pour lire « oui » / « non » d'une confirmation)
              texte.chiffres_dictes()        (couche 1, outil)
```

## Chiffres à connaître

- Whisper *small* int8 : WER **4,1 %** sur audio propre, **3,2 s** par tour sur CPU.
- Tour complet sans LLM : **3,14 s** en moyenne, 100 % sous 5 s.
- Confiance ↔ WER : corrélation de −0,79 à −0,86 → la confiance est un bon signal pour faire confirmer.
