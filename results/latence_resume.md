# Banc de latence STT et tour complet audio → audio

Machine : AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD, 12 cœurs logiques, Windows, CPU uniquement, aucun autre calcul en cours ; 6 fils d'exécution pour chaque moteur.
24 audios de test (durée moyenne 4.0 s), prompt du domaine, français forcé, beam_size = 5, 1 transcription d'échauffement exclue.

## 1. WER et latence du STT

Latences en secondes : moyenne / 90e centile / max. RTF = latence ÷ durée de l'audio.

| Moteur | WER propre | WER SNR 10 dB | Latence STT (propre) | RTF moyen | Chargement (1 fois) |
|---|---|---|---|---|---|
| openai-whisper base (float32) | 7.7 % | 42.7 % | 4.43 / 4.94 / 6.85 | 1.12 | 1.7 s |
| openai-whisper small (float32) | 3.7 % | 13.8 % | 12.50 / 14.52 / 15.00 | 3.17 | 4.8 s |
| faster-whisper base (int8) | 11.4 % | 38.6 % | 6.41 / 9.41 / 15.68 | 1.62 | 2.3 s |
| faster-whisper small (int8) | 4.1 % | 19.5 % | 2.87 / 3.09 / 3.61 | 0.73 | 1.7 s |
| faster-whisper small (float32) | 3.7 % | 13.8 % | 3.99 / 4.41 / 6.02 | 1.02 | 1.7 s |

## 2. TTS (même réponses que les tours ci-dessous)

| TTS | Latence (moyenne / 90e centile / max) |
|---|---|
| gTTS sans cache (réseau) | 1.18 / 1.80 / 3.11 |
| pyttsx3 sans cache (hors ligne) | 0.22 / 0.24 / 0.73 |
| cache (phrase déjà synthétisée) | 0.00 / 0.00 / 0.00 |

Qualité audio + filtrage : 10 ms ; routage + Bot (avec détecteur de frustration) : 37.7 ms par tour ; chargement du routeur, une fois au démarrage et exclu des tours : 18.2 s.

## 3. Tour complet audio → audio (audio propre), objectif < 5 s

Tour = qualité + STT + routage/Bot + TTS. Moyenne / 90e centile / max, et % de tours < 5 s.

| Moteur STT | avec gTTS (sans cache) | avec pyttsx3 (sans cache) | % < 5 s (gTTS) | % < 5 s (pyttsx3) |
|---|---|---|---|---|
| openai-whisper base (float32) | 5.66 / 6.87 / 7.55 | 4.70 / 5.17 / 7.09 | 21 % | 75 % |
| openai-whisper small (float32) | 13.73 / 15.75 / 16.63 | 12.77 / 14.76 / 15.23 | 0 % | 0 % |
| faster-whisper base (int8) | 7.64 / 10.56 / 18.12 | 6.68 / 10.04 / 15.94 | 17 % | 25 % |
| faster-whisper small (int8) | 4.10 / 5.03 / 6.03 | 3.14 / 3.47 / 3.85 | 88 % | 100 % |
| faster-whisper small (float32) | 5.21 / 6.42 / 7.86 | 4.25 / 4.66 / 6.29 | 54 % | 96 % |
