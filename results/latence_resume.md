# Banc de latence STT et tour complet audio → audio

Machine : AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD, 12 cœurs logiques, Windows, CPU uniquement, aucun autre calcul en cours ; 6 fils d'exécution pour chaque moteur.
24 audios de test (durée moyenne 4.0 s), prompt du domaine, français forcé, beam_size = 5, 1 transcription d'échauffement exclue.

## 1. WER et latence du STT

Latences en secondes : moyenne / 90e centile / max. RTF = latence ÷ durée de l'audio.

| Moteur | WER propre | WER SNR 10 dB | Latence STT (propre) | RTF moyen | Chargement (1 fois) |
|---|---|---|---|---|---|
| openai-whisper base (float32) | 7.7 % | 43.5 % | 4.17 / 5.10 / 5.63 | 1.06 | 139.4 s |
| openai-whisper small (float32) | 3.7 % | 13.8 % | 12.18 / 13.56 / 15.34 | 3.09 | 452.2 s |
| faster-whisper base (int8) | 9.3 % | 38.6 % | 6.23 / 10.45 / 13.13 | 1.58 | 2.7 s |
| faster-whisper small (int8) | 4.1 % | 19.5 % | 3.16 / 3.45 / 3.81 | 0.80 | 2.1 s |
| faster-whisper small (float32) | 3.7 % | 13.8 % | 4.17 / 4.68 / 5.13 | 1.06 | 1.5 s |

## 2. TTS (même réponses que les tours ci-dessous)

| TTS | Latence (moyenne / 90e centile / max) |
|---|---|
| gTTS sans cache (réseau) | 1.07 / 1.81 / 2.59 |
| pyttsx3 sans cache (hors ligne) | 0.14 / 0.13 / 0.58 |
| cache (phrase déjà synthétisée) | 0.00 / 0.00 / 0.00 |

Qualité audio + filtrage : 5 ms ; routage + Bot : 1.7 ms par tour.

## 3. Tour complet audio → audio (audio propre), objectif < 5 s

Tour = qualité + STT + routage/Bot + TTS. Moyenne / 90e centile / max, et % de tours < 5 s.

| Moteur STT | avec gTTS (sans cache) | avec pyttsx3 (sans cache) | % < 5 s (gTTS) | % < 5 s (pyttsx3) |
|---|---|---|---|---|
| openai-whisper base (float32) | 5.25 / 6.63 / 7.22 | 4.32 / 5.43 / 5.77 | 42 % | 75 % |
| openai-whisper small (float32) | 13.26 / 15.48 / 16.47 | 12.33 / 13.73 / 15.47 | 0 % | 0 % |
| faster-whisper base (int8) | 7.31 / 11.98 / 13.70 | 6.37 / 10.58 / 13.25 | 17 % | 29 % |
| faster-whisper small (int8) | 4.24 / 4.98 / 5.56 | 3.30 / 3.69 / 3.94 | 92 % | 100 % |
| faster-whisper small (float32) | 5.25 / 6.20 / 6.87 | 4.32 / 4.83 / 5.28 | 38 % | 92 % |
