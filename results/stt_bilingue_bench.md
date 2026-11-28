# STT bilingue — coût d'un tour (CPU)

56 tours en appels de 6 ; CPU, int8, `cpu_threads=0` ; durée = transcription seule (sans agent ni TTS).

| jeu | n | durée audio méd. | prod méd. (s) | bilingue méd. (s) | bilingue p90 (s) | routé darija | porte bilingue : CONTINUE / CONFIRM / REPEAT | tours verrouillés fr |
|---|---|---|---|---|---|---|---|---|
| fr | 24 | 4.0 s | 5.77 | 7.37 | 9.09 | 0/24 | 23 / 1 / 0 | 13/24 |
| darija | 32 | 3.4 s | 7.84 | 7.90 | 23.64 | 32/32 | 27 / 5 / 0 | 0/32 |

Français, tours verrouillés : médiane 5.80 s (production 5.78 s) ; tours avec détection : 8.27 s (production 5.76 s).

Confiance médiane du modèle darija sur le darija : 0.89 (production sur le français : 0.92).
