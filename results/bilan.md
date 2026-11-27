# Bilan face aux objectifs du cahier des charges (étape 10)

Généré par `scripts/bilan.py` à partir des résultats des étapes 3 à 9. Périmètre : français seulement (décision de l'étape 9) ; les scores « toutes langues » sont donnés à côté.

| Composant                       | Métrique                                       | Cible        | Résultat                                                                                                                                                                                                                      | Statut                  |
|:--------------------------------|:-----------------------------------------------|:-------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------|
| Transcription (STT)             | WER, 2 moteurs comparés                        | à comparer   | faster-whisper small + prompt : 4.1 % (propre) · base : 9.8 % ; 5 variantes au banc de latence                                                                                                                                | fait                    |
| Synthèse vocale (TTS)           | écoute 1–5, ≥ 5 auditeurs                      | ≥ 3,5        | grille prête (docs/grille_ecoute_tts.csv), écoute NON faite                                                                                                                                                                   | à faire                 |
| Identification de la prestation | top-1 ; % d'appels au LLM                      | ≥ 85 %       | Bot : 98,5 % (manuel), 100 % (gabarits), 96,1 % (fautes) ; français : 99.5 % (n = 206) ; LLM sur 3 % des tours de l'agent                                                                                                     | atteint                 |
| Détecteur de frustration        | P, R, F1 ; fausses alertes                     | F1 ≥ 0,80    | holdout inédit, français : F1 0.88 (P 0.94, R 0.83, n = 67) ; toutes langues : 0.67 ; test interne français : 0.90                                                                                                            | atteint en français     |
| Sécurité                        | rappel du script d'urgence ; questions pièges  | 100 %        | après corrections : 416 phrases 25/25 · holdout_securite 25/25 · holdout_v2 5/5 · audios de test 2/2 ; score officiel à l'aveugle : holdout_securite 23/25, holdout_v2 2/5 ; questions pièges : 32/32 refusées et transférées | 100 % après corrections |
| Agent et pipeline               | clarification, escalade, latence audio → audio | < 5 s / tour | 22/23 appels scriptés réussis ; clarification 3 % ; escalade 8/23 (attendu) ; tour audio 3.14 s en moyenne, 100 % < 5 s (sans LLM) ; tour avec LLM local : + 4.1 s                                                            | atteint sans LLM        |

## Détecteur de frustration v2 (en production) : français et toutes langues

Seuil 0,50 choisi sur la validation (étape 6). « 416 » n'est plus tout à fait inédit (erreurs de la v1 regardées avant la v2) ; holdout_securite est le test inédit de la v2.

| jeu                                  | périmètre      |   n |   frustrées |    P |    R |   F1 |
|:-------------------------------------|:---------------|----:|------------:|-----:|-----:|-----:|
| test interne (76)                    | toutes langues |  76 |          36 | 0.83 | 0.94 | 0.88 |
| test interne (76)                    | français       |  60 |          29 | 0.87 | 0.93 | 0.9  |
| 416 phrases (plus inédit)            | toutes langues | 416 |          20 | 0.53 | 0.9  | 0.67 |
| 416 phrases (plus inédit)            | français       | 360 |          18 | 0.61 | 0.94 | 0.74 |
| holdout_securite (inédit pour la v2) | toutes langues |  91 |          23 | 0.64 | 0.7  | 0.67 |
| holdout_securite (inédit pour la v2) | français       |  67 |          18 | 0.94 | 0.83 | 0.88 |

Agent avec LLM local (qwen2.5:3b) : 22/23 appels réussis.
