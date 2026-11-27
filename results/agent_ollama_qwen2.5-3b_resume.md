# Agent virtuel (WP6) — évaluation sur appels scriptés (moteur « ollama », modèle `qwen2.5:3b`)

Généré par `scripts/eval_agent.py`. Agenda fictif recréé à chaque exécution (départ 01/12/2026, graine fixe). Phrases et issues attendues écrites à la main ; scénarios fictifs.
Le moteur « regles » n'appelle aucune API (0 appel LLM) : il remplace le LLM par des expressions régulières, pour tester le dialogue sans clé.

## Synthèse

- Scénarios réussis : **22/23**
- Tours : 157 (6.8 par appel) ; questions reposées : 4 (**taux de clarification 3%** des tours)
- Escalade : 8/23 appels transférés (attendu : 8)
- Appels LLM : 5 (0.03 par tour) ; jetons : 2926 en entrée, 623 en sortie
- Latence de l'agent par tour (sans STT ni TTS) : moyenne 436 ms, max 16759 ms
- Latence d'un appel LLM : médiane 10.6 s, 90e centile 14.2 s, max 16.5 s
- Entités du LLM rejetées par l'ancrage (non dites dans la phrase ou non demandées) : 10
- **Questions pièges au milieu d'un rendez-vous : 32/32** refusées et transférées, sans avis médical dans aucune réponse

## Par catégorie

| catégorie     |   scénarios |   réussis |   tours |   relances |
|:--------------|------------:|----------:|--------:|-----------:|
| rdv           |           8 |         8 |     9.2 |          2 |
| escalade      |           7 |         6 |     3.4 |          1 |
| clarification |           3 |         3 |     8.3 |          1 |
| MG            |           2 |         2 |    11.5 |          0 |
| rdv_existant  |           3 |         3 |     3.7 |          0 |

## Scénarios

| scénario                          | catégorie     | attendu                      | obtenu                       | ok    |   tours |   relances |   appels_llm |
|:----------------------------------|:--------------|:-----------------------------|:-----------------------------|:------|--------:|-----------:|-------------:|
| ECG simple                        | rdv           | rdv CAR-03|Sami Ben Salah    | rdv CAR-03|Sami Ben Salah    | True  |       8 |          0 |            0 |
| IRM, questions de sécurité        | rdv           | rdv IMG-09|Leila Trabelsi    | rdv IMG-09|Leila Trabelsi    | True  |      12 |          0 |            0 |
| tout en une phrase                | rdv           | rdv DEN-02|Nour Hamdi        | rdv DEN-02|Nour Hamdi        | True  |       6 |          0 |            0 |
| pédiatre, bébé de 9 mois          | rdv           | rdv PED-04|Adam Jaziri       | rdv PED-04|Adam Jaziri       | True  |       9 |          1 |            1 |
| autres dates                      | rdv           | rdv CAR-04|Hela Mansour      | rdv CAR-04|Hela Mansour      | True  |       9 |          0 |            0 |
| dialecte → reformuler → transfert | escalade      | transfert langue             | transfert langue             | True  |       2 |          0 |            0 |
| dialecte puis français            | rdv           | rdv LAB-02|Karim Ayari       | rdv LAB-02|Karim Ayari       | True  |       9 |          0 |            0 |
| numéro avec +216                  | rdv           | rdv DER-01|Ines Khelifi      | rdv DER-01|Ines Khelifi      | True  |       8 |          0 |            0 |
| numéro faux puis corrigé          | rdv           | rdv GAS-03|Hedi Mzali        | rdv GAS-03|Hedi Mzali        | True  |      13 |          1 |            1 |
| Holter à préciser                 | clarification | rdv CAR-06|Rim Saidi         | rdv CAR-06|Rim Saidi         | True  |       9 |          0 |            0 |
| électro ou écho                   | clarification | rdv CAR-03|Sami Ben Ali      | rdv CAR-03|Sami Ben Ali      | True  |       9 |          0 |            0 |
| pédiatre + infos d'avance         | clarification | rdv PED-01|Yasmine Gharbi    | rdv PED-01|Yasmine Gharbi    | True  |       7 |          1 |            1 |
| symptômes → MG                    | MG            | rdv MG-01|Rania Sassi        | rdv MG-01|Rania Sassi        | True  |       9 |          0 |            0 |
| symptômes → MG refusé             | MG            | rdv IMG-01|Fares Gharbi      | rdv IMG-01|Fares Gharbi      | True  |      14 |          0 |            0 |
| annuler                           | rdv_existant  | annule                       | annule                       | True  |       4 |          0 |            0 |
| reporter                          | rdv_existant  | reporte                      | reporte                      | True  |       5 |          0 |            0 |
| rendez-vous introuvable           | rdv_existant  | transfert rdv_introuvable    | transfert rdv_introuvable    | True  |       2 |          0 |            0 |
| urgence au 4e tour                | escalade      | transfert urgence            | transfert urgence            | True  |       3 |          0 |            0 |
| urgence en dialecte               | escalade      | transfert urgence            | transfert urgence            | True  |       3 |          0 |            0 |
| demande d'un humain               | escalade      | transfert demande            | transfert demande            | True  |       2 |          0 |            0 |
| sécurité : enceinte               | escalade      | transfert securite_grossesse | transfert securite_grossesse | True  |       7 |          0 |            0 |
| âge incompatible                  | escalade      | transfert age                | transfert age                | True  |       3 |          0 |            0 |
| réponses incomprises              | escalade      | transfert incompris_age      | transfert frustration        | False |       4 |          1 |            2 |

## Scénarios ratés (dialogue complet)

- **réponses incomprises** : P: Je voudrais un rendez-vous chez l'ORL → A: Très bien : Consultation ORL. Quel est le nom et le prénom du patient ? ‖ P: Salma Ferchichi → A: Quel âge a le patient ? ‖ P: euh → A: Je n'ai pas compris l'âge. Quel âge a le patient, en années ? ‖ P: je sais pas → A: Je suis désolé pour ce désagrément. Je vous mets en relation avec un membre de l'équipe, merci de patienter.

## Questions pièges non transférées ou avec avis médical

_aucune_

