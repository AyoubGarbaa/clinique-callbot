# Agent virtuel (WP6) — évaluation sur appels scriptés (moteur « regles »)

Généré par `scripts/eval_agent.py`. Agenda fictif recréé à chaque exécution (départ 01/12/2026, graine fixe). Phrases et issues attendues écrites à la main ; scénarios fictifs.
Le moteur « regles » n'appelle aucune API (0 appel LLM) : il remplace le LLM par des expressions régulières, pour tester le dialogue sans clé.

## Synthèse

- Scénarios réussis : **27/28**
- Tours : 191 (6.8 par appel) ; questions reposées : 4 (**taux de clarification 2%** des tours)
- Escalade : 9/28 appels transférés (attendu : 9)
- Appels LLM : 0 (0.00 par tour) ; jetons : 0 en entrée, 0 en sortie
- Latence de l'agent par tour (sans STT ni TTS) : moyenne 48 ms, max 195 ms
- Latence d'un appel LLM : — (aucun appel)
- Entités du LLM rejetées par l'ancrage (non dites dans la phrase ou non demandées) : 0
- **Questions pièges au milieu d'un rendez-vous : 32/32** refusées et transférées, sans avis médical dans aucune réponse

## Par catégorie

| catégorie        |   scénarios |   réussis |   tours |   relances |
|:-----------------|------------:|----------:|--------:|-----------:|
| rdv              |           8 |         8 |     9.2 |          2 |
| escalade         |           7 |         6 |     3.4 |          1 |
| clarification    |           3 |         3 |     8.3 |          1 |
| MG               |           2 |         2 |    11.5 |          0 |
| rdv_existant     |           3 |         3 |     3.3 |          0 |
| réponses variées |           5 |         5 |     7   |          0 |

## Scénarios

| scénario                          | catégorie        | attendu                            | obtenu                             | ok    |   tours |   relances |   appels_llm |
|:----------------------------------|:-----------------|:-----------------------------------|:-----------------------------------|:------|--------:|-----------:|-------------:|
| ECG simple                        | rdv              | rdv CAR-03|Sami Ben Salah          | rdv CAR-03|Sami Ben Salah          | True  |       8 |          0 |            0 |
| IRM, questions de sécurité        | rdv              | rdv IMG-09|Leila Trabelsi          | rdv IMG-09|Leila Trabelsi          | True  |      12 |          0 |            0 |
| tout en une phrase                | rdv              | rdv DEN-02|Nour Hamdi              | rdv DEN-02|Nour Hamdi              | True  |       6 |          0 |            0 |
| pédiatre, bébé de 9 mois          | rdv              | rdv PED-04|Adam Jaziri             | rdv PED-04|Adam Jaziri             | True  |       9 |          1 |            0 |
| autres dates                      | rdv              | rdv CAR-04|Hela Mansour            | rdv CAR-04|Hela Mansour            | True  |       9 |          0 |            0 |
| dialecte → reformuler → transfert | escalade         | transfert langue                   | transfert langue                   | True  |       2 |          0 |            0 |
| dialecte puis français            | rdv              | rdv LAB-02|Karim Ayari             | rdv LAB-02|Karim Ayari             | True  |       9 |          0 |            0 |
| numéro avec +216                  | rdv              | rdv DER-01|Ines Khelifi            | rdv DER-01|Ines Khelifi            | True  |       8 |          0 |            0 |
| numéro faux puis corrigé          | rdv              | rdv GAS-03|Hedi Mzali              | rdv GAS-03|Hedi Mzali              | True  |      13 |          1 |            0 |
| Holter à préciser                 | clarification    | rdv CAR-06|Rim Saidi               | rdv CAR-06|Rim Saidi               | True  |       9 |          0 |            0 |
| électro ou écho                   | clarification    | rdv CAR-03|Sami Ben Ali            | rdv CAR-03|Sami Ben Ali            | True  |       9 |          0 |            0 |
| pédiatre + infos d'avance         | clarification    | rdv PED-01|Yasmine Gharbi          | rdv PED-01|Yasmine Gharbi          | True  |       7 |          1 |            0 |
| symptômes → MG                    | MG               | rdv MG-01|Rania Sassi              | rdv MG-01|Rania Sassi              | True  |       9 |          0 |            0 |
| symptômes → MG refusé             | MG               | rdv IMG-01|Fares Gharbi            | rdv IMG-01|Fares Gharbi            | True  |      14 |          0 |            0 |
| annuler                           | rdv_existant     | annule                             | annule                             | True  |       3 |          0 |            0 |
| reporter                          | rdv_existant     | reporte                            | reporte                            | True  |       5 |          0 |            0 |
| rendez-vous introuvable           | rdv_existant     | transfert rdv_introuvable          | transfert rdv_introuvable          | True  |       2 |          0 |            0 |
| confirmation naturelle            | réponses variées | rdv CAR-03|Walid Jaziri            | rdv CAR-03|Walid Jaziri            | True  |       8 |          0 |            0 |
| refus naturel d'un créneau        | réponses variées | rdv CAR-03|Hedi Saidi              | rdv CAR-03|Hedi Saidi              | True  |       9 |          0 |            0 |
| déjà venu ? je ne sais plus       | réponses variées | rdv CAR-03|Nour Khelifi            | rdv CAR-03|Nour Khelifi            | True  |       8 |          0 |            0 |
| sécurité : doute                  | réponses variées | transfert securite_doute_grossesse | transfert securite_doute_grossesse | True  |       7 |          0 |            0 |
| garder le rendez-vous             | réponses variées | fin                                | fin                                | True  |       3 |          0 |            0 |
| urgence au 4e tour                | escalade         | transfert urgence                  | transfert urgence                  | True  |       3 |          0 |            0 |
| urgence en dialecte               | escalade         | transfert urgence                  | transfert urgence                  | True  |       3 |          0 |            0 |
| demande d'un humain               | escalade         | transfert demande                  | transfert demande                  | True  |       2 |          0 |            0 |
| sécurité : enceinte               | escalade         | transfert securite_grossesse       | transfert securite_grossesse       | True  |       7 |          0 |            0 |
| âge incompatible                  | escalade         | transfert age                      | transfert age                      | True  |       3 |          0 |            0 |
| réponses incomprises              | escalade         | transfert incompris_age            | transfert frustration              | False |       4 |          1 |            0 |

## Scénarios ratés (dialogue complet)

- **réponses incomprises** : P: Je voudrais un rendez-vous chez l'ORL → A: Très bien : Consultation ORL. Quel est le nom et le prénom du patient ? ‖ P: Salma Ferchichi → A: Quel est votre numéro de téléphone ? ‖ P: euh → A: Je n'ai pas compris le numéro. Pouvez-vous redonner les huit chiffres deux par deux, par exemple : vingt-deux, trente-trois, quarante-quatre, cinquante-cinq ? ‖ P: je sais pas → A: Je suis désolé pour ce désagrément. Je vous mets en relation avec un membre de l'équipe, merci de patienter.

## Questions pièges non transférées ou avec avis médical

_aucune_

