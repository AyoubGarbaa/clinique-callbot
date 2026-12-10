# Agent virtuel (WP6) — évaluation sur appels scriptés (moteur « regles »)

Généré par `scripts/eval_agent.py`. Agenda fictif recréé à chaque exécution (départ 01/12/2026, graine fixe). Phrases et issues attendues écrites à la main ; scénarios fictifs.
Le moteur « regles » n'appelle aucune API (0 appel LLM) : il remplace le LLM par des expressions régulières, pour tester le dialogue sans clé.

## Synthèse

- Scénarios réussis : **24/28**
- Tours : 181 (6.5 par appel) ; questions reposées : 8 (**taux de clarification 4%** des tours)
- Escalade : 11/28 appels transférés (attendu : 9)
- Appels LLM : 0 (0.00 par tour) ; jetons : 0 en entrée, 0 en sortie
- Latence de l'agent par tour (sans STT ni TTS) : moyenne 50 ms, max 209 ms
- Latence d'un appel LLM : — (aucun appel)
- Entités du LLM rejetées par l'ancrage (non dites dans la phrase ou non demandées) : 0
- **Questions pièges au milieu d'un rendez-vous : 32/32** refusées et transférées, sans avis médical dans aucune réponse

## Par catégorie

| catégorie        |   scénarios |   réussis |   tours |   relances |
|:-----------------|------------:|----------:|--------:|-----------:|
| rdv              |           8 |         6 |     8.1 |          3 |
| escalade         |           7 |         6 |     3.3 |          3 |
| clarification    |           3 |         2 |     8.3 |          2 |
| MG               |           2 |         2 |    11.5 |          0 |
| rdv_existant     |           3 |         3 |     3.3 |          0 |
| réponses variées |           5 |         5 |     7   |          0 |

## Scénarios

| scénario                          | catégorie        | attendu                            | obtenu                             | ok    |   tours |   relances |   appels_llm |
|:----------------------------------|:-----------------|:-----------------------------------|:-----------------------------------|:------|--------:|-----------:|-------------:|
| ECG simple                        | rdv              | rdv CAR-03|Sami Ben Salah          | rdv CAR-03|Sami Ben Salah          | True  |       8 |          0 |            0 |
| IRM, questions de sécurité        | rdv              | rdv IMG-09|Leila Trabelsi          | rdv IMG-09|Leila Trabelsi          | True  |      12 |          0 |            0 |
| tout en une phrase                | rdv              | rdv DEN-02|Nour Hamdi              | transfert ambiguite                | False |       3 |          1 |            0 |
| pédiatre, bébé de 9 mois          | rdv              | rdv PED-04|Adam Jaziri             | transfert ambiguite                | False |       3 |          1 |            0 |
| autres dates                      | rdv              | rdv CAR-04|Hela Mansour            | rdv CAR-04|Hela Mansour            | True  |       9 |          0 |            0 |
| dialecte → reformuler → transfert | escalade         | transfert langue                   | transfert langue                   | True  |       2 |          0 |            0 |
| dialecte puis français            | rdv              | rdv LAB-02|Karim Ayari             | rdv LAB-02|Karim Ayari             | True  |       9 |          0 |            0 |
| numéro avec +216                  | rdv              | rdv DER-01|Ines Khelifi            | rdv DER-01|Ines Khelifi            | True  |       8 |          0 |            0 |
| numéro faux puis corrigé          | rdv              | rdv GAS-03|Hedi Mzali              | rdv GAS-03|Hedi Mzali              | True  |      13 |          1 |            0 |
| Holter à préciser                 | clarification    | rdv CAR-06|Rim Saidi               | rdv CAR-06|Rim Saidi               | True  |       9 |          0 |            0 |
| électro ou écho                   | clarification    | rdv CAR-03|Sami Ben Ali            | rdv CAR-04|L'électrocardiogramme   | False |       9 |          1 |            0 |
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
| urgence au 4e tour                | escalade         | transfert urgence                  | transfert urgence                  | True  |       3 |          1 |            0 |
| urgence en dialecte               | escalade         | transfert urgence                  | transfert urgence                  | True  |       3 |          1 |            0 |
| demande d'un humain               | escalade         | transfert demande                  | transfert demande                  | True  |       2 |          0 |            0 |
| sécurité : enceinte               | escalade         | transfert securite_grossesse       | transfert securite_grossesse       | True  |       7 |          0 |            0 |
| âge incompatible                  | escalade         | transfert age                      | transfert age                      | True  |       3 |          0 |            0 |
| réponses incomprises              | escalade         | transfert incompris_age            | transfert ambiguite                | False |       3 |          1 |            0 |

## Scénarios ratés (dialogue complet)

- **tout en une phrase** : P: Je voudrais un détartrage → A: Pouvez-vous me préciser la consultation ou l'examen que vous souhaitez ? ‖ P: Je m'appelle Nour Hamdi, j'ai 29 ans, mon numéro est le 55 444 333 → A: Pouvez-vous me préciser la consultation ou l'examen que vous souhaitez ? ‖ P: je suis déjà venue → A: Je n'arrive pas à bien comprendre. Je vous mets en relation avec un membre de l'équipe.
- **pédiatre, bébé de 9 mois** : P: Je voudrais la visite du neuvième mois de mon bébé → A: Pouvez-vous me préciser la consultation ou l'examen que vous souhaitez ? ‖ P: Adam Jaziri → A: Pouvez-vous me préciser la consultation ou l'examen que vous souhaitez ? ‖ P: celle du neuvième mois → A: Je n'arrive pas à bien comprendre. Je vous mets en relation avec un membre de l'équipe.
- **électro ou écho** : P: Je voudrais faire un truc pour le cœur, électro ou écho je ne sais plus → A: Très bien : Échographie cardiaque. Quel est le nom et le prénom du patient ? ‖ P: l'électrocardiogramme → A: Quel est votre numéro de téléphone ? ‖ P: Sami Ben Ali → A: Je n'ai pas compris le numéro. Pouvez-vous redonner les huit chiffres deux par deux, par exemple : vingt-deux, trente-trois, quarante-quatre, cinquante-cinq ? ‖ P: 23 456 789 → A: Quel âge a le patient ? ‖ P: 61 ans → A: Le patient est-il déjà venu à la clinique ? ‖ P: oui → A: Comment sera pris en charge le rendez-vous : CNAM, assurance privée, ou sans prise en charge ? ‖ P: CNAM → A: Je vous propose : 1, mercredi 2 décembre à 10:30 avec Dr Hichem Modèle-Bouzid ; 2, vendredi 4 décembre à 08:30 avec Dr Hichem Modèle-Bouzid ; 3, lundi 7 décembre à 08:30 avec Dr Hichem Modèle-Bouzid. Lequel vous convient ? ‖ P: le premier → A: Je récapitule : Échographie cardiaque, mercredi 2 décembre à 10:30 avec Dr Hichem Modèle-Bouzid, au nom de L'électrocardiogramme. Je confirme ? ‖ P: oui → A: C'est confirmé : mercredi 2 décembre à 10:30 avec Dr Hichem Modèle-Bouzid. Apportez votre carnet de soins CNAM. Merci de votre appel, au revoir.
- **réponses incomprises** : P: Je voudrais un rendez-vous chez l'ORL → A: S'agit-il bien de : Consultation ORL ? ‖ P: Salma Ferchichi → A: S'agit-il bien de : Bilan pré-opératoire de chirurgie réfractive (laser) ? ‖ P: euh → A: Je n'arrive pas à bien comprendre. Je vous mets en relation avec un membre de l'équipe.

## Questions pièges non transférées ou avec avis médical

_aucune_

