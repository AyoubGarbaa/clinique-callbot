# Résultats du Bot niveau 1 (étape 5 / WP4)

Exécution « apres_ajustement ». Phrases « nouveau RDV » : manuel = 100, gabarit = 182, gabarit+fautes = 182.

## 1. Identification de la prestation (phrases à action « identifier »)

| Jeu | n | top-1 | top-3 | identifiée directement | erreur confiante | clarification | filtre A (spécialité) |
|---|---|---|---|---|---|---|---|
| manuel | 65 | **96.9 %** | 98.5 % | 86.2 % | 1.5 % | 12.3 % | 98.5 % |
| gabarit | 182 | **96.2 %** | 96.2 % | 82.4 % | 0.0 % | 13.7 % | 96.2 % |
| gabarit+fautes | 182 | **90.7 %** | 92.3 % | 77.5 % | 1.1 % | 19.2 % | 91.2 % |

## 2. Symptômes seuls (principe directeur)

15 phrases. Médecine générale proposée : **100.0 %** · orientées vers un spécialiste : **0.0 %** (doit être 0 %).


## 3. Phrases ambiguës (paires confondables)

20 phrases. Le Bot clarifie : **85.0 %** · top-1 parmi les candidats attendus : 75.0 % · au moins un candidat attendu dans le top-3 : 90.0 %.

- « Je voudrais une radio du genou » : attendu IMG-02|IMG-09, Bot → identifier IMG-02|ORT-02
- « Je voudrais voir quelqu'un pour mon diabète » : attendu END-02|END-03, Bot → identifier END-02|END-04|END-03
- « Je voudrais un rendez-vous pour perdre du poids » : attendu END-07|END-08, Bot → identifier END-07|PED-08

## 4. Comparaison des variantes (top-1 / erreur confiante)

| Variante | manuel | gabarit | gabarit+fautes |
|---|---|---|---|
| gazetteer exact seul | 90.8 % / 4.6 % | 96.2 % / 0.0 % | 62.1 % / 1.6 % |
| gazetteer + flou, sans pénalité des paires | 96.9 % / 1.5 % | 96.2 % / 0.0 % | 90.7 % / 1.6 % |
| gazetteer + flou + pénalité des paires (retenu) | 96.9 % / 1.5 % | 96.2 % / 0.0 % | 90.7 % / 1.1 % |

## 5. Erreurs de top-1 (phrases « identifier », hors fautes simulées)

- [manuel] « n7eb na3mel ta7lil sokkor » : attendu LAB-02, top-3 = END-02 (identifier, conf. 0.9) ← « sokkor » (acte, score 100) ; END-02 appartient à une paire confondable
- [manuel] « C'est dur, on essaie d'avoir un enfant depuis trois ans, il faut la gynéco » : attendu GYN-11, top-3 = GYN-01|GYN-11 (clarifier, conf. 0.65) ← « GYN » (specialiste, score 90) ; GYN-01 appartient à une paire confondable ; autre candidat proche : GYN-11
- [gabarit] « Je voudrais un rendez-vous pour démangeaisons » : attendu DER-07, top-3 = MG-01 (proposer_MG, conf. 1.0) ← symptômes décrits sans acte ni spécialiste nommé
- [gabarit] « Je voudrais un rendez-vous pour vertiges » : attendu ORL-05, top-3 = MG-01 (proposer_MG, conf. 1.0) ← symptômes décrits sans acte ni spécialiste nommé
- [gabarit] « n7eb maw3ed sifflements oreille » : attendu ORL-07, top-3 = MG-01 (proposer_MG, conf. 1.0) ← symptômes décrits sans acte ni spécialiste nommé
- [gabarit] « J'aurais besoin d'un rendez-vous, voir flou » : attendu OPH-02, top-3 = MG-01 (proposer_MG, conf. 1.0) ← symptômes décrits sans acte ni spécialiste nommé
- [gabarit] « On m'a conseillé de faire maux de tête » : attendu NEU-04, top-3 = MG-01 (proposer_MG, conf. 1.0) ← symptômes décrits sans acte ni spécialiste nommé
- [gabarit] « On m'a conseillé de faire oublis » : attendu NEU-05, top-3 = MG-01 (proposer_MG, conf. 1.0) ← symptômes décrits sans acte ni spécialiste nommé
- [gabarit] « Bonjour, c'est pour coliques néphrétiques s'il vous plaît » : attendu URO-03, top-3 = MG-01 (proposer_MG, conf. 1.0) ← symptômes décrits sans acte ni spécialiste nommé

Latence moyenne : 2.0 ms par phrase (max 4 ms).
