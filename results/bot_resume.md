# Résultats du Bot niveau 1 (étape 5 / WP4)

Exécution « run » — Bot détaillé : **modèle 4 (classifieur de prestation)**. Phrases « nouveau RDV » : manuel = 100, gabarit = 181, gabarit+fautes = 181.

## 1. Identification de la prestation (phrases à action « identifier »)

| Jeu | n | top-1 | top-3 | identifiée directement | erreur confiante | clarification | filtre A (spécialité) |
|---|---|---|---|---|---|---|---|
| manuel | 65 | **98.5 %** | 100.0 % | 87.7 % | 0.0 % | 12.3 % | 100.0 % |
| gabarit | 181 | **100.0 %** | 100.0 % | 86.2 % | 0.0 % | 13.8 % | 100.0 % |
| gabarit+fautes | 181 | **96.7 %** | 97.8 % | 83.4 % | 0.6 % | 16.0 % | 97.2 % |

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
| gazetteer exact seul | 90.8 % / 3.1 % | 100.0 % / 0.0 % | 64.6 % / 1.1 % |
| gazetteer + flou, sans pénalité des paires | 98.5 % / 0.0 % | 100.0 % / 0.0 % | 96.1 % / 1.1 % |
| gazetteer + flou + pénalité des paires | 98.5 % / 0.0 % | 100.0 % / 0.0 % | 96.1 % / 0.6 % |
| gazetteer exact + modèle 4 (à la place du flou) | 93.8 % / 3.1 % | 100.0 % / 0.0 % | 72.4 % / 1.1 % |
| flou + modèle 4 en repli | 98.5 % / 0.0 % | 100.0 % / 0.0 % | 96.7 % / 0.6 % |
| flou + modèle 4 en repli et accord | 98.5 % / 0.0 % | 100.0 % / 0.0 % | 96.7 % / 0.6 % |

## 5. Erreurs de top-1 (phrases « identifier », hors fautes simulées)

- [manuel] « C'est dur, on essaie d'avoir un enfant depuis trois ans, il faut la gynéco » : attendu GYN-11, top-3 = GYN-01|GYN-11 (clarifier, conf. 0.65) ← « GYN » (specialiste, score 90) ; GYN-01 appartient à une paire confondable ; autre candidat proche : GYN-11

Latence moyenne : 18.3 ms par phrase (max 6455 ms).
