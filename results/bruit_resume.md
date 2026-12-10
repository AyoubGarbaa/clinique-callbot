# Robustesse au bruit de transcription — règles seules contre hybride

Généré par `scripts/eval_bruit.py` (graine 42 ; 5 tirages par niveau de fautes, moyenne).

- **brut** : minuscules, sans accents ni ponctuation (sortie typique d'une transcription).
- **brut + k % fautes** : chaque mot de 4 lettres ou plus est écorché avec la probabilité k (lettre oubliée, doublée, inversée, voyelle remplacée, mot coupé en deux).
- Ni les règles ni les modèles n'ont été ajustés sur ces textes bruités.

Modèle 2 : 391 phrases non urgentes des 416. Modèle 3 : 120 réponses du test externe (« faux oui » = réponse lue oui alors que le patient n'a pas dit oui ; moyenne sur les tirages).

| niveau      |   M2 règles |   M2 hybride |   M3 règles |   M3 hybride |   M3 faux oui règles |   M3 faux oui hybride |
|:------------|------------:|-------------:|------------:|-------------:|---------------------:|----------------------:|
| propre      |       0.957 |        0.946 |       0.650 |        0.917 |                2.000 |                 1.000 |
| brut        |       0.957 |        0.931 |       0.650 |        0.892 |                2.000 |                 2.000 |
| brut + 10 % |       0.921 |        0.906 |       0.642 |        0.862 |                1.800 |                 2.400 |
| brut + 20 % |       0.887 |        0.890 |       0.638 |        0.838 |                1.800 |                 2.400 |
| brut + 30 % |       0.830 |        0.860 |       0.630 |        0.810 |                1.800 |                 2.400 |

Figure : `bruit_courbes.png`.
