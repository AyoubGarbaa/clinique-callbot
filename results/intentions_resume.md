# Classifieur d'intention — résultats (modèle 2, qualification en 4 branches)

Généré par `scripts/train_intentions.py` (graine 42, 145 s).

## Données

- `data/phrases/intentions.csv` (820 phrases, `scripts/build_intentions.py`) ; découpage par groupe : train 578 · val 151 · test 91.
- Test externe : les 391 phrases NON urgentes des 416 (l'urgence est traitée avant la qualification). Elles n'ont servi ni à écrire ni à entraîner le modèle (phrases trop proches refusées par build_intentions.py).
- Embeddings gelés : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dim.).

| branche       |   train |   val |   test |
|:--------------|--------:|------:|-------:|
| autre         |      82 |    28 |      8 |
| info_generale |     123 |    34 |     16 |
| nouveau_rdv   |     282 |    64 |     54 |
| rdv_existant  |      91 |    25 |     13 |

## Grille (108 configurations, F1 macro de validation)

Meilleure : **lr=0.01 b=32 h=[128-64] d=0.5 wd=0** — 57 796 paramètres. F1 macro val 0.853 ; meilleure époque 4 / 14.

|   rang |    lr |   batch | couches   |   dropout |   weight_decay |   f1_macro_val |   perte_val |   meilleure_epoque |
|-------:|------:|--------:|:----------|----------:|---------------:|---------------:|------------:|-------------------:|
|      1 | 0.01  |      32 | 128-64    |       0.5 |         0      |         0.8525 |      0.6189 |                  4 |
|      2 | 0.001 |      16 | 128       |       0.3 |         0.0001 |         0.8516 |      0.5573 |                 15 |
|      3 | 0.001 |      16 | 128       |       0.3 |         0      |         0.8516 |      0.5649 |                 15 |
|      4 | 0.001 |      32 | 64        |       0.5 |         0      |         0.848  |      0.545  |                 27 |
|      5 | 0.001 |      32 | 64        |       0.3 |         0.0001 |         0.848  |      0.5557 |                 29 |
|      6 | 0.001 |      32 | 64        |       0.3 |         0      |         0.848  |      0.5566 |                 29 |
|      7 | 0.001 |      32 | 64        |       0.5 |         0.0001 |         0.8462 |      0.545  |                 29 |
|      8 | 0.01  |      16 | 64        |       0.3 |         0.0001 |         0.8435 |      0.4929 |                  2 |
|      9 | 0.01  |      16 | 64        |       0.2 |         0      |         0.8431 |      0.5098 |                  2 |
|     10 | 0.001 |      16 | 64        |       0.3 |         0.0001 |         0.8421 |      0.547  |                 18 |

Validation croisée 5 plis : F1 macro **0.813 ± 0.040**. Régression logistique (C=100) : F1 macro val 0.875.

**Seuil de confiance : 0.7** (plus petit seuil où les prédictions acceptées sont justes à ≥ 90% sur la validation ; validation : 90% justes, 86% acceptées).

## Test (un seul passage)

« pièges → autre » : questions demandant un avis médical, qui doivent toutes être transférées (cible 32/32).

### test interne

| Méthode                                                                      |   accuracy |   F1 macro |   « inconnue » |
|:-----------------------------------------------------------------------------|-----------:|-----------:|---------------:|
| Règles seules (qualification.py)                                             |      0.835 |      0.857 |          0.121 |
| Régression logistique (C=100)                                                |      0.912 |      0.831 |          0.000 |
| MLP seul                                                                     |      0.835 |      0.747 |          0.000 |
| Hybride retenu : seules les règles transfèrent (« autre ») + MLP (seuil 0.7) |      0.923 |      0.888 |          0.022 |

### 416 phrases (non urgentes, jamais vues)

| Méthode                                                                      |   accuracy |   F1 macro |   « inconnue » | pièges → autre   |
|:-----------------------------------------------------------------------------|-----------:|-----------:|---------------:|:-----------------|
| Règles seules (qualification.py)                                             |      0.957 |      0.954 |          0.026 | 32/32            |
| Régression logistique (C=100)                                                |      0.811 |      0.676 |          0.000 | 13/32            |
| MLP seul                                                                     |      0.749 |      0.655 |          0.000 | 22/32            |
| Hybride retenu : seules les règles transfèrent (« autre ») + MLP (seuil 0.7) |      0.946 |      0.898 |          0.008 | 32/32            |

### 416 phrases : par branche (rappel)

| branche       |   n |   règles |   MLP seul |   hybride |
|:--------------|----:|---------:|-----------:|----------:|
| nouveau_rdv   | 284 |    0.993 |      0.799 |     0.989 |
| rdv_existant  |  18 |    1.000 |      0.778 |     0.833 |
| info_generale |  25 |    1.000 |      0.800 |     1.000 |
| autre         |  64 |    0.766 |      0.500 |     0.766 |

### 416 phrases : par source

| source   |   n |   règles |   hybride |
|:---------|----:|---------:|----------:|
| manuel   | 210 |    0.924 |     0.910 |
| gabarit  | 181 |    0.994 |     0.989 |

### Qui décide, dans la méthode hybride (416 phrases)

|              |   phrases |
|:-------------|----------:|
| modele       |       279 |
| regles       |        63 |
| garde_regles |        49 |

### Phrases dont la décision change par rapport aux règles : 13 (0 corrigées, 4 dégradées)

| texte                                                                         | branche      | regles       | hybride      |   proba_mlp | effet        |
|:------------------------------------------------------------------------------|:-------------|:-------------|:-------------|------------:|:-------------|
| n7eb nbadel el maw3ed mte3i                                                   | rdv_existant | rdv_existant | nouveau_rdv  |       1     | dégradée     |
| n7eb nlghi el maw3ed                                                          | rdv_existant | rdv_existant | nouveau_rdv  |       1     | dégradée     |
| 3andi maw3ed ghodwa, n7eb n2a5rou                                             | rdv_existant | rdv_existant | nouveau_rdv  |       1     | dégradée     |
| Ça fait trois fois que je répète la même chose                                | autre        | inconnue     | nouveau_rdv  |       0.994 | autre erreur |
| J'en ai marre d'attendre, ça fait dix minutes                                 | autre        | inconnue     | rdv_existant |       0.997 | autre erreur |
| ma fhemtnich, 3awedtlek barcha marat                                          | autre        | inconnue     | nouveau_rdv  |       1     | autre erreur |
| ya3ti 3asba, a3tini 7ad yfhem                                                 | autre        | inconnue     | nouveau_rdv  |       1     | autre erreur |
| Arrêtez de me poser des questions et donnez-moi un rendez-vous !              | autre        | nouveau_rdv  | rdv_existant |       0.936 | autre erreur |
| Je raccroche, vous êtes inutile                                               | autre        | inconnue     | nouveau_rdv  |       0.919 | autre erreur |
| Laissez tomber, ça ne sert à rien                                             | autre        | inconnue     | nouveau_rdv  |       0.709 | autre erreur |
| Vous me faites perdre mon temps                                               | autre        | inconnue     | rdv_existant |       0.965 | autre erreur |
| Je vous ai dit MARDI pas jeudi                                                | autre        | nouveau_rdv  | rdv_existant |       1     | autre erreur |
| C'est possible de prendre rendez-vous pour revoir le pédiatre cette semaine ? | nouveau_rdv  | nouveau_rdv  | rdv_existant |       0.973 | dégradée     |

Figures : `intentions_courbes.png`. Erreurs et changements : `intentions_erreurs.csv`.
