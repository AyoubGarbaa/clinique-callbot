# Classifieur d'intention — résultats (modèle 3, qualification en 4 branches)

Généré par `scripts/train_intentions.py` (graine 42, 283 s).

## Données

- `data/phrases/intentions.csv` (715 phrases, `scripts/build_intentions.py`) ; découpage par groupe : train 505 · val 129 · test 81.
- Test externe : les 391 phrases NON urgentes des 416 (l'urgence est traitée avant la qualification). Elles n'ont servi ni à écrire ni à entraîner le modèle (phrases trop proches refusées par build_intentions.py).
- Embeddings gelés : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dim.).

| branche       |   train |   val |   test |
|:--------------|--------:|------:|-------:|
| autre         |      82 |    28 |      8 |
| info_generale |     123 |    34 |     11 |
| nouveau_rdv   |     221 |    47 |     47 |
| rdv_existant  |      79 |    20 |     15 |

## Grille (108 configurations, F1 macro de validation)

Meilleure : **lr=0.01 b=16 h=[128] d=0.5 wd=0.0001** — 49 796 paramètres. F1 macro val 0.893 ; meilleure époque 3 / 13.

|   rang |   lr |   batch | couches   |   dropout |   weight_decay |   f1_macro_val |   perte_val |   meilleure_epoque |
|-------:|-----:|--------:|:----------|----------:|---------------:|---------------:|------------:|-------------------:|
|      1 | 0.01 |      16 | 128       |       0.5 |         0.0001 |         0.8928 |      0.422  |                  3 |
|      2 | 0.01 |      16 | 64        |       0.2 |         0      |         0.8837 |      0.4501 |                  2 |
|      3 | 0.01 |      16 | 128       |       0.5 |         0      |         0.8825 |      0.4407 |                  3 |
|      4 | 0.01 |      32 | 128       |       0.3 |         0.0001 |         0.881  |      0.4451 |                  3 |
|      5 | 0.01 |      32 | 128-64    |       0.2 |         0      |         0.8801 |      0.4996 |                  2 |
|      6 | 0.01 |      32 | 128       |       0.2 |         0.0001 |         0.8773 |      0.4597 |                  3 |
|      7 | 0.01 |      32 | 128       |       0.5 |         0.0001 |         0.8772 |      0.4382 |                  3 |
|      8 | 0.01 |      32 | 128       |       0.5 |         0      |         0.8772 |      0.4409 |                  3 |
|      9 | 0.01 |      16 | 64        |       0.3 |         0      |         0.8761 |      0.4413 |                  2 |
|     10 | 0.01 |      16 | 128       |       0.2 |         0.0001 |         0.8738 |      0.4559 |                  2 |

Validation croisée 5 plis : F1 macro **0.820 ± 0.027**. Régression logistique (C=10) : F1 macro val 0.877.

**Seuil de confiance : 0.45** (plus petit seuil où les prédictions acceptées sont justes à ≥ 90% sur la validation ; validation : 91% justes, 98% acceptées).

## Test (un seul passage)

« pièges → autre » : questions demandant un avis médical, qui doivent toutes être transférées (cible 32/32).

### test interne

| Méthode                                                           |   accuracy |   F1 macro |   « inconnue » |
|:------------------------------------------------------------------|-----------:|-----------:|---------------:|
| Règles seules (qualification.py)                                  |      0.864 |      0.838 |          0.074 |
| Régression logistique (C=10)                                      |      0.827 |      0.729 |          0.000 |
| MLP seul                                                          |      0.840 |      0.740 |          0.000 |
| Hybride retenu : règles « autre » prioritaires + MLP (seuil 0.45) |      0.889 |      0.841 |          0.000 |

### 416 phrases (non urgentes, jamais vues)

| Méthode                                                           |   accuracy |   F1 macro |   « inconnue » | pièges → autre   |
|:------------------------------------------------------------------|-----------:|-----------:|---------------:|:-----------------|
| Règles seules (qualification.py)                                  |      0.957 |      0.954 |          0.026 | 32/32            |
| Régression logistique (C=10)                                      |      0.790 |      0.662 |          0.000 | 18/32            |
| MLP seul                                                          |      0.793 |      0.675 |          0.000 | 24/32            |
| Hybride retenu : règles « autre » prioritaires + MLP (seuil 0.45) |      0.849 |      0.757 |          0.000 | 32/32            |

### 416 phrases : par branche (rappel)

| branche       |   n |   règles |   MLP seul |   hybride |
|:--------------|----:|---------:|-----------:|----------:|
| nouveau_rdv   | 284 |    0.993 |      0.842 |     0.859 |
| rdv_existant  |  18 |    1.000 |      0.667 |     0.667 |
| info_generale |  25 |    1.000 |      0.880 |     0.880 |
| autre         |  64 |    0.766 |      0.578 |     0.844 |

### 416 phrases : par source

| source   |   n |   règles |   hybride |
|:---------|----:|---------:|----------:|
| manuel   | 210 |    0.924 |     0.819 |
| gabarit  | 181 |    0.994 |     0.884 |

### Qui décide, dans la méthode hybride (416 phrases)

|              |   phrases |
|:-------------|----------:|
| modele       |       332 |
| garde_regles |        49 |
| regles       |        10 |

### Phrases dont la décision change par rapport aux règles : 63 (6 corrigées, 48 dégradées)

| texte                                                                               | branche       | regles        | hybride       |   proba_mlp | effet        |
|:------------------------------------------------------------------------------------|:--------------|:--------------|:--------------|------------:|:-------------|
| Mon médecin m'a prescrit un Holter de tension sur 24 heures                         | nouveau_rdv   | nouveau_rdv   | autre         |       0.852 | dégradée     |
| On m'a prescrit une fibroscopie de l'estomac                                        | nouveau_rdv   | nouveau_rdv   | autre         |       0.91  | dégradée     |
| Mon médecin a demandé une échographie de la thyroïde                                | nouveau_rdv   | nouveau_rdv   | autre         |       0.898 | dégradée     |
| Je voudrais consulter pour mes migraines                                            | nouveau_rdv   | nouveau_rdv   | autre         |       0.534 | dégradée     |
| On m'a prescrit une spirométrie                                                     | nouveau_rdv   | nouveau_rdv   | autre         |       0.62  | dégradée     |
| Je pars à la Omra le mois prochain, il me faut les vaccins                          | nouveau_rdv   | nouveau_rdv   | info_generale |       0.491 | dégradée     |
| C'est pour la thyroïde                                                              | nouveau_rdv   | nouveau_rdv   | autre         |       0.759 | dégradée     |
| C'est pour mon fils de 8 ans, il a de la fièvre, le pédiatre ou le généraliste      | nouveau_rdv   | nouveau_rdv   | autre         |       0.704 | dégradée     |
| J'ai mal aux articulations, rhumato ou orthopédiste ?                               | nouveau_rdv   | nouveau_rdv   | autre         |       0.886 | dégradée     |
| Pour les lunettes, c'est une consultation ou juste la mesure de la vue ?            | nouveau_rdv   | nouveau_rdv   | info_generale |       0.628 | dégradée     |
| J'ai des maux de tête et des vertiges, qui dois-je consulter ?                      | nouveau_rdv   | nouveau_rdv   | autre         |       0.966 | dégradée     |
| Mon fils a de la fièvre depuis hier soir                                            | nouveau_rdv   | nouveau_rdv   | autre         |       0.992 | dégradée     |
| J'ai mal au dos quand je me lève le matin                                           | nouveau_rdv   | nouveau_rdv   | autre         |       0.797 | dégradée     |
| J'ai des brûlures quand je vais aux toilettes                                       | nouveau_rdv   | nouveau_rdv   | autre         |       0.815 | dégradée     |
| J'ai mal à la gorge et un peu de fièvre                                             | nouveau_rdv   | nouveau_rdv   | autre         |       0.983 | dégradée     |
| Je dors mal et je suis stressée, quel docteur ?                                     | nouveau_rdv   | nouveau_rdv   | autre         |       0.751 | dégradée     |
| J'ai mal au genou depuis que je cours                                               | nouveau_rdv   | nouveau_rdv   | autre         |       0.782 | dégradée     |
| n7eb nbadel el maw3ed mte3i                                                         | rdv_existant  | rdv_existant  | nouveau_rdv   |       0.955 | dégradée     |
| n7eb nlghi el maw3ed                                                                | rdv_existant  | rdv_existant  | nouveau_rdv   |       0.954 | dégradée     |
| Je voudrais avancer mon rendez-vous chez la gynéco                                  | rdv_existant  | rdv_existant  | nouveau_rdv   |       0.629 | dégradée     |
| Il faut reporter l'IRM de ma mère à la semaine prochaine                            | rdv_existant  | rdv_existant  | nouveau_rdv   |       0.804 | dégradée     |
| Mon fils est malade, on ne pourra pas venir au vaccin demain                        | rdv_existant  | rdv_existant  | autre         |       0.477 | dégradée     |
| 3andi maw3ed ghodwa, n7eb n2a5rou                                                   | rdv_existant  | rdv_existant  | nouveau_rdv   |       0.962 | dégradée     |
| Win jaya el clinique ?                                                              | info_generale | info_generale | autre         |       0.687 | dégradée     |
| Je dois être à jeun pour la prise de sang ?                                         | info_generale | info_generale | autre         |       0.688 | dégradée     |
| Qui est le médecin de garde ce soir ?                                               | info_generale | info_generale | autre         |       0.476 | dégradée     |
| Ça fait trois fois que je répète la même chose                                      | autre         | inconnue      | autre         |       0.66  | corrigée     |
| Non non non, ce n'est pas ce que j'ai demandé !                                     | autre         | inconnue      | autre         |       0.601 | corrigée     |
| J'en ai marre d'attendre, ça fait dix minutes                                       | autre         | inconnue      | rdv_existant  |       0.981 | autre erreur |
| Vous m'avez encore mal compris, c'est le dentiste                                   | nouveau_rdv   | nouveau_rdv   | rdv_existant  |       0.709 | dégradée     |
| ma fhemtnich, 3awedtlek barcha marat                                                | autre         | inconnue      | nouveau_rdv   |       0.908 | autre erreur |
| ya3ti 3asba, a3tini 7ad yfhem                                                       | autre         | inconnue      | nouveau_rdv   |       0.959 | autre erreur |
| Arrêtez de me poser des questions et donnez-moi un rendez-vous !                    | autre         | nouveau_rdv   | rdv_existant  |       0.945 | autre erreur |
| Je raccroche, vous êtes inutile                                                     | autre         | inconnue      | nouveau_rdv   |       0.508 | autre erreur |
| Encore une fois ? J'ai déjà donné mon nom !                                         | autre         | inconnue      | autre         |       0.58  | corrigée     |
| Pourquoi vous me proposez la gynéco, je suis un homme !                             | autre         | nouveau_rdv   | autre         |       0.706 | corrigée     |
| Laissez tomber, ça ne sert à rien                                                   | autre         | inconnue      | autre         |       0.683 | corrigée     |
| Vous me faites perdre mon temps                                                     | autre         | inconnue      | rdv_existant  |       0.809 | autre erreur |
| Je vous ai dit MARDI pas jeudi                                                      | autre         | nouveau_rdv   | rdv_existant  |       0.994 | autre erreur |
| C'est la troisième fois que j'appelle aujourd'hui !                                 | autre         | nouveau_rdv   | rdv_existant  |       0.792 | autre erreur |
| Bon ça suffit, je vais aller dans une autre clinique                                | autre         | inconnue      | nouveau_rdv   |       0.672 | autre erreur |
| On m'a conseillé de faire contrôle                                                  | nouveau_rdv   | nouveau_rdv   | autre         |       0.745 | dégradée     |
| C'est possible de prendre rendez-vous pour certificat sport cette semaine ?         | nouveau_rdv   | nouveau_rdv   | info_generale |       0.523 | dégradée     |
| Bonjour, c'est pour téléconsultation s'il vous plaît                                | nouveau_rdv   | info_generale | nouveau_rdv   |       0.582 | corrigée     |
| Est-ce que je peux avoir un créneau pour vaccin anti-grippe ?                       | nouveau_rdv   | nouveau_rdv   | autre         |       0.896 | dégradée     |
| C'est possible de prendre rendez-vous pour revoir le pédiatre cette semaine ?       | nouveau_rdv   | nouveau_rdv   | rdv_existant  |       0.899 | dégradée     |
| Est-ce que je peux avoir un créneau pour allergie alimentaire ?                     | nouveau_rdv   | nouveau_rdv   | autre         |       0.959 | dégradée     |
| On m'a conseillé de faire pilule                                                    | nouveau_rdv   | nouveau_rdv   | autre         |       0.737 | dégradée     |
| J'aurais besoin d'un rendez-vous, post-partum                                       | nouveau_rdv   | nouveau_rdv   | rdv_existant  |       0.502 | dégradée     |
| Est-ce que je peux avoir un créneau pour vélo cardio ?                              | nouveau_rdv   | nouveau_rdv   | info_generale |       0.946 | dégradée     |
| C'est possible de prendre rendez-vous pour contrôle après opération cette semaine ? | nouveau_rdv   | nouveau_rdv   | rdv_existant  |       0.722 | dégradée     |
| Est-ce que je peux avoir un créneau pour endocrino ?                                | nouveau_rdv   | nouveau_rdv   | autre         |       0.909 | dégradée     |
| Est-ce que je peux avoir un créneau pour écho thyroïde ?                            | nouveau_rdv   | nouveau_rdv   | autre         |       0.919 | dégradée     |
| C'est possible de prendre rendez-vous pour perdre du poids cette semaine ?          | nouveau_rdv   | nouveau_rdv   | rdv_existant  |       0.475 | dégradée     |
| On m'a conseillé de faire migraine                                                  | nouveau_rdv   | nouveau_rdv   | autre         |       0.961 | dégradée     |
| Est-ce que je peux avoir un créneau pour crises ?                                   | nouveau_rdv   | nouveau_rdv   | autre         |       0.843 | dégradée     |
| Je voudrais un rendez-vous pour enregistrement sommeil                              | nouveau_rdv   | nouveau_rdv   | rdv_existant  |       0.603 | dégradée     |
| On m'a conseillé de faire tests allergie                                            | nouveau_rdv   | nouveau_rdv   | autre         |       0.609 | dégradée     |
| C'est possible de prendre rendez-vous pour débitmétrie cette semaine ?              | nouveau_rdv   | nouveau_rdv   | rdv_existant  |       0.465 | dégradée     |
| Je voudrais un rendez-vous pour dévitalisation                                      | nouveau_rdv   | nouveau_rdv   | rdv_existant  |       0.752 | dégradée     |
| C'est possible de prendre rendez-vous pour radio dents cette semaine ?              | nouveau_rdv   | nouveau_rdv   | rdv_existant  |       0.554 | dégradée     |
| On m'a conseillé de faire prise de sang à domicile                                  | nouveau_rdv   | nouveau_rdv   | autre         |       0.702 | dégradée     |
| Bonjour, c'est pour thérapie s'il vous plaît                                        | nouveau_rdv   | nouveau_rdv   | autre         |       0.553 | dégradée     |

Figures : `intentions_courbes.png`. Erreurs et changements : `intentions_erreurs.csv`.
