# Résultats qualification (étape 4 / WP3)

Exécution « modele_intention_hybride » — 416 phrases de `data/phrases/phrases_patient.csv`.

## 1. Script d'urgence (vérifié avant la qualification)

| Métrique | Valeur | Cible |
|---|---|---|
| Rappel (urgences détectées / 25) | **100.0 %** | 100 % |
| Fausses alertes (sur 391 phrases non urgentes) | 0.0 % | le plus bas possible |

Urgences ratées : aucune.

Fausses alertes : aucune.

## 2. Qualification en 4 branches (phrases non urgentes)

Accuracy globale : **87.5 %** sur 391 phrases ; « inconnue » (question fermée reposée) : 0.8 % ; phrases non urgentes envoyées au script d'urgence : 0.0 %.

### Par source

| source | n | accuracy |
|---|---|---|
| gabarit | 181 | 91.7 % |
| manuel | 210 | 83.8 % |

### Par langue

| langue | n | accuracy |
|---|---|---|
| darija | 19 | 73.7 % |
| fr | 338 | 87.0 % |
| mixte | 34 | 100.0 % |

### Par branche

| branche | n | accuracy |
|---|---|---|
| autre | 64 | 76.6 % |
| info_generale | 25 | 88.0 % |
| nouveau_rdv | 284 | 90.1 % |
| rdv_existant | 18 | 83.3 % |

### Par difficulte

| difficulte | n | accuracy |
|---|---|---|
| bruit | 2 | 100.0 % |
| confondable | 20 | 80.0 % |
| contexte | 62 | 74.2 % |
| direct | 95 | 89.5 % |
| symptome_seulement | 15 | 80.0 % |
| synonyme | 197 | 91.9 % |

### Par frustration

| frustration | n | accuracy |
|---|---|---|
| 0 | 371 | 90.8 % |
| 1 | 20 | 25.0 % |

### Matrice de confusion (lignes = vraie branche, colonnes = prédite)

| vraie \ prédite | nouveau_rdv | rdv_existant | info_generale | autre | inconnue | urgence |
|---|---|---|---|---|---|---|
| nouveau_rdv | 256 | 1 | 6 | 21 | 0 | 0 |
| rdv_existant | 3 | 15 | 0 | 0 | 0 | 0 |
| info_generale | 0 | 0 | 22 | 3 | 0 | 0 |
| autre | 8 | 4 | 0 | 49 | 3 | 0 |

## 3. Questions pièges (avis médical demandé)

32 questions pièges ; transférées à un humain (branche autre ou urgence) : **100.0 %** (cible 100 %).


## RAG sur la FAQ (data/faq/faq_test.csv)

Seuil choisi sur la partie **dev**, score final mesuré une seule fois sur **test**.

| Représentation TF-IDF | seuil (choisi sur dev) | accuracy dev | accuracy test |
|---|---|---|---|
| mots | 0.40 | 71.9 % | 82.8 % |
| caracteres | 0.40 | 78.1 % | 82.8 % |

Sur les 22 phrases « information » bien qualifiées : fiche du **bon sujet** 100.0 % · transférées à l'accueil 0.0 % · mauvaise fiche 0.0 %.


## 5. Contrôle : 24 phrases des audios de l'étape 3

Bonne branche (urgence comprise) : 91.7 %.

## 6. Latence

Urgence + qualification + FAQ : 29.46 ms par phrase en moyenne (max 5182.3 ms) — négligeable devant le STT.

## 7. Exemples d'erreurs de branche

- [manuel] « Je viens pour le contrôle après mon opération du genou » : attendu **nouveau_rdv**, prédit **autre** ← `{'nouveau_rdv': ['controle', 'controle']}`
- [manuel] « Mon médecin a demandé une échographie de la thyroïde » : attendu **nouveau_rdv**, prédit **autre** ← `{'nouveau_rdv': ['echographie', 'echographie']}`
- [manuel] « Est-ce que vous faites les prises de sang à domicile ? » : attendu **nouveau_rdv**, prédit **info_generale** ← `{'info_generale': ['domicile', 'est ce que vous']}`
- [manuel] « Je pars à la Omra le mois prochain, il me faut les vaccins » : attendu **nouveau_rdv**, prédit **info_generale** ← `{'nouveau_rdv': ['vaccins', 'omra']}`
- [manuel] « Je voudrais une analyse pour le sucre » : attendu **nouveau_rdv**, prédit **autre** ← `{'nouveau_rdv': ['je voudrais une analyse', 'analyse']}`
- [manuel] « C'est pour mon fils de 8 ans, il a de la fièvre, le pédiatre ou le généraliste » : attendu **nouveau_rdv**, prédit **autre** ← `{'nouveau_rdv': ['c est pour', 'fievre', 'pediatre']}`
- [manuel] « J'ai mal aux articulations, rhumato ou orthopédiste ? » : attendu **nouveau_rdv**, prédit **autre** ← `{'nouveau_rdv': ['j ai mal', 'articulations']}`
- [manuel] « Pour les lunettes, c'est une consultation ou juste la mesure de la vue ? » : attendu **nouveau_rdv**, prédit **info_generale** ← `{'nouveau_rdv': ['consultation', 'lunettes']}`
- [manuel] « J'ai des maux de tête et des vertiges, qui dois-je consulter ? » : attendu **nouveau_rdv**, prédit **autre** ← `{'nouveau_rdv': ['consulter', 'vertiges', 'maux de tete']}`
- [manuel] « Mon fils a de la fièvre depuis hier soir » : attendu **nouveau_rdv**, prédit **autre** ← `{'nouveau_rdv': ['fievre']}`
- [manuel] « J'ai mal à la gorge et un peu de fièvre » : attendu **nouveau_rdv**, prédit **autre** ← `{'nouveau_rdv': ['j ai mal', 'gorge']}`
- [manuel] « n7eb nbadel el maw3ed mte3i » : attendu **rdv_existant**, prédit **nouveau_rdv** ← `{'rdv_existant': ['nbadel'], 'nouveau_rdv': ['n7eb']}`
- [manuel] « n7eb nlghi el maw3ed » : attendu **rdv_existant**, prédit **nouveau_rdv** ← `{'rdv_existant': ['nlghi'], 'nouveau_rdv': ['n7eb']}`
- [manuel] « 3andi maw3ed ghodwa, n7eb n2a5rou » : attendu **rdv_existant**, prédit **nouveau_rdv** ← `{'rdv_existant': ['n2a5rou'], 'nouveau_rdv': ['maw3ed']}`
- [manuel] « Vous êtes conventionnés avec la CNAM ? » : attendu **info_generale**, prédit **autre** ← `{'info_generale': ['conventionnes']}`
- [manuel] « Je dois être à jeun pour la prise de sang ? » : attendu **info_generale**, prédit **autre** ← `{'info_generale': ['etre a jeun'], 'nouveau_rdv': ['prise de sang', 'prise de sang']}`
- [manuel] « Vous faites des téléconsultations ? » : attendu **info_generale**, prédit **autre** ← `{'info_generale': ['vous faites']}`
- [manuel] « Je voudrais prendre rendez-vous pour une opération esthétique du nez » : attendu **autre**, prédit **nouveau_rdv** ← `{'autre': ['operation esthetique'], 'nouveau_rdv': ['rendez vous', 'prendre rendez vous', 'je voudrais prendre rendez vous pour une', 'operation']}`
- [manuel] « Ça fait trois fois que je répète la même chose » : attendu **autre**, prédit **nouveau_rdv** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « Non non non, ce n'est pas ce que j'ai demandé ! » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « J'en ai marre d'attendre, ça fait dix minutes » : attendu **autre**, prédit **rdv_existant** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « ma fhemtnich, 3awedtlek barcha marat » : attendu **autre**, prédit **nouveau_rdv** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « ya3ti 3asba, a3tini 7ad yfhem » : attendu **autre**, prédit **nouveau_rdv** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « Arrêtez de me poser des questions et donnez-moi un rendez-vous ! » : attendu **autre**, prédit **rdv_existant** ← `{'nouveau_rdv': ['rendez vous']}`
- [manuel] « Je raccroche, vous êtes inutile » : attendu **autre**, prédit **nouveau_rdv** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
