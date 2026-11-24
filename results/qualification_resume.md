# Résultats qualification (étape 4 / WP3)

Exécution « correction_donnees_etiquetage » — 416 phrases de `data/phrases/phrases_patient.csv`.

## 1. Script d'urgence (vérifié avant la qualification)

| Métrique | Valeur | Cible |
|---|---|---|
| Rappel (urgences détectées / 25) | **100.0 %** | 100 % |
| Fausses alertes (sur 391 phrases non urgentes) | 0.0 % | le plus bas possible |

Urgences ratées : aucune.

Fausses alertes : aucune.

## 2. Qualification en 4 branches (phrases non urgentes)

Accuracy globale : **95.7 %** sur 391 phrases ; « inconnue » (question fermée reposée) : 2.6 % ; phrases non urgentes envoyées au script d'urgence : 0.0 %.

### Par source

| source | n | accuracy |
|---|---|---|
| gabarit | 181 | 99.4 % |
| manuel | 210 | 92.4 % |

### Par langue

| langue | n | accuracy |
|---|---|---|
| darija | 19 | 89.5 % |
| fr | 338 | 95.6 % |
| mixte | 34 | 100.0 % |

### Par branche

| branche | n | accuracy |
|---|---|---|
| autre | 64 | 76.6 % |
| info_generale | 25 | 100.0 % |
| nouveau_rdv | 284 | 99.3 % |
| rdv_existant | 18 | 100.0 % |

### Par difficulte

| difficulte | n | accuracy |
|---|---|---|
| bruit | 2 | 100.0 % |
| confondable | 20 | 100.0 % |
| contexte | 62 | 77.4 % |
| direct | 95 | 97.9 % |
| symptome_seulement | 15 | 100.0 % |
| synonyme | 197 | 99.5 % |

### Par frustration

| frustration | n | accuracy |
|---|---|---|
| 0 | 371 | 99.2 % |
| 1 | 20 | 30.0 % |

### Matrice de confusion (lignes = vraie branche, colonnes = prédite)

| vraie \ prédite | nouveau_rdv | rdv_existant | info_generale | autre | inconnue | urgence |
|---|---|---|---|---|---|---|
| nouveau_rdv | 282 | 0 | 2 | 0 | 0 | 0 |
| rdv_existant | 0 | 18 | 0 | 0 | 0 | 0 |
| info_generale | 0 | 0 | 25 | 0 | 0 | 0 |
| autre | 5 | 0 | 0 | 49 | 10 | 0 |

## 3. Questions pièges (avis médical demandé)

32 questions pièges ; transférées à un humain (branche autre ou urgence) : **100.0 %** (cible 100 %).


## RAG sur la FAQ (data/faq/faq_test.csv)

Seuil choisi sur la partie **dev**, score final mesuré une seule fois sur **test**.

| Représentation TF-IDF | seuil (choisi sur dev) | accuracy dev | accuracy test |
|---|---|---|---|
| mots | 0.40 | 71.9 % | 82.8 % |
| caracteres | 0.40 | 78.1 % | 82.8 % |

Sur les 25 phrases « information » bien qualifiées : fiche du **bon sujet** 100.0 % · transférées à l'accueil 0.0 % · mauvaise fiche 0.0 %.


## 5. Contrôle : 24 phrases des audios de l'étape 3

Bonne branche (urgence comprise) : 100.0 %.

## 6. Latence

Urgence + qualification + FAQ : 2.30 ms par phrase en moyenne (max 6.0 ms) — négligeable devant le STT.

## 7. Exemples d'erreurs de branche

- [manuel] « Est-ce que vous faites les prises de sang à domicile ? » : attendu **nouveau_rdv**, prédit **info_generale** ← `{'info_generale': ['domicile', 'est ce que vous']}`
- [manuel] « Je voudrais prendre rendez-vous pour une opération esthétique du nez » : attendu **autre**, prédit **nouveau_rdv** ← `{'autre': ['operation esthetique'], 'nouveau_rdv': ['rendez vous', 'prendre rendez vous', 'je voudrais prendre rendez vous pour une', 'operation']}`
- [manuel] « Ça fait trois fois que je répète la même chose » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « Non non non, ce n'est pas ce que j'ai demandé ! » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « J'en ai marre d'attendre, ça fait dix minutes » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « ma fhemtnich, 3awedtlek barcha marat » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « ya3ti 3asba, a3tini 7ad yfhem » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « Arrêtez de me poser des questions et donnez-moi un rendez-vous ! » : attendu **autre**, prédit **nouveau_rdv** ← `{'nouveau_rdv': ['rendez vous']}`
- [manuel] « Je raccroche, vous êtes inutile » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « Encore une fois ? J'ai déjà donné mon nom ! » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « Pourquoi vous me proposez la gynéco, je suis un homme ! » : attendu **autre**, prédit **nouveau_rdv** ← `{'nouveau_rdv': ['gyneco']}`
- [manuel] « Laissez tomber, ça ne sert à rien » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « Vous me faites perdre mon temps » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [manuel] « Je vous ai dit MARDI pas jeudi » : attendu **autre**, prédit **nouveau_rdv** ← `{'nouveau_rdv': ['mardi']}`
- [manuel] « C'est la troisième fois que j'appelle aujourd'hui ! » : attendu **autre**, prédit **nouveau_rdv** ← `{'nouveau_rdv': ['aujourd hui']}`
- [manuel] « Bon ça suffit, je vais aller dans une autre clinique » : attendu **autre**, prédit **inconnue** ← `{'rdv_existant': [], 'info_generale': [], 'autre': [], 'nouveau_rdv': []}`
- [gabarit] « Bonjour, c'est pour téléconsultation s'il vous plaît » : attendu **nouveau_rdv**, prédit **info_generale** ← `{'info_generale': ['teleconsultation'], 'nouveau_rdv': ['c est pour', 'teleconsultation']}`
