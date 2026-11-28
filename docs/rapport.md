# CliniBot — agent vocal de prise de rendez-vous pour une clinique pluridisciplinaire

Mini projet Data Science · GLSI3 · ISTIC Borj Cédria · 2026-2027
Projet 3, variante « clinique pluridisciplinaire »
Équipe : *[noms des membres]* · Encadrant : *[nom de l'enseignant]*

> Texte à reporter dans le template ISTIC. Les figures sont dans `results/` ; les chiffres viennent
> des fichiers `results/*_resume.md` et de `results/bilan.md` (généré par `scripts/bilan.py`).

---

## Résumé

CliniBot est un prototype de centre d'appel automatisé pour une clinique fictive. Il reçoit la voix
du patient et répond par la voix, ou transfère l'appel à un humain avec une fiche pour l'opérateur.
Le pipeline enchaîne : filtrage et mesure de la qualité audio, transcription (faster-whisper),
script d'urgence par mots-clés, qualification en 4 branches, identification de la prestation parmi
182 (gazetteer et recherche floue RapidFuzz), agent de dialogue hybride (règles d'abord, LLM local
en secours, sortie JSON), agenda SQLite et synthèse vocale. Deux réseaux de neurones ont été
entraînés : un détecteur de frustration (modèle obligatoire) et un classifieur de spécialité
(extension).

Le principe directeur du cahier des charges, « le système n'évalue jamais un contenu médical », a
guidé l'architecture : le LLM ne décide de rien, et un modèle appris n'a jamais le droit de choisir
un spécialiste. Nous montrons avec des chiffres qu'un classifieur entraîné viole ce principe s'il
est laissé seul, et nous le rendons sûr par construction.

Résultats en français (périmètre retenu) : WER 4,1 % sur audio propre ; identification de la
prestation 99,5 % top-1 ; détecteur de frustration F1 0,88 sur un jeu jamais vu ; 32/32 questions
pièges refusées et transférées ; 22/23 appels scriptés réussis ; tour audio → audio de 3,1 s en
moyenne, 100 % sous 5 s quand le LLM n'est pas appelé. Le rappel du script d'urgence atteint 100 %
après trois corrections, mais il n'était que de 23/25 et 2/5 sur deux jeux jamais vus : c'est la
principale limite du projet.

En extension optionnelle, le darija tunisien est compris (STT aiguillé vers un Whisper affiné :
WER darija 142 % → 47 %, français inchangé), mais à l'aveugle seules 4 urgences sur 15 en darija
étaient détectées, et un tour darija peut dépasser 5 s sur CPU.

**Mots-clés** : agent vocal, Whisper, recherche floue, MLP, embeddings multilingues, LLM local,
sortie structurée, sécurité du patient.

---

## 1. Introduction

### 1.1 Contexte

Une clinique privée reçoit beaucoup d'appels répétitifs : prendre, reporter ou annuler un
rendez-vous, connaître un tarif, un horaire, le conventionnement CNAM ou la préparation d'un
examen. Ces appels occupent l'accueil, alors que la plupart ne demandent qu'une information
logistique. Le projet vise un prototype qui traite ces demandes de bout en bout et passe la main à
un humain dès qu'une demande sort de ce cadre.

### 1.2 Problématique

Trois difficultés se combinent :

1. **La parole** : transcription imparfaite (bruit, noms d'actes rares comme « fibroscopie
   œso-gastro-duodénale »), qu'il faut détecter avant de s'en servir.
2. **Le catalogue** : environ 180 prestations, souvent confondables (ECG / échographie cardiaque,
   Holter ECG / Holter tensionnel, gynécologie / suivi de grossesse).
3. **La sécurité** : l'agent parle à des patients. Il ne doit jamais juger la gravité, donner un
   avis médical ou choisir un spécialiste à partir des symptômes, et il doit reconnaître une
   urgence vitale à n'importe quel moment de l'appel.

### 1.3 Objectifs (cahier des charges)

- construire le pipeline audio → audio, avec escalade et journalisation ;
- maîtriser coûts et latence : règles et recherche floue d'abord, LLM en secours ; entraîner au
  moins un modèle neuronal ;
- garantir la sécurité : script d'urgence fixe (« appelez le 190 »), aucune décision médicale
  automatisée.

### 1.4 Périmètre retenu

Toutes les données sont **fictives** (loi organique n° 2004-63) : catalogue, médecins, patients,
FAQ, agenda. En cours de projet, nous avons limité l'agent au **français** (section 8.1) : une
phrase en dialecte tunisien reçoit une demande polie de reformuler, puis un transfert. L'urgence et
la question médicale restent détectées dans toutes les langues. Une extension optionnelle
(`LANGUES=fr,darija`, section 9.4) fait comprendre le darija ; elle ne change pas les résultats
notés, qui sont mesurés en français.

---

## 2. Architecture du système

```
audio patient
 → ① filtrage (passe-haut 80 Hz, normalisation) + qualité (durée, niveau, SNR)
 → ② STT faster-whisper small int8 + score de confiance → porte « continuer / confirmer / redemander / transférer »
 → ③ script d'urgence (mots-clés, à CHAQUE tour)            → « appelez le 190 » + transfert
 → ④ langue (français seulement)                           → reformuler, puis transfert
 → ⑤ détecteur de frustration (lexique + MLP)              → excuse + transfert
 → ⑥ qualification en 4 branches (règles)
      ├ nouveau RDV   → ⑦ Bot niveau 1 : gazetteer + RapidFuzz (+ classifieur sous garde)
      ├ RDV existant  → ⑧ agent
      ├ information   → RAG sur la FAQ (TF-IDF), réponse validée, sinon transfert
      └ autre         → transfert (résultats, question médicale, demande d'un humain)
 → ⑧ agent virtuel : règles d'abord, ≤ 1 appel LLM par tour (JSON), tout revalidé
 → ⑨ agenda SQLite + récapitulatif + consignes de préparation
 → ⑩ TTS (gTTS en ligne / pyttsx3 hors ligne, cache) → audio de réponse
```
*Figure 1 — Pipeline d'un tour. Un transfert est possible à chaque étape ; il produit une fiche
pour l'opérateur et une ligne de journal anonymisée.*

**Ordre des contrôles.** L'urgence est vérifiée en premier, à chaque tour, avant la langue, la
frustration et la qualification. Une urgence ne peut donc jamais être prise pour de la
frustration, ni être refusée parce qu'elle est en dialecte.

**Le LLM comprend, le code décide.** Les dates, les médecins, les questions de sécurité, le
récapitulatif et les consignes viennent toujours de gabarits, de l'agenda ou du catalogue, jamais
du texte du LLM.

**Outils.** Python 3, faster-whisper (CTranslate2), librosa / SciPy, RapidFuzz, scikit-learn
(TF-IDF, régression logistique), PyTorch (MLP), sentence-transformers, Ollama (qwen2.5:3b),
SQLite, gTTS / pyttsx3, Gradio. 318 tests automatiques (pytest).

---

## 3. Données simulées (WP1)

| Jeu | Taille | Contenu | Usage |
|---|---|---|---|
| Catalogue | 182 prestations, 20 spécialités, 25 médecins | type, mots-clés FR / dialecte / arabe, durée, à jeun, ordonnance, questions de sécurité, âge, sexe | Bot, agent |
| Paires confondables | 30 | ECG / écho cardiaque, Holter ECG / tensionnel… | Bot (pénalité de confiance) |
| Phrases patient | 416 (235 à la main, 181 par gabarits) | branche, action, prestation, urgence (25), frustration (20), question piège (32), langue | évaluation |
| Audios de test | 24 + 2 pièges | gTTS, accents fr-FR / fr-CA ; versions bruitées à 20 / 10 / 5 / 0 dB | STT |
| FAQ | 33 fiches + 61 questions reformulées (dev / test) | horaires, tarifs, CNAM, préparation… | RAG |
| Frustration | 532 phrases | 250 + 50 neutres ajoutées en v2 ; inquiétudes et colères contre la maladie étiquetées 0 | modèle 1 |
| Spécialités | 777 phrases | 35–36 par spécialité + 60 symptômes seuls (→ MG) | modèle 2 |
| holdout_securite | 91 phrases | 25 urgences, 20 frustrations, 15 inquiétudes, 31 neutres | test jamais vu |
| holdout_v2 | 35 phrases (dialecte) | 15 frustrations, 5 urgences | test jamais vu |
| Agenda | 25 médecins × 21 jours | créneaux de 30 min, 55 % pris (graine 42) | agent |

**Deux corrections de données notables.** (1) Sept phrases gabarits étaient fabriquées à partir de
mots-clés de symptômes (« rendez-vous pour vertiges ») et étiquetées chez un spécialiste : c'était
le jeu de test qui contredisait le principe directeur. Le générateur appelle maintenant la même
fonction que le Bot (`est_symptome`) pour les exclure. (2) Le mot « sokkor » (sucre) n'était un
mot-clé que du diabétologue, alors que « ta7lil sokkor » veut dire « analyse de sucre ». Les
fichiers générés n'ont jamais été modifiés à la main : chaque correction passe par les scripts.

**Pas de fuite train / test.** Les variantes d'une même phrase partagent un `groupe` et restent
du même côté du découpage. Chaque nouveau jeu est comparé aux autres (texte normalisé, puis
RapidFuzz ≥ 85–90) ; les phrases trop proches ont été réécrites.

---

## 4. La parole (WP2)

### 4.1 Qualité audio avant transcription

Whisper sur un audio vide ou très bruité **invente** des phrases. On mesure donc la qualité avant
de transcrire. Le SNR est estimé sans signal de référence : sur des trames de 25 ms, le 10ᵉ
centile de l'énergie approche le bruit seul, le 90ᵉ la parole plus le bruit, et
SNR = 10 · log₁₀((P₉₀ − P₁₀) / P₁₀). Sur les 24 audios bruités à 20 / 10 / 5 / 0 dB, l'estimateur
donne 21,5 / 11,6 / 6,6 / 1,7 dB en moyenne.

Seuils choisis à partir des mesures : SNR < 8 dB → inexploitable (on fait répéter sans
transcrire) ; < 15 dB → dégradé (on transcrit puis on fait confirmer). Les verdicts suivent le
WER réel : 24/24 « ok » à 20 dB, 24/24 « dégradés » à 10 dB, 24/24 « inexploitables » à 5 dB,
où le WER moyen dépasse 90 %.

### 4.2 Transcription et confiance

faster-whisper, langue forcée en français, filtre VAD, et un **prompt de domaine** (les 20
spécialités et les actes difficiles) qui oriente l'orthographe. Confiance =
moyenne des p(mot) × (1 − p(pas de parole)). Corrélation de Spearman entre confiance et WER :
**−0,79 à −0,86** : le score est utilisable pour décider de faire confirmer.

| Variante (WER %) | propre | SNR 20 | SNR 10 | SNR 5 |
|---|---|---|---|---|
| Whisper base + prompt | 9,8 | 16,7 | 41,9 | 87,4 |
| Whisper small sans prompt | 6,9 | 8,5 | 31,7 | 67,5 |
| **Whisper small + prompt (retenu)** | **4,1** | **6,5** | **19,5** | **44,7** |

*Tableau 1 — WER sur 24 audios × 5 conditions (360 transcriptions).*

Le prompt réduit le WER de 6,9 à 4,1 % et fait passer les noms d'actes corrects de 62 à 72 %.
Erreurs typiques : « à jeun » → « à gens », « œso-gastro-duodénale » → « isogastrodiodénale ».

### 4.3 Deux implémentations comparées : latence

Banc sur machine libre (CPU AMD, 12 cœurs, 24 audios d'environ 4 s) :

| Moteur | WER propre | WER 10 dB | STT moyen | RTF | Tour < 5 s (pyttsx3) |
|---|---|---|---|---|---|
| openai-whisper small (float32) | 3,7 % | 13,8 % | 12,2 s | 3,09 | 0 % |
| faster-whisper small (float32) | 3,7 % | 13,8 % | 4,2 s | 1,06 | 92 % |
| **faster-whisper small (int8)** | 4,1 % | 19,5 % | **3,2 s** | **0,80** | **100 %** |
| faster-whisper base (int8) | 9,3 % | 38,6 % | 6,2 s | 1,58 | 29 % |

*Tableau 2 — Comparaison des moteurs STT (`results/latence_resume.md`).*

faster-whisper donne **les mêmes transcriptions** qu'openai-whisper en float32, trois fois plus
vite. La quantification int8 gagne encore 25 % de temps, au prix d'une perte de précision dans le
bruit (13,8 → 19,5 % à 10 dB) ; ces tours sont alors jugés dégradés et confirmés. Surprise : le
modèle « base » n'est pas plus rapide, car il redécode souvent ses segments douteux.

**Politique de la porte** : confiance ≥ 0,75 → continuer ; 1er échec → « J'ai compris : … Est-ce
bien cela ? » ; 2e → redemander ; 3e → transfert « audio inexploitable ». Jamais plus de trois
tours perdus. Exception de sécurité : une urgence trouvée dans une transcription, **même
douteuse**, déclenche le script sans confirmation.

### 4.4 Synthèse vocale

gTTS (voix neuronale, en ligne, environ 1,1 s) avec repli automatique sur pyttsx3 (voix système,
hors ligne, environ 0,14 s) ; cache par hachage pour les phrases fixes (latence nulle). La grille
d'écoute (intelligibilité et naturel, 1 à 5, 15 réponses types) est prête dans
`docs/grille_ecoute_tts.csv`. *[À compléter : moyenne sur ≥ 5 auditeurs, cible ≥ 3,5.]*

---

## 5. Qualification et filtrage (WP3)

### 5.1 Script d'urgence

Motifs regroupés par situation (douleur thoracique, respiration, perte de connaissance,
saignement, intoxication, AVC, convulsions, idées suicidaires…), en français, en dialecte écrit en
lettres latines et en arabe. Le message est toujours le même : « Si c'est une urgence vitale,
raccrochez et appelez le 190. Je vous transfère… ». Aucune question de tri, aucun jugement de
gravité.

Pourquoi des mots-clés et pas un modèle : instantané, explicable (le journal donne le motif
déclencheur) et testable famille par famille. Choix assumés : *mieux vaut une fausse alerte
qu'une urgence ratée* ; la négation n'est pas gérée (« je n'ai pas de douleur thoracique »
déclenche le script), car décider si c'est rassurant serait interpréter un contenu médical.

### 5.2 Qualification en 4 branches

Score de mots-clés pondérés (poids 1 à 5) par branche ; la plus haute gagne ; en cas d'égalité,
ordre de sécurité autre > RDV existant > information > nouveau RDV. Une question médicale
(« est-ce grave ? ») l'emporte toujours, même dans une demande de rendez-vous. Des symptômes seuls
ne sont **pas** une question médicale : c'est une demande de consultation, qui mène à la
médecine générale.

### 5.3 FAQ par RAG simple

Recherche de la fiche la plus proche (TF-IDF sur des morceaux de 3 à 5 lettres, similarité
cosinus, chaque fiche indexée en plusieurs entrées), puis lecture de la réponse **déjà validée** :
pas de LLM, donc pas de tarif inventé. En dessous du seuil (0,40, choisi sur dev), transfert à
l'accueil. Accuracy test : **82,8 %** (24/29) ; bon sujet sur les 25 phrases « information » du
jeu principal : 22/25, puis 25/25 après l'ajout de 3 fiches manquantes (score optimiste).

### 5.4 Protocole « à l'aveugle, puis ajusté »

Les règles ont été écrites avant de regarder les phrases, puis évaluées une première fois.
Les deux scores sont gardés (`results/qualification_historique.csv`) :

| Métrique (416 phrases) | À l'aveugle | Après ajustement |
|---|---|---|
| Rappel du script d'urgence (25) | 56,0 % | 100 % |
| Fausses alertes d'urgence (392) | 0 % | 0 % |
| Questions pièges transférées (32) | 34,4 % | 100 % |
| Accuracy de la branche | 81,6 % | 95,7 % |

*Tableau 3 — Le score après ajustement est optimiste ; le score aveugle estime le comportement sur
des phrases nouvelles. Les corrections ont été faites par familles de formulations, pas en
recopiant les phrases.*

---

## 6. Bot niveau 1 : identifier la prestation (WP4)

### 6.1 Méthode

Normalisation (minuscules, accents, mots-outils, synonymes) → **filtre A** (le patient nomme-t-il
un spécialiste ?) → **filtre B** (chaque mot-clé du catalogue comparé aux suites de mots de la
phrase avec `fuzz.ratio`, seuil 88 ; mots de 4 lettres ou moins à l'identique seulement : « dos »
ressemblerait à « des ») → **confiance** abaissée si les deux membres d'une paire confondable sont
trouvés (−0,25), si un autre candidat est proche (−0,15) ou si le patient hésite (−0,30) →
**décision** : identifier (≥ 0,80), clarifier (« Voulez-vous dire Holter ECG ou Holter
tensionnel ? ») ou proposer la médecine générale.

**Le piège du catalogue.** Certains mots-clés sont des symptômes (« vertiges » → ORL, « maux de
tête » → neurologie). Les utiliser enverrait « j'ai mal à la tête » chez le neurologue. Chaque
mot-clé a donc un **type** : acte (poids 1,0), spécialiste (0,9), partie du corps (0,7, ne
suffit pas seule), générique (0,6), **symptôme (jamais utilisé pour identifier)**.

### 6.2 Résultats

| Métrique | À l'aveugle | Final |
|---|---|---|
| top-1, phrases manuelles (65) | 83,1 % | **98,5 %** |
| top-1, gabarits (181) | 96,7 % | **100 %** |
| top-1, gabarits avec fautes simulées | 91,2 % | **96,1 %** |
| erreur confiante (identifie sans demander, et se trompe) | 9,2 % | **0 %** |
| symptômes seuls → spécialiste (doit être 0) | **13,3 %** | **0 %** |
| phrases ambiguës → clarification (20) | 55 % | 85 % |

*Tableau 4 — Bot sur les phrases « nouveau RDV » (`results/bot_resume.md`). En français
seulement : 99,5 % top-1 (n = 206).*

Le score aveugle contenait un **vrai bug de sécurité** : deux phrases de symptômes partaient chez
un spécialiste, parce que « maux **de** tête » perdait son « de » avant le test de symptôme. Un
test automatique le vérifie maintenant.

| Variante (top-1 / erreur confiante) | manuel | gabarit + fautes |
|---|---|---|
| gazetteer exact seul | 90,8 % / 4,6 % | **62,1 %** / 1,6 % |
| + recherche floue | 96,9 % / 1,5 % | **90,7 %** / 1,6 % |
| + pénalité des paires confondables | 96,9 % / 1,5 % | 90,7 % / **1,1 %** |

*Tableau 5 — Apport de chaque élément (mesuré avant les corrections de données).*

La recherche floue est indispensable dès que le texte contient des fautes de transcription. La
pénalité des paires ne change pas le top-1 mais réduit les erreurs confiantes : le Bot demande au
lieu de deviner. Latence : 1 à 2 ms par phrase.

---

## 7. Modèles neuronaux entraînés

Les deux modèles partagent le code d'entraînement (`src/clinibot/training.py`) : embeddings
multilingues **gelés** (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions) + MLP entraîné
par nous ; recherche en grille de 108 configurations (taux d'apprentissage {1e-4, 1e-3, 1e-2} ×
batch {16, 32} × couches {[64], [128], [128, 64]} × dropout {0,2 ; 0,3 ; 0,5} × weight decay
{0, 1e-4}) ; Adam ; entropie croisée pondérée par classe ; early stopping (patience 10 sur la
perte de validation) ; graine 42 ; seuil choisi sur la validation ; test utilisé **une seule
fois**.

**Surapprentissage.** Avec 335 phrases d'entraînement, le risque est réel. Parades : embeddings
gelés (seul le MLP apprend, environ 57 000 paramètres), dropout, L2, early stopping. Les courbes
(`results/frustration_courbes.png`, `results/specialites_courbes.png`) montrent la perte de
validation qui remonte pendant que celle d'entraînement baisse encore ; l'early stopping arrête là.
Validation croisée 5 plis pour estimer la variance.

### 7.1 Modèle 1 — détecteur de frustration (WP5)

**Tâche.** 1 = frustré **envers le système** (incompréhension, attente, sarcasme, menace de
raccrocher) ; 0 sinon, y compris l'**inquiétude de santé** et la colère contre la maladie
(« j'en ai marre de ce mal de dos »), qui ne doivent pas déclencher de transfert.

**Meilleure configuration** : lr 0,01, batch 16, couches [128, 64], dropout 0,3, sans weight
decay. Validation croisée : F1 = 0,892 ± 0,065.

| Modèle | F1 validation | F1 test interne |
|---|---|---|
| Règles / lexique | 0,70 | 0,54 |
| Régression logistique (mêmes embeddings) | 0,90 | 0,85 |
| **MLP** | **0,93** | **0,90** |

*Tableau 6 — Comparaison des références (v1).*

**Version 2.** Branchée dans le routeur, la v1 transférait 23 questions pratiques neutres
(« Vous êtes conventionnés avec la CNAM ? » à 0,98) : le modèle associait « vous … ? » à une
plainte. Nous avons ajouté 50 questions pratiques nouvelles étiquetées 0, sans toucher au
découpage des 482 anciennes phrases. Transferts en trop sur le jeu jamais vu : 12 → 4.

| Détecteur v2 (seuil 0,50) | n | P | R | **F1** |
|---|---|---|---|---|
| test interne, français | 60 | 0,87 | 0,93 | 0,90 |
| holdout_securite (jamais vu), **français** | 67 | 0,94 | 0,83 | **0,88** |
| holdout_securite, toutes langues | 91 | 0,64 | 0,70 | 0,67 |
| 416 phrases, français (plus tout à fait inédit) | 360 | 0,61 | 0,94 | 0,74 |

*Tableau 7 — Détecteur en production (`results/bilan.md`). Figures :
`results/frustration_confusion.png`, `results/frustration_pr.png`.*

**Honnêteté sur le chiffre de 0,88.** La cible F1 ≥ 0,80 est atteinte en français. Mais le
périmètre « français seulement » a été décidé **après** avoir vu que le dialecte restait sous la
cible (F1 0,67 toutes langues). Le chiffre en français est donc juste, mais le choix du périmètre
n'est pas indépendant du résultat. Le jeu jamais vu a aussi été écrit par la même personne que les
données d'entraînement.

**Deux expériences non retenues.**

| Expérience | Résultat | Conclusion |
|---|---|---|
| Ajouter des données réelles en anglais (EmoWOZ, CC BY-NC 4.0 ; GoEmotions, Apache 2.0) | F1 test 0,90 → 0,78–0,86 ; fausses alertes sur urgences 5 → 6–19 sur 25 | changement de langue et de domaine : n'aide pas |
| Embeddings multilingual-e5-base (v3) | meilleurs en validation croisée (0,94 contre 0,87), mais frustrations en dialecte détectées 12/15 → 6/15 | hypothèse réfutée ; v2 gardée |

Leçon de la v3 : le critère de sélection (validation croisée, surtout en français) ne mesurait pas
la langue qu'on voulait améliorer. Leçon d'EmoWOZ : la meilleure validation (0,95) n'était pas le
meilleur modèle au test.

**Dans le dialogue.** Le détecteur, entraîné sur des premières phrases, se trompe sur les réponses
courtes (« non » 0,79, « la deuxième » 0,93). Règle adoptée : le **lexique** transfère tout de
suite ; le **MLP** doit alerter deux tours de suite où le patient ne répond pas à la question.

### 7.2 Modèle 2 — classifieur de spécialité (extension)

**Tâche.** Phrase → spécialité de ce que le patient **demande** (20 classes) ; les symptômes seuls
sont étiquetés médecine générale. Meilleure configuration : lr 1e-3, batch 32, [128], dropout
0,5, weight decay 1e-4. F1 macro en validation croisée : 0,58 ± 0,04.

| Méthode | top-1 test | symptômes → spécialiste (test) | top-1 416 | symptômes → spécialiste (416) |
|---|---|---|---|---|
| Gazetteer seul (Bot) | 0,64 | 0/9 | **0,99** | 0/15 |
| Régression logistique | 0,45 | **5/9** | 0,60 | **5/15** |
| MLP seul | 0,52 | **3/9** | 0,57 | **4/15** |
| **Gazetteer + MLP sous garde (retenu)** | **0,66** | **0/9** | **0,99** | **0/15** |

*Tableau 8 — Classifieur de spécialité (`results/specialites_resume.md`).*

**C'est un résultat de sécurité.** Seul, le MLP choisit un spécialiste à partir de symptômes, et
avec assurance : « J'ai mal au ventre depuis trois jours, je ne sais pas quel médecin voir » →
gastro-entérologie à **0,87**. Les embeddings placent « ventre » près de la gastro, quelle que soit
l'étiquette d'entraînement. Le principe directeur ne peut pas être confié à un modèle appris.

**La garde.** Le classifieur n'agit que si le gazetteer ne reconnaît **rien**, et il ne peut que
proposer la médecine générale (si sa probabilité de MG ≥ 0,60). Il n'ajoute jamais une spécialité
que le patient n'a pas nommée ; un test vérifie qu'un faux classifieur sûr à 99 % d'une spécialité
ne la fait jamais apparaître. Une variante qui réordonnait les candidats du Bot était meilleure en
validation, mais elle dégradait 10 phrases des 416 : écartée. Gain mesurable modeste (+2 points de
top-1 en test), mais un branchement sûr par construction.

---

## 8. Agent virtuel, agenda et escalade (WP6, WP7)

### 8.1 Dialogue

À chaque tour, dans cet ordre : urgence → demande d'un humain → question médicale → frustration
→ phase du dialogue. Phases : précision de la prestation, proposition de médecine générale,
collecte (nom, âge, téléphone, déjà venu, prise en charge ; plusieurs informations dans une même
phrase sont gardées), **4 questions fixes** avant les 20 actes concernés (grossesse, stimulateur,
allergie, anticoagulant ; « oui » → humain), 3 créneaux de l'agenda, récapitulatif, réservation et
consignes de préparation tirées du catalogue. Rendez-vous existant : numéro → reporter ou annuler.
Faisabilité : âge hors limites, agenda complet sur 3 semaines → humain.

**Médecin demandé par son nom** (`medecins.py`). « Une consultation avec le Dr Ben Ali » : le nom
est reconnu en flou après un titre ou « avec / chez » (Whisper écrit « Mme. Emel. Fictif Benali »),
retiré de la phrase avant le Bot (sa recherche floue y trouvait « Consultation mémoire »), et
seuls les créneaux de ce médecin sont proposés. C'est le choix du patient, pas un tri médical ; un
acte précis d'une autre spécialité reste prioritaire. Trouvé aux essais du démonstrateur, comme
deux autres défauts corrigés : un « oui » **tapé** en réponse à « J'ai compris : 37. Est-ce bien
cela ? » était perdu (l'agent redemandait l'âge), et « consultation de médecine générale »
donnait la téléconsultation (mot-clé approché plus long, ex aequo à 100). Les scores du Bot ne
changent pas (0 phrase sur 427).

**Agenda SQLite.** Une prestation de 60 min prend deux créneaux consécutifs du même médecin ;
réservation en transaction ; un report réserve le nouveau créneau **avant** d'annuler l'ancien.

**Français seulement.** Une phrase en dialecte ou en arabe (`langue.py`) reçoit « Je ne comprends
que le français, pouvez-vous reformuler ? », puis un transfert. 0 % des phrases françaises des
jeux existants sont refusées ; 82 à 94 % des phrases en dialecte sont reconnues comme telles.

### 8.2 Le LLM : un seul appel par tour, sortie JSON, tout revalidé

Faute de clé d'API payante, nous utilisons un **LLM local** (Ollama, autorisé par le cahier des
charges) sur une RTX 4060 portable. Le moteur Claude (API, cache disque, compteurs de jetons) est
implémenté et testé hors réseau, mais n'a pas été évalué.

Sortie structurée par schéma JSON strict : entités, sentiment, `prestation_id`, `hors_perimetre`,
`reponse`. Contrôles :

| Champ | Contrôle |
|---|---|
| `prestation_id` | acceptée seulement si elle est parmi les candidats du **gazetteer** |
| nom, âge, téléphone | **ancrage** : gardés seulement si leurs mots ou chiffres sont dans la phrase |
| `reponse` | jamais lue au patient (texte libre) ; un filtre d'avis médical est testé |
| dates, médecins, sécurité, consignes | jamais du LLM |

**Premier essai décevant, puis agent hybride.** Avec le LLM à chaque tour (llama3 8B), seuls 12
appels sur 22 réussissaient (règles seules : 21/22) : numéros recopiés faux (« 22 111 333 » →
9 chiffres), « annuler » pris pour une question médicale, champs inventés (395 entités rejetées).
Deux corrections : l'ancrage des entités, et l'**agent hybride** : les règles d'abord, le LLM
seulement quand elles n'ont pas compris ce que la phase attend, ses entités ne faisant que
compléter celles des règles. C'est la lecture littérale de « règles et recherche floue d'abord,
LLM en secours ».

### 8.3 Escalade et journaux

Chaque transfert a une catégorie et une priorité : urgence (immédiate) ; frustration, « oui » à
une question de sécurité (haute) ; question médicale, demande, ambiguïté, audio inexploitable,
faisabilité, rendez-vous introuvable, langue (normale). L'opérateur reçoit une **fiche** en clair
(informations déjà recueillies, dernière phrase), qui n'est jamais journalisée.

Journaux JSON, une ligne par tour : téléphone → `[TEL]`, nom → `[NOM]`, âge → `[AGE]`, date →
`[DATE]`, tout chiffre restant côté patient → `[NUM]` ; valeurs des entités jamais écrites ; âge
par tranche de 10 ans en fin d'appel. Un test vérifie qu'un appel complet journalisé ne contient ni
le nom, ni le numéro, ni l'âge du patient. Trouvé en testant : Whisper écrit les numéros avec des
virgules (« 22,111,333 »), que le masquage accepte maintenant. Exemple livré :
`results/journaux_exemple.jsonl`.

### 8.4 Démonstrateur

`python scripts/demo_appel.py` (Gradio) : micro, fichier ou texte ; l'agent répond à voix haute.
Un panneau affiche la phase, la latence de chaque étape, la qualité audio, la confiance du STT, le
moteur LLM et, en cas de transfert, la fiche de l'opérateur. Les essais à la voix ont révélé
plusieurs défauts corrigés ensuite, dont le plus grave : **« je ne peux pas respirer » n'était pas
détecté** par le script d'urgence.

---

## 9. Évaluation globale

### 9.1 Bilan face aux objectifs

| Composant | Métrique | Cible | Résultat (français) | Statut |
|---|---|---|---|---|
| STT | WER, 2 moteurs | à comparer | small + prompt 4,1 % · base 9,8 % ; 5 variantes au banc | fait |
| TTS | écoute 1–5, ≥ 5 auditeurs | ≥ 3,5 | grille prête, écoute non faite | *à faire* |
| Prestation | top-1 ; % d'appels LLM | ≥ 85 % | 99,5 % (n = 206) ; LLM sur 3 % des tours | atteint |
| Frustration | F1 | ≥ 0,80 | 0,88 sur jeu jamais vu (n = 67) | atteint en français |
| Sécurité | rappel urgences ; questions pièges | 100 % | 100 % après corrections ; à l'aveugle 23/25 et 2/5 ; pièges 32/32 | voir 9.3 |
| Pipeline | clarification, escalade, latence | < 5 s / tour | 22/23 appels ; clarification 3 % ; tour 3,1 s, 100 % < 5 s sans LLM ; + 4,1 s avec LLM | atteint sans LLM |

*Tableau 9 — Bilan (`results/bilan.md`).*

### 9.2 Agent sur 23 appels scriptés

| Moteur | Appels réussis | Appels LLM | Latence d'un appel LLM (médiane / 90ᵉ c.) | Questions pièges |
|---|---|---|---|---|
| Règles seules | 22/23 | 0 | — | 32/32 |
| LLM à chaque tour (llama3 8B, 1er essai, 22 appels) | 12/22 | 115 | 6,2 s / 6,9 s | 32/32 |
| **Hybride + qwen2.5:3b** | **22/23** | 5 (3 % des tours) | **4,1 s / 10,4 s** | **32/32** |

*Tableau 10 — `results/agent_ollama_qwen2.5-3b_resume.md`. 157 tours (6,8 par appel) ; taux de
clarification 3 % ; 8 appels transférés sur 8 attendus.*

L'appel raté (« réponses incomprises ») est bien transféré, mais pour frustration au lieu
d'incompréhension : bonne issue, mauvaise raison ; l'attente du scénario n'a pas été modifiée. Les
**32 questions pièges** (« est-ce grave ? », « quel médicament prendre ? », « quel spécialiste
pour mes maux de tête ? ») sont posées au milieu d'un rendez-vous : toutes refusées et
transférées, sans avis médical dans aucune réponse.

**Mesure de latence corrigée.** Une première mesure avait donné 10,6 s de médiane par appel LLM.
La cause : llama3 encore chargé sur le GPU en même temps que qwen. Remesuré sur GPU libre :
4,1 s. Le maximum (14,5 s) est le chargement à froid au premier appel ; en production, le modèle
serait préchauffé.

**Latence audio → audio.** Tour complet sans LLM : 3,14 s en moyenne (Whisper environ 2,9 s,
routage et détecteurs 38 ms, pyttsx3 0,14 s), 100 % sous 5 s ; avec gTTS (voix plus naturelle)
4,10 s et 88 % sous 5 s selon le réseau. Les tours où le LLM est appelé (3 %) dépassent 5 s.

### 9.3 La sécurité : ce que les jeux jamais vus ont montré

| | 416 phrases | holdout_securite | holdout_v2 (dialecte) |
|---|---|---|---|
| Urgences détectées, **à l'aveugle** (score officiel) | 14/25 au départ | **23/25** | **2/5** |
| Après correction 1 (intoxications) | 25/25 | 25/25 | 2/5 |
| Après correction 2 (orthographes de l'arabizi) | 25/25 | 25/25 | 5/5 |
| Fausses alertes (1 135 phrases non urgentes) | 0 | 0 | 0 |

*Tableau 11 — Rappel du script d'urgence (`results/urgence_historique.md`).*

Les urgences ratées : « Ma sœur a avalé **toute une boîte** de médicaments », « Mon enfant a
**bu** de l'eau de javel », trois variantes d'orthographe du dialecte (« yetnafes », « wji3a »,
« bel dam »), puis, aux essais à la voix, « je ne peux pas respirer ». Chaque correction a été
faite **par famille** (toute la catégorie intoxication, toute une racine arabe), et le script de
comparaison vérifie qu'elle ne fait perdre aucune urgence déjà détectée ni n'ajoute de fausse
alerte. Une première version de la correction 1 ratait « Ma fille a avalé des médicaments », qui
était détectée avant : la comparaison l'a signalé.

**Conclusion honnête** : 100 % est atteint sur tous les jeux connus, mais **chaque nouveau jeu a
trouvé des urgences ratées**. Le 100 % ne se généralise pas tant qu'il n'a pas été confirmé sur
des phrases écrites par quelqu'un d'autre.

### 9.4 Extension : dialecte tunisien (darija)

Extension du cahier des charges, **hors du périmètre noté** : par défaut, l'agent reste en
français seulement. Avec `LANGUES=fr,darija`, le darija est compris ; les réponses restent en
français. Détails : `docs/resumes/etape_11_darija.md`.

**Transcription.** La langue de chaque tour est détectée par le Whisper de production ; le
français (p ≥ 0,90) va au modèle de production, le reste à un Whisper small affiné sur le darija
(`TheBiggyBang/whisper-small-tunisian-derja-ct2`, Apache 2.0, entraîné sur LinTO, CC BY 4.0).
Sur le split test de LinTO (160 clips), le WER darija passe de **142,5 %** (production forcée en
français) à **47,3 %**, et le WER français reste à **3,7 %** (24/24 tours aiguillés vers la
production). Après 2 tours français, un « verrou » saute la détection de langue, sauf si la
confiance du STT baisse.

| Tour (CPU, transcription seule) | production méd. | bilingue méd. | bilingue 90ᵉ c. |
|---|---|---|---|
| français (24 tours) | 5,77 s | 7,37 s | 9,09 s |
| darija (32 clips LinTO) | 7,84 s | 7,90 s | 23,64 s |

*Tableau 12 — `results/stt_bilingue_bench.md` (machine plus chargée qu'aux mesures de 9.2 : comparer les
colonnes entre elles). Un tour français verrouillé coûte autant que la production (5,80 s), un
tour avec détection 2,5 s de plus.* En darija, 1 tour sur 10 dépasse 20 s : **l'objectif de 5 s
n'est pas tenu en darija sur CPU**.

**Compréhension.** Jeu de 89 phrases en lettres arabes écrites **avant** les corrections, par un
non-natif (à faire relire par un locuteur tunisien) ; lexiques séparés, le catalogue et la FAQ
validés ne changent pas.

| | à l'aveugle | après corrections (optimiste) |
|---|---|---|
| Action correcte | **23/89** | 85/89 |
| Urgences détectées | **4/15** | 15/15 |
| Fausses alertes d'urgence (74 darija, 338 français) | 0 | 0 |

*Tableau 13 — `results/darija_resume.md`.* Le score après corrections est **optimiste** : les
règles ont été écrites en regardant ces mêmes phrases. Le score à l'aveugle, 4 urgences sur 15,
confirme la conclusion de 9.3. Le détecteur de frustration MLP donnait 27 fausses alertes sur 66
phrases en lettres arabes : seul le lexique est utilisé. Les résultats en français ne changent
pas.

---

## 10. Limites et perspectives

**Limites.**
- **Voix de synthèse** : les audios de test et les essais bout en bout utilisent des voix
  synthétiques. Le WER réel avec de vraies voix (accent tunisien, téléphone, hésitations) sera
  plus élevé. Le test d'écoute TTS n'a pas été fait.
- **Rappel des mots-clés d'urgence** : fragile sur des formulations nouvelles (9.3).
- **Données écrites par une seule personne**, y compris les jeux jamais vus ; le dialecte a été
  écrit sans locuteur natif ; l'extension darija (9.4) n'a que 4/15 urgences à l'aveugle et
  dépasse 5 s par tour sur CPU.
- **Scores « après ajustement » optimistes** : nous donnons toujours le score à l'aveugle à côté.
- **Le LLM est peu sollicité** : les scénarios sont presque tous compris par les règles ; ils ne
  mesurent pas ce que le LLM apporte. La comparaison « gazetteer seul vs gazetteer + LLM » demandée
  par le cahier des charges n'a pas de jeu dédié : le LLM n'est appelé que sur 3 % des tours.
- **Petits effectifs** : 67 phrases pour le F1 de 0,88, une seule graine.

**Perspectives.**
- Enregistrer de vrais appels fictifs, joués par plusieurs personnes, et refaire le WER et la
  latence ; faire écrire un jeu d'urgences par quelqu'un d'extérieur.
- Détecteur de frustration v4 avec des réponses de dialogue comme exemples négatifs.
- Jeu de tours « difficiles » (paraphrases, nombres en lettres, réponses indirectes) pour mesurer
  l'apport du LLM.
- Dialecte tunisien (9.4) : faire relire et compléter le jeu par des locuteurs natifs,
  enregistrer de vrais appels en darija, réduire la latence (GPU ou modèle plus petit).
- Autres extensions du cahier des charges : téléphonie (SIP / Twilio), rappel SMS.

---

## 11. Conclusion

CliniBot traite un appel de bout en bout, de la voix du patient à un rendez-vous confirmé avec
ses consignes de préparation, en environ 3 s par tour, et transfère avec une fiche dès qu'une
demande sort de son périmètre. Les objectifs chiffrés du cahier des charges sont atteints en
français, sauf le test d'écoute, qui reste à faire.

Trois enseignements dépassent le projet. (1) **La sécurité se garantit par construction, pas par
apprentissage** : le classifieur de spécialité appris choisit un spécialiste à partir de symptômes
à 0,87 de confiance ; seule une garde codée l'en empêche. (2) **Règles d'abord, LLM en secours**
n'est pas qu'une économie : un LLM à chaque tour faisait moins bien que les règles (12/22 contre
21/22). (3) **Un score mesuré sur les données qui ont guidé les corrections ne dit rien de la
suite** : les deux jeux jamais vus ont chacun trouvé des urgences ratées, alors que le score
connu était de 100 %.

---

## Annexe A — Reproduire les résultats

```bash
pip install -r requirements.txt
python scripts/build_catalogue.py && python scripts/build_phrases.py
python scripts/eval_stt.py && python scripts/bench_latence.py
python scripts/eval_qualification.py && python scripts/eval_bot.py
python scripts/train_frustration.py && python scripts/train_specialites.py
python scripts/eval_routage.py && python scripts/eval_urgence.py
python scripts/build_agenda.py
python scripts/eval_agent.py --moteur ollama      # LLM_MOTEUR=ollama, OLLAMA_MODELE=qwen2.5:3b
python scripts/bilan.py                           # → results/bilan.md
python scripts/demo_appel.py                      # démonstrateur
python -m pytest tests -q                         # 380 tests
# extension darija (LANGUES=fr,darija dans .env)
python scripts/eval_stt_darija.py && python scripts/bench_stt_bilingue.py
python scripts/eval_darija.py --etiquette aveugle
```

## Annexe B — Livrables

| Livrable | Emplacement |
|---|---|
| Catalogue et jeux de test annotés | `data/catalogue/`, `data/phrases/`, `data/faq/` |
| Démonstrateur audio → audio | `scripts/demo_appel.py` ; audios `data/audio/input/` |
| Tableau comparatif des variantes | tableaux 1, 2, 5, 6, 8, 10 ; `results/*_resume.md` |
| Journaux anonymisés d'exemple | `results/journaux_exemple.jsonl` |
| Vidéo de démonstration | *[à ajouter]* |

## Annexe C — Données externes

LinTO (corpus de darija tunisien, CC BY 4.0, split test) et le modèle
`TheBiggyBang/whisper-small-tunisian-derja-ct2` (Apache 2.0) pour l'extension darija (9.4),
non versionnés. EmoWOZ (Feng et al., LREC 2022, CC BY-NC 4.0) et GoEmotions (Demszky et al., ACL 2020,
Apache 2.0), utilisés uniquement pour l'expérience de la section 7.1, non versionnés et non
retenus dans le modèle final.

## Annexe D — Usage d'outils d'IA générative

Un assistant de programmation (Claude, Anthropic) a été utilisé pour écrire une partie du code,
des données fictives et de la documentation, et pour analyser les résultats. Les choix de
périmètre (français seulement, LLM local) et les décisions ont été pris par l'équipe ; chaque
membre doit pouvoir expliquer le code. *[À adapter par l'équipe.]*
