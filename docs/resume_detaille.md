# CliniBot — résumé détaillé du projet

Mini-projet Data Science · GLSI3 · ISTIC Borj Cédria · 2026-2027 · Projet 3, variante « clinique pluridisciplinaire »

Ce document résume **tout** le projet, partie par partie puis fichier par fichier, pour préparer la
soutenance et pouvoir expliquer chaque morceau du code. Les chiffres viennent de `results/bilan.md`
et de `docs/rapport.md`. Présentation associée : `docs/CliniBot_presentation.pptx` (17 diapositives,
notes de l'orateur sous chaque diapositive).

---

## 1. Le projet en une page

**Quoi.** Un prototype de centre d'appel automatisé pour une clinique **fictive**. Le patient parle ;
l'agent répond à voix haute ; il prend, reporte ou annule un rendez-vous, répond aux questions
pratiques (tarifs, CNAM, horaires, préparation d'un examen), ou transfère l'appel à un humain avec
une **fiche** pour l'opérateur.

**Principe directeur (non négociable).** Le système **n'évalue jamais un contenu médical** : ni
gravité, ni diagnostic, ni choix d'un spécialiste à partir des symptômes. Conséquences codées en dur :

| Situation | Réponse de l'agent |
|---|---|
| Urgence vitale (« il ne respire plus ») | message fixe « raccrochez et appelez le 190 » + transfert, vérifié à **chaque** tour |
| Question médicale (« est-ce grave ? », « quel médicament ? ») | refus poli + transfert |
| Symptômes seuls (« j'ai mal au dos ») | proposition de **médecine générale**, jamais un spécialiste |

**Données.** Toutes fictives (loi organique n° 2004-63) : catalogue, médecins, patients, FAQ, agenda.

**Périmètre.** Français seulement. Une phrase en dialecte tunisien ou en arabe reçoit « je ne
comprends que le français » puis un transfert. Exception de sécurité : l'urgence et la question
médicale restent reconnues dans toutes les langues.

**Résultats clés (français).**

| Composant | Cible | Résultat |
|---|---|---|
| STT (transcription) | comparer 2 moteurs | WER 4,1 % (small + prompt) contre 9,8 % (base) |
| TTS (synthèse) | écoute ≥ 3,5 / 5 | grille prête, **écoute pas encore faite** |
| Identification de la prestation | top-1 ≥ 85 % | **99,5 %** (n = 206) ; LLM sur 3 % des tours |
| Détecteur de frustration | F1 ≥ 0,80 | **0,88** sur un jeu jamais vu |
| Sécurité | 100 % | urgences 100 % après corrections ; questions pièges 32/32 |
| Pipeline | < 5 s / tour | **3,1 s** en moyenne, 100 % < 5 s sans LLM ; 22/23 appels réussis |

---

## 2. Architecture : le chemin d'un tour

```
audio patient
 → ① filtrage (passe-haut 80 Hz, normalisation) + qualité (durée, niveau, SNR)   audio_quality.py
 → ② STT faster-whisper small int8 + score de confiance                          stt.py
     → porte « continuer / confirmer / redemander / transférer »                  speech_gate.py
 → ③ script d'urgence (mots-clés, à CHAQUE tour) → « appelez le 190 » + transfert urgence.py
 → ④ langue (français seulement) → reformuler, puis transfert                    langue.py
 → ⑤ détecteur de frustration (lexique + MLP) → excuse + transfert               frustration.py
 → ⑥ qualification en 4 branches : modèle 3 sous garde des règles               intention.py, qualification.py
      ├ nouveau RDV  → ⑦ Bot niveau 1 : gazetteer + RapidFuzz (+ classifieur sous garde)  bot.py
      ├ RDV existant → ⑧ agent
      ├ information  → RAG sur la FAQ (TF-IDF) ; sinon transfert                  faq.py
      └ autre        → transfert (résultats, question médicale, demande d'un humain)
 → ⑧ agent virtuel : règles d'abord, ≤ 1 appel LLM par tour (JSON), tout revalidé  agent.py, llm.py
 → ⑨ agenda SQLite + récapitulatif + consignes de préparation                     agenda.py
 → ⑩ TTS (gTTS en ligne / pyttsx3 hors ligne, avec cache) → audio de réponse      tts.py
```

Trois idées à retenir :

1. **L'urgence passe avant tout.** Elle est testée en premier, à chaque tour. Une urgence ne peut
   donc jamais être prise pour de la frustration, ni refusée parce qu'elle est en dialecte.
2. **Le LLM comprend, le code décide.** Les dates, médecins, questions de sécurité, récapitulatif et
   consignes viennent **toujours** de gabarits, de l'agenda ou du catalogue, jamais du texte du LLM.
3. **Règles d'abord, LLM en secours.** Le LLM n'est appelé que si les règles n'ont pas compris ce que
   la phase du dialogue attend (3 % des tours).

Un transfert est possible à chaque étape : il produit une **fiche** en clair pour l'opérateur
(`escalade.py`) et une ligne de **journal anonymisée** (`journal.py`).

---

## 3. Les données (WP1)

| Jeu | Taille | Contenu | Script qui le crée |
|---|---|---|---|
| Catalogue | 182 prestations, 20 spécialités, 25 médecins | type, mots-clés FR / dialecte / arabe, durée, à jeun, ordonnance, questions de sécurité, âge, sexe | `build_catalogue.py` |
| Paires confondables | 30 | ECG / écho cardiaque, Holter ECG / tensionnel… | `build_catalogue.py` |
| Phrases patient | 416 (235 à la main, 181 par gabarits) | branche, action, prestation, urgence (25), frustration (20), question piège (32), langue | `build_phrases.py` |
| Audios de test | 24 + 2 pièges | gTTS ; versions bruitées à 20 / 10 / 5 / 0 dB | `make_test_audios.py` |
| FAQ | 33 fiches + 61 questions reformulées (dev / test) | horaires, tarifs, CNAM, préparation | (CSV écrit à la main) |
| Frustration | 532 phrases | frustrations, neutres, inquiétudes et colères contre la maladie étiquetées 0 | `build_frustration.py` |
| Spécialités | 777 phrases | 35–36 par spécialité + 60 symptômes seuls (→ MG) | `build_specialites.py` |
| holdout_securite | 91 phrases | 25 urgences, 20 frustrations, 15 inquiétudes, 31 neutres | test jamais vu |
| holdout_v2 | 35 phrases (dialecte) | 15 frustrations, 5 urgences | test jamais vu |
| Agenda | 25 médecins × 21 jours | créneaux de 30 min, 55 % déjà pris (graine 42) | `build_agenda.py` |

**Règles de rigueur.**
- Les fichiers générés ne sont **jamais** modifiés à la main : chaque correction passe par les scripts.
- **Pas de fuite train / test** : les variantes d'une même phrase partagent un `groupe` et restent du
  même côté du découpage (`frustration.decouper`).
- Les holdouts n'ont jamais servi à entraîner, ni à choisir un seuil, ni à corriger des données.
- Scores toujours donnés **séparément** pour les phrases manuelles et les gabarits (plus faciles).

---

## 4. La parole (WP2)

### 4.1 Qualité audio avant Whisper — `audio_quality.py`
Whisper « invente » des phrases sur un audio vide ou très bruité. On mesure donc d'abord :
durée, niveau RMS (dBFS), écrêtage, part de trames actives et **SNR estimé**.

- **SNR sans signal de référence** : on découpe en trames de 25 ms ; le 10ᵉ centile de l'énergie
  ≈ bruit de fond, le 90ᵉ ≈ parole + bruit ; SNR = 10·log₁₀((P₉₀ − P₁₀) / P₁₀).
- **Verdict** : SNR < 8 dB, trop court, trop faible ou silence → *inexploitable* (on fait répéter
  sans transcrire) ; SNR < 15 dB ou saturation → *dégradé* (on transcrit puis on fait confirmer).
- Les verdicts suivent le WER réel : 24/24 « ok » à 20 dB, « dégradés » à 10 dB, « inexploitables » à 5 dB.

### 4.2 Transcription — `stt.py`
faster-whisper (Whisper réimplémenté sur CTranslate2), modèle *small*, quantifié **int8**, langue
forcée en français, filtre VAD, et un **prompt de domaine** (noms des 20 spécialités + actes
difficiles) qui aide Whisper à écrire « échographie », « ORL »…

**Confiance** = moyenne des probabilités des mots × (1 − probabilité « pas de parole »). Corrélation
avec le WER : −0,79 à −0,86 (Spearman) → utilisable pour décider de faire confirmer.

| Variante (WER %) | propre | 20 dB | 10 dB | 5 dB |
|---|---|---|---|---|
| base + prompt | 9,8 | 16,7 | 41,9 | 87,4 |
| small sans prompt | 6,9 | 8,5 | 31,7 | 67,5 |
| **small + prompt (retenu)** | **4,1** | **6,5** | **19,5** | **44,7** |

### 4.3 La porte — `speech_gate.py`
| Situation | Action |
|---|---|
| confiance ≥ 0,75 et audio ok | CONTINUER (compteur remis à 0) |
| 1er échec, texte lisible | CONFIRMER : « J'ai compris : … Est-ce bien cela ? » |
| 2e échec consécutif | REDEMANDER |
| 3e échec consécutif | TRANSFÉRER (catégorie « audio inexploitable ») |

Jamais plus de trois tours perdus. **Exception de sécurité** (`appel.py`) : une urgence trouvée dans
une transcription, même douteuse, déclenche le script sans confirmation.

### 4.4 Latence
| Moteur | WER propre | STT moyen | Tours < 5 s |
|---|---|---|---|
| openai-whisper small (float32) | 3,7 % | 12,2 s | 0 % |
| faster-whisper small (float32) | 3,7 % | 4,2 s | 92 % |
| **faster-whisper small (int8)** | 4,1 % | **3,2 s** | **100 %** |
| faster-whisper base (int8) | 9,3 % | 6,2 s | 29 % |

Tour complet sans LLM : **3,14 s** (Whisper ≈ 2,9 s, routage 38 ms, pyttsx3 0,14 s).

### 4.5 Synthèse vocale — `tts.py`
gTTS (voix Google, en ligne, ≈ 1,1 s) avec **repli automatique** sur pyttsx3 (voix système, hors
ligne, ≈ 0,14 s). **Cache** : le nom du fichier est une empreinte SHA-1 de (moteur, langue, texte),
donc les phrases fixes ne sont synthétisées qu'une fois.

---

## 5. Compréhension sans LLM (WP3)

### 5.1 Script d'urgence — `urgence.py`
Motifs regex regroupés par situation : douleur thoracique, respiration, perte de connaissance,
saignement, autres urgences vitales (AVC, convulsions, idées suicidaires…), intoxication. En
français, dialecte (arabizi) et arabe. Message **fixe** avec les numéros lus dans le `.env`
(`NUMERO_URGENCE`, 190 par défaut ; `NUMERO_TRANSFERT`).

Pourquoi des mots-clés : instantané, explicable (le journal dit quel motif a déclenché), testable.
Choix assumés : **mieux vaut une fausse alerte qu'une urgence ratée** ; la négation n'est pas gérée
(« je n'ai pas de douleur thoracique » déclenche quand même), car décider si c'est rassurant serait
interpréter un contenu médical.

### 5.2 Qualification en 4 branches — `qualification.py` (règles) et `intention.py` (modèle 3)
Au **premier tour**, c'est maintenant un **modèle entraîné** qui choisit la branche (section 7.3),
sous la garde des règles décrites ici. Pendant le dialogue, seules les règles servent.

Règles : chaque branche a des motifs pondérés (poids 1 à 5). On additionne les poids trouvés ; la plus haute
gagne ; en cas d'égalité, ordre de **sécurité** : autre > RDV existant > information > nouveau RDV.
Une question médicale l'emporte toujours. Aucun indice → « inconnue » → question fermée
(« un, nouveau rendez-vous ; deux, modifier… »). Les réponses courtes (« deux », « le premier ») sont
reconnues à part.

### 5.3 FAQ par RAG simple — `faq.py`
**R**etrieval : TF-IDF sur des morceaux de 3 à 5 lettres (tolère les fautes de transcription) +
similarité cosinus. Chaque fiche est indexée en plusieurs entrées (question, chaque mot-clé, réponse)
et prend le score de sa meilleure entrée. **G**eneration : on lit la réponse **déjà validée** de la
fiche, donc aucun tarif ni horaire inventé. Sous le seuil → transfert à l'accueil. Accuracy test : 82,8 %.

### 5.4 Protocole « à l'aveugle, puis ajusté »
Les règles ont été écrites sans voir les phrases, évaluées, puis corrigées **par familles de
formulations**. On garde les deux scores : l'aveugle estime le comportement sur des phrases nouvelles,
l'ajusté est optimiste.

| (416 phrases) | À l'aveugle | Après ajustement |
|---|---|---|
| Rappel du script d'urgence | 56,0 % | 100 % |
| Fausses alertes d'urgence | 0 % | 0 % |
| Questions pièges transférées | 34,4 % | 100 % |
| Accuracy de la branche | 81,6 % | 95,7 % |

---

## 6. Bot niveau 1 : identifier la prestation (WP4) — `bot.py`

Étapes : **normalisation** (minuscules, sans accents, sans mots-outils, synonymes) → **filtre A**
(le patient nomme-t-il un spécialiste ? « cardiologue », « tbib el 3inin ») → **filtre B** (chaque
mot-clé du catalogue comparé à chaque suite de mots de la phrase avec `fuzz.ratio`, seuil 88 ; mots de
≤ 4 lettres à l'identique seulement, sinon « dos » ≈ « des ») → **confiance** → **décision**.

**Le piège du catalogue** : certains mots-clés sont des symptômes (« vertiges » → ORL). Chaque mot-clé
reçoit donc un **type** :

| Type | Exemple | Poids |
|---|---|---|
| acte | électrocardiogramme, IRM genou | 1,0 |
| spécialiste | cardiologue, dermato | 0,9 |
| partie du corps | genou, dos, gorge | 0,7 |
| générique | consultation, contrôle | 0,6 |
| **symptôme** | vertiges, maux de tête | **jamais utilisé** |

**Confiance** baissée si les deux membres d'une paire confondable sont trouvés (−0,25), si la
prestation appartient à une paire (−0,10), si un autre candidat est proche (−0,15), si le patient
hésite (−0,30). Décision : ≥ 0,80 → *identifier* ; sinon *clarifier* (« Voulez-vous dire A ou B ? ») ;
symptômes sans acte ni spécialiste → *proposer la médecine générale* (MG-01).

| Métrique | À l'aveugle | Final |
|---|---|---|
| top-1, phrases manuelles | 83,1 % | **98,5 %** |
| top-1, gabarits avec fautes | 91,2 % | **96,1 %** |
| erreur sûre d'elle | 9,2 % | **0 %** |
| symptômes seuls → spécialiste | **13,3 %** | **0 %** |

Le score aveugle contenait un vrai bug de sécurité (« maux **de** tête » perdait son « de » avant le
test de symptôme), corrigé et couvert par un test. Latence : 1 à 2 ms par phrase.

**Médecin demandé par son nom** — `medecins.py` : « avec le Dr Ben Ali » est reconnu en flou après un
titre (« Dr », « Mme », « avec », « chez »…), retiré de la phrase avant le Bot, et seuls les créneaux de
ce médecin sont proposés. C'est le choix du patient, pas un tri médical.

---

## 7. Les trois modèles neuronaux (WP5 + extensions)

Code d'entraînement commun : `training.py`.

- **Embeddings gelés** `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions) : calculés une fois,
  jamais réentraînés. Seul un petit **MLP** apprend (≈ 57 000 paramètres) → peu de surapprentissage.
- **Recherche en grille** de 108 configurations : lr {1e-2, 1e-3, 1e-4} × batch {16, 32} × couches
  {[64], [128], [128, 64]} × dropout {0,2 ; 0,3 ; 0,5} × weight decay {0, 1e-4}.
- Adam ; entropie croisée **pondérée par classe** ; **early stopping** (patience 10 sur la perte de
  validation, on garde les poids de la meilleure époque) ; graine 42 ; seuil choisi sur la validation ;
  **test utilisé une seule fois**.
- Découpage 70 / 15 / 15 stratifié **par catégorie** et **par groupe** (`frustration.decouper`).

### 7.1 Modèle 1 — détecteur de frustration — `frustration.py`
1 = agacé **par le système** (incompréhension, attente, sarcasme) ; 0 sinon, y compris l'inquiétude
de santé et la colère contre la maladie. Meilleure configuration : lr 0,01, batch 16, [128, 64],
dropout 0,3.

| Modèle | F1 validation | F1 test interne |
|---|---|---|
| Règles / lexique | 0,70 | 0,54 |
| Régression logistique | 0,90 | 0,85 |
| **MLP** | **0,93** | **0,90** |

**v2** : la v1 transférait des questions pratiques neutres (« Vous êtes conventionnés CNAM ? » à
0,98) ; 50 questions neutres ajoutées → transferts en trop 12 → 4. **F1 0,88** sur le holdout jamais
vu en français (P 0,94, R 0,83, n = 67) ; 0,67 toutes langues.

Dans le dialogue, le MLP se trompe sur les réponses courtes (« non » 0,79). Règle de l'agent : le
**lexique** transfère tout de suite ; le **MLP** doit alerter **deux tours de suite** où le patient
ne répond pas à la question.

Expériences non retenues : données réelles anglaises (EmoWOZ, GoEmotions) → moins bien ; embeddings
e5-base (v3) → meilleure validation mais frustrations en dialecte 12/15 → 6/15.

### 7.2 Modèle 2 — classifieur de spécialité — `specialite.py`
Phrase → une des 20 spécialités (symptômes seuls étiquetés médecine générale).

| Méthode | top-1 test | symptômes → spécialiste |
|---|---|---|
| Gazetteer seul (Bot) | 0,64 | 0/9 |
| Régression logistique | 0,45 | **5/9** |
| MLP seul | 0,52 | **3/9** |
| **Gazetteer + MLP sous garde** | **0,66** | **0/9** |

**Résultat de sécurité** : seul, le MLP envoie « J'ai mal au ventre depuis trois jours » en
gastro-entérologie à 0,87. D'où la **garde** : le classifieur n'agit que si le gazetteer ne trouve
**rien**, et il ne peut proposer **que** la médecine générale (proba MG ≥ seuil). Il n'ajoute jamais
une spécialité que le patient n'a pas nommée.

### 7.3 Modèle 3 — classifieur d'intention — `intention.py`
Phrase du 1er tour → une des 4 branches (nouveau RDV, RDV existant, information, autre). Même méthode
que les modèles 1 et 2. Données : 820 phrases (`data/phrases/intentions.csv`, `scripts/build_intentions.py`) ;
les 416 phrases annotées restent son **test externe**, jamais vu.

**Trois garde-fous** : (1) si les règles trouvent une question médicale, des résultats ou une demande
d'humain, c'est « autre », quoi que dise le modèle ; (2) sous son seuil de confiance (0,70) le modèle
s'abstient et les règles décident ; (3) une phrase sans mot utile (« euh ») reste aux règles.

| Accuracy (391 phrases non urgentes des 416) | À l'aveugle | Après ajustement |
|---|---|---|
| Règles seules | 81,6 % | 95,7 % (ajustées sur ces phrases) |
| MLP seul | 79,3 % | 74,9 % |
| **Hybride retenu** | **84,9 %** | 87,5 % |
| Questions pièges transférées | 32/32 | 32/32 |

À l'aveugle et sur le test interne (92,3 % contre 83,5 %), l'hybride généralise mieux que les règles ;
sur les 416, les règles ajustées restent devant. Seul, le MLP ne transfère que 22 pièges sur 32 : la
sécurité reste assurée par les règles. Agent (23 appels) : même résultat avec ou sans le modèle.
Revenir aux règles seules : `QUALIFICATION=regles` dans le `.env`.

---

## 8. Agent virtuel, LLM, agenda, escalade (WP6, WP7)

### 8.1 Le dialogue — `agent.py`
À chaque tour, dans cet ordre : **urgence → demande d'un humain → question médicale → frustration →
phase du dialogue**.

| Phase | Ce qui se passe |
|---|---|
| `accueil` | 1er tour : le Routeur (urgence, frustration, qualification, FAQ, Bot), sans LLM |
| `prestation` | le Bot a hésité : le patient précise (LLM limité aux candidats du gazetteer) |
| `confirmer_mg` | proposition de médecine générale : oui → MG-01 |
| `infos` | nom → âge → téléphone → déjà venu ? → prise en charge (plusieurs à la fois possible) ; âge hors limites → humain |
| `securite` | 4 questions **fixes** avant certains actes (grossesse, stimulateur, allergie, anticoagulant) ; un « oui » → humain |
| `creneau` | 3 créneaux de l'agenda ; préférences comprises (« mardi à 10 h », « demain matin ») |
| `confirmation` | récapitulatif → « oui » → réservation SQLite → consignes de préparation |
| `rdv_tel` → `rdv_action` → `annulation` | RDV existant : numéro → reporter ou annuler |

Chaque question n'est reposée que `MAX_ESSAIS` = 2 fois, puis transfert.

### 8.2 Le LLM — `llm.py`
Trois moteurs avec la même interface `extraire(entree) -> ResultatLLM` :
- `LLMRegles` : **pas un LLM** ; mêmes champs par expressions régulières (0 appel) ;
- `LLMOllama` : LLM **local** gratuit (qwen2.5:3b conseillé) ;
- `LLMClaude` : API Anthropic (implémenté et testé hors réseau, non évalué faute de clé).

Sortie **JSON stricte** (schéma : entités, sentiment, `prestation_id`, `hors_perimetre`, `reponse`).
**Tout est revalidé** :

| Champ | Contrôle |
|---|---|
| `prestation_id` | acceptée seulement si elle est parmi les candidats du gazetteer |
| nom, âge, téléphone | **ancrage** : gardés seulement si leurs mots / chiffres sont dans la phrase |
| `reponse` (texte libre) | jamais lue au patient ; passée par la garde médicale (`garde.py`) |
| dates, médecins, consignes | jamais du LLM |

| Moteur | Appels réussis | Appels LLM |
|---|---|---|
| LLM à chaque tour (llama3 8B) | 12/22 | 115 |
| Règles seules | 22/23 | 0 |
| **Hybride + qwen2.5:3b** | **22/23** | 5 (3 % des tours) |

### 8.3 Agenda — `agenda.py`
SQLite, 3 tables (médecins, créneaux, rendez_vous). Une prestation de 60 min prend 2 créneaux
**consécutifs** du même médecin. Réservation en **transaction** (tout ou rien). Un report réserve le
nouveau créneau **avant** d'annuler l'ancien (le patient n'est jamais sans rendez-vous).

### 8.4 Escalade — `escalade.py`
Chaque transfert reçoit une catégorie et une priorité : **immédiate** (urgence) ; **haute**
(frustration, « oui » à une question de sécurité) ; **normale** (question médicale, demande, ambiguïté,
audio inexploitable, faisabilité, RDV introuvable, langue). L'opérateur reçoit une fiche en clair.

### 8.5 Journaux anonymisés — `journal.py`
Une ligne JSON par tour. Téléphone → `[TEL]`, nom → `[NOM]`, âge → `[AGE]`, date → `[DATE]`,
courriel → `[COURRIEL]`, tout chiffre restant côté patient → `[NUM]`. Seuls les **noms** des entités
sont écrits, jamais leurs valeurs ; âge par tranche de 10 ans en fin d'appel. Exemple réel :
« Je m'appelle Leila Trabelsi, 45 ans, numéro : 22 111 333 » → « Je m'appelle [NOM], [AGE], numéro : [TEL] ».

### 8.6 Pipeline audio et démonstrateur — `appel.py`, `scripts/demo_appel.py`
`Appel` relie l'audio à l'agent : qualité → Whisper → porte → agent → TTS, chaque étape chronométrée.
Gère la réponse à « J'ai compris : … ? » (oui, non + correction, reformulation) et tolère la confiance
basse de Whisper sur les noms propres. Démo Gradio : micro, fichier ou texte ; panneau avec la phase,
les latences, la confiance STT et la fiche de transfert.

---

## 9. Sécurité : ce que les jeux jamais vus ont montré

| | 416 phrases | holdout_securite | holdout_v2 (dialecte) |
|---|---|---|---|
| Urgences détectées **à l'aveugle** | 14/25 | **23/25** | **2/5** |
| Après corrections | 25/25 | 25/25 | 5/5 |
| Fausses alertes (1 135 phrases non urgentes) | 0 | 0 | 0 |

Urgences ratées : « a avalé **toute une boîte** de médicaments », « a **bu** de l'eau de javel »,
variantes d'orthographe du dialecte, et, aux essais à la voix, « je ne peux pas respirer ». Corrections
faites **par famille**, et `scripts/eval_urgence.py` vérifie qu'aucune version ne perd une urgence déjà
détectée. **Conclusion honnête** : 100 % sur les jeux connus, mais chaque nouveau jeu a trouvé des ratés.

---

## 10. Le code, fichier par fichier

Chaque fichier du code commence par une docstring qui explique son rôle ; chaque fonction a une
docstring ; les lignes difficiles (regex, compréhensions, astuces Python) sont commentées.

### 10.1 `src/clinibot/` — le cœur du pipeline

| Fichier | Rôle | Fonctions / classes principales |
|---|---|---|
| `config.py` | lit le `.env` (numéros, clés) | `lire(nom, defaut)` · `numero(nom)` : refuse un numéro mal formé |
| `texte.py` | normalisation partagée | `normaliser` (minuscules, sans accents ni ponctuation) · `compiler` (motifs → une regex à mots entiers) |
| `audio_quality.py` | qualité audio | `load_audio` (mono 16 kHz) · `preprocess` (passe-haut 80 Hz, normalisation) · `frame_power` · `estimate_snr` · `speech_ratio` · `assess` (verdict) · `add_noise` (audios de test bruités) |
| `stt.py` | Whisper + confiance | `build_domain_prompt` · `WhisperSTT.transcribe` → `Transcription` |
| `speech_gate.py` | confirmer / redemander / transférer | `SpeechGate.before_stt`, `after_stt`, `accept_confirmation`, `reject_confirmation` |
| `speech.py` | un tour vocal (WP2 seul) | `process_turn` → `TurnInput` |
| `tts.py` | synthèse vocale | `synthesize` (moteur, repli, cache) · `_gtts` · `_pyttsx3` |
| `wer.py` | WER écrit à la main | `wer_detail` (Levenshtein sur les mots + remontée S/D/I) · `wer` · `corpus_wer` |
| `urgence.py` | script d'urgence | `MOTIFS` par groupe · `detecter_urgence` · `message_urgence` |
| `qualification.py` | 4 branches par règles | `REGLES` pondérées · `qualifier` → `Qualification` (avec `source`) |
| `intention.py` | modèle 3 : qualification par un modèle | `ClassifieurIntention` · `qualifier_avec_modele` (trois garde-fous) |
| `faq.py` | RAG TF-IDF | `FAQ.scores` · `FAQ.repondre` → `ReponseFAQ` |
| `langue.py` | français seulement | `est_dialecte` (caractères arabes, arabizi, mots du dialecte) |
| `frustration.py` | modèle 1 | `decouper` (70/15/15 par groupe) · `regle_frustration` (lexique) · `encoder` (embeddings + cache) · `DetecteurFrustration` |
| `training.py` | entraînement commun | `MLP` · `entrainer` (early stopping) · `predire_proba` · `scores` · `f1_macro` · `choisir_seuil` · `recherche_grille` |
| `specialite.py` | modèle 2 | `ClassifieurSpecialite` (probas, argmax) |
| `bot.py` | Bot niveau 1 | `type_mot_cle` · `charger_catalogue` · `Bot.filtre_a` · `Bot.filtre_b` · `Bot.identifier` → `ResultatBot` |
| `medecins.py` | médecin demandé par son nom | `trouver_medecin` · `sans_medecin` |
| `routage.py` | 1er tour | `Routeur.router` : urgence → frustration → qualification → Bot / FAQ / agent / transfert |
| `garde.py` | filtre d'avis médical sur le texte du LLM | `contient_avis_medical` |
| `llm.py` | compréhension par tour | `SCHEMA` JSON · `LLMRegles` · `LLMClaude` · `LLMOllama` · `creer_llm` |
| `agent.py` | dialogue complet | `Agent` (ressources partagées) · `Conversation.tour` · `_dialogue` · `_comprendre` (règles puis LLM) · `_ancrer` · une méthode `_phase_<nom>` par phase · `preference_creneau` |
| `agenda.py` | agenda SQLite | `creer_base` · `Agenda.creneaux_disponibles` · `creneaux_preference` · `reserver` · `annuler` · `reporter` |
| `escalade.py` | catégorie, priorité, fiche | `categorie(raison)` · `fiche(...)` → `FicheTransfert` |
| `journal.py` | journaux anonymisés | `masquer` · `tranche_age` · `Journal.tour` · `Journal.fin` |
| `appel.py` | pipeline audio → audio | `Appel.tour_audio` · `tour_texte` · `_reponse_confirmation` · `_voix` |

### 10.2 `scripts/` — données, entraînement, évaluation

| Étape | Scripts |
|---|---|
| Données | `build_catalogue.py` · `build_phrases.py` · `build_frustration.py` · `build_specialites.py` · `build_intentions.py` · `build_agenda.py` · `build_emowoz.py` / `build_goemotions.py` (données externes) · `make_test_audios.py` |
| Entraînement | `train_frustration.py` · `train_specialites.py` · `train_intentions.py` |
| Évaluation | `eval_stt.py` · `bench_latence.py` · `eval_qualification.py` · `eval_bot.py` · `eval_routage.py` · `eval_urgence.py` · `eval_agent.py` · `bilan.py` |
| Expériences | `experience_embeddings.py` · `experience_emowoz.py` · `experience_externe.py` |
| Démonstrations | `demo_wp2.py` · `demo_tts.py` · `demo_appel.py` (Gradio) · `journaux_exemple.py` |

### 10.3 `tests/` — 353 tests (pytest)
`test_wp2` (WER, qualité, porte), `test_wp3` (urgence, qualification, FAQ), `test_wp4` (Bot),
`test_wp5` (découpage, entraînement), `test_routage`, `test_agent`, `test_medecin_demande`, `test_wp7`
(journaux, escalade), `test_intention` (garde-fous du modèle 3). Résultat actuel : 352 réussis, 1 échec connu qui dépend de la date du jour
(`test_agenda_creneaux_consecutifs_et_double_reservation`).

---

## 11. Limites et perspectives

**Limites** : audios de synthèse (le WER avec de vraies voix sera plus élevé) ; rappel des mots-clés
d'urgence fragile sur des formulations nouvelles ; données écrites par une seule personne (dialecte sans
locuteur natif) ; scores ajustés optimistes ; LLM peu sollicité (3 % des tours) ; petits effectifs.

**Perspectives** : enregistrer de vrais appels fictifs ; faire écrire un jeu d'urgences par quelqu'un
d'extérieur ; détecteur de frustration v4 avec des réponses de dialogue ; extensions (dialecte avec des
données natives, téléphonie SIP / Twilio, rappel SMS).

**Reste à faire (côté équipe)** : test d'écoute TTS (`docs/grille_ecoute_tts.csv`, ≥ 5 auditeurs),
vidéo de démonstration, noms de l'équipe dans le rapport, report dans le template ISTIC.

---

## 12. Trois enseignements (conclusion)

1. **La sécurité se garantit par construction, pas par apprentissage** : le classifieur appris choisit
   un spécialiste à 0,87 de confiance ; seule une garde codée l'en empêche.
2. **Règles d'abord, LLM en secours** n'est pas qu'une économie : un LLM à chaque tour faisait moins
   bien que les règles (12/22 contre 21/22).
3. **Un score mesuré sur les données qui ont guidé les corrections ne dit rien de la suite** : chaque
   jeu jamais vu a trouvé des urgences ratées alors que le score connu était de 100 %.

---

## 13. Questions probables du jury (et réponses courtes)

- **Pourquoi des mots-clés pour l'urgence et pas un modèle ?** Instantané, explicable, testable ; une
  urgence ratée coûte trop cher pour dépendre d'un modèle appris sur peu de données.
- **Pourquoi geler les embeddings ?** ~335 phrases d'entraînement : réentraîner le transformeur
  surapprendrait ; seul le MLP (≈ 57 000 paramètres) apprend.
- **Comment évitez-vous la fuite train / test ?** Découpage par `groupe` (les variantes d'une phrase
  restent ensemble) et test utilisé une seule fois.
- **Pourquoi F1 et pas accuracy ?** Les classes sont déséquilibrées ; le F1 tient compte à la fois des
  fausses alertes (précision) et des frustrations ratées (rappel).
- **Que fait l'early stopping ?** Il arrête l'entraînement quand la perte de validation ne baisse plus
  depuis 10 époques et restaure les poids de la meilleure époque.
- **Le LLM peut-il donner un avis médical ?** Non : sa phrase libre n'est jamais lue au patient ; tout
  ce qui est lu vient de gabarits ; sa prestation doit être parmi les candidats du gazetteer.
- **Pourquoi faster-whisper int8 ?** Mêmes transcriptions qu'openai-whisper, 3 à 4 fois plus vite sur
  CPU : c'est ce qui permet de tenir < 5 s par tour.
- **Que se passe-t-il si l'audio est mauvais ?** La porte fait confirmer, puis redemander, puis
  transfère au 3e échec ; une urgence passe toujours sans confirmation.
- **Comment protégez-vous les données ?** Données fictives ; journaux masqués ; fiche en clair seulement
  pour l'opérateur, jamais écrite sur le disque.
