# CliniBot — résumé détaillé du projet

Mini-projet Data Science · GLSI3 · ISTIC Borj Cédria · 2026-2027 · Projet 3, variante « clinique pluridisciplinaire »

Ce document résume **tout** le projet, partie par partie puis fichier par fichier, pour préparer la
soutenance et pouvoir expliquer chaque morceau du code. Les chiffres viennent de `results/bilan.md`
et de `docs/rapport.md`. Présentation associée : `docs/CliniBot_presentation.pptx` (19 diapositives,
notes de l'orateur sous chaque diapositive). Comment les fichiers s'enchaînent, couche par couche :
`docs/architecture/` (commencer par `00_vue_ensemble.md`).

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
| Symptômes seuls (« j'ai mal au dos ») | proposition de **médecine générale**, jamais un spécialiste (`ORIENTATION=mg`) |
| Symptôme d'un organe précis, `ORIENTATION=specialiste` (défaut depuis le 10/12/2026) | « mal aux dents » → « Consultation dentaire. Cela vous convient-il ? » ; oui → réservée ; non → médecine générale proposée. Spécialité par une **table de règles** (organe → spécialité), consultation choisie par le **modèle 4** parmi les premières consultations de cette spécialité. Plainte vague (fièvre, fatigue, vertiges) → médecine générale. **Écart assumé au cahier des charges.** |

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
| Réponses aux questions fermées (modèle 3) | — | **91,7 %** contre 65 % pour les règles seules (120 réponses jamais vues) |
| Sécurité | 100 % | urgences 100 % après corrections ; questions pièges 32/32 |
| Pipeline | < 5 s / tour | **3,1 s** en moyenne, 100 % < 5 s sans LLM ; 27/28 appels réussis (22/23 avant les 5 appels à réponses naturelles) |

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
 → ⑥ qualification en 4 branches : modèle 2 sous garde des règles               intention.py, qualification.py
      ├ nouveau RDV  → ⑦ Bot niveau 1 : gazetteer + RapidFuzz + modèle 4           bot.py, prestation.py
      ├ RDV existant → ⑧ agent
      ├ information  → RAG sur la FAQ (TF-IDF) ; sinon transfert                  faq.py
      └ autre        → transfert (résultats, question médicale, demande d'un humain)
 → ⑧ agent virtuel : règles → modèle 3 (réponses oui / non / incertain) → LLM     agent.py, reponses.py,
                     en secours (≤ 1 appel par tour, JSON), tout revalidé         llm.py
 → ⑨ agenda SQLite + fichier patients + récapitulatif + consignes                agenda.py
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

### 2.1 Les bibliothèques, étape par étape

Toutes sont listées dans `requirements.txt` (une ligne par étape). Les modules de la bibliothèque
standard de Python (`re`, `csv`, `json`, `sqlite3`…) n'ont rien à installer.

| Étape | Bibliothèque | À quoi elle sert dans le projet |
|---|---|---|
| 1–2 Données | **pandas** | lire / écrire les CSV (catalogue, phrases, résultats), grouper et compter (tableaux des résultats) |
| | `csv`, `random` (standard) | écrire les jeux générés ; tirages reproductibles (graine 42) |
| 3 Parole | **faster-whisper** | Whisper (OpenAI) réécrit sur **CTranslate2** : même modèle, ≈ 4× plus rapide sur CPU, poids en **int8** |
| | **soundfile** | lire / écrire les fichiers audio (wav, flac, mp3) en tableaux de nombres |
| | **SciPy** (`scipy.signal`) | filtre passe-haut 80 Hz (`butter`, `sosfiltfilt`), rééchantillonnage à 16 kHz (`resample_poly`) |
| | **librosa** | énergie par trame de 25 ms, pour estimer le SNR (repli numpy s'il manque) |
| | **NumPy** | calcul sur les signaux (RMS, centiles d'énergie, moyennes des probabilités de Whisper) |
| | **gTTS** | synthèse vocale Google (en ligne, voix naturelle) |
| | **pyttsx3** | synthèse vocale du système (hors ligne, secours de gTTS) |
| | **jiwer** | calcul du WER de référence, pour vérifier notre propre fonction `wer.py` dans les tests |
| 4 Qualification + FAQ | `re`, `unicodedata` (standard) | règles par expressions régulières ; retrait des accents (`normaliser`) |
| | **scikit-learn** | `TfidfVectorizer` (vecteurs TF-IDF sur des morceaux de 3 à 5 lettres) et `cosine_similarity` : le « R » du RAG sur la FAQ |
| 5 Bot niveau 1 | **RapidFuzz** | recherche floue : `fuzz.ratio` = 100 − distance d'édition relative (« cardiologe » ≈ « cardiologue ») ; écrit en C++, ≈ 1 ms par phrase |
| 6–7 Modèles | **PyTorch** (`torch`) | définir et entraîner les MLP (couches `Linear`, `ReLU`, `Dropout`, optimiseur Adam, pertes) |
| | **sentence-transformers** | encodeur multilingue **gelé** `paraphrase-multilingual-MiniLM-L12-v2` : une phrase → un vecteur de 384 nombres |
| | **scikit-learn** | `LogisticRegression` (référence de comparaison) et métriques |
| | **Matplotlib** | courbes d'apprentissage, matrices de confusion, courbes précision-rappel, courbes de bruit |
| | **tabulate** | tableaux Markdown des fichiers `results/*.md` (via `pandas.to_markdown`) |
| 8 Agent + agenda | **anthropic** | SDK de l'API Claude (LLM de secours, 1 appel par tour, sortie JSON) |
| | `urllib` (standard) | appel HTTP au LLM local **Ollama** (qwen2.5:3b), sans dépendance de plus |
| | `sqlite3` (standard) | agenda et fichier patients dans une base SQLite (un seul fichier, transactions) |
| | **python-dotenv** | lire le fichier `.env` (numéros d'urgence et de transfert, clé d'API, réglages) |
| 9 Escalade + démo | `json`, `uuid`, `hashlib` (standard) | journaux JSONL ; identifiant d'appel aléatoire ; noms de cache (SHA-1) |
| | **Gradio** | page web du démonstrateur : micro, fichier ou texte → réponse écrite et vocale |
| Tests | **pytest** | 422 tests automatiques (`python -m pytest tests -q`) |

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
| Spécialités | 777 phrases | 35–36 par spécialité + 60 symptômes seuls (→ MG) ; exemples « nouveau RDV » du modèle 2 | `build_specialites.py` |
| holdout_securite | 91 phrases | 25 urgences, 20 frustrations, 15 inquiétudes, 31 neutres | test jamais vu |
| holdout_v2 | 35 phrases (dialecte) | 15 frustrations, 5 urgences | test jamais vu |
| Agenda | 25 médecins × 21 jours | créneaux de 30 min, 55 % déjà pris (graine 42) | `build_agenda.py` |

**Règles de rigueur.**
- Les fichiers générés ne sont **jamais** modifiés à la main : chaque correction passe par les scripts.
- **Pas de fuite train / test** : les variantes d'une même phrase partagent un `groupe` et restent du
  même côté du découpage (`frustration.decouper`).
- Les holdouts n'ont jamais servi à entraîner, ni à choisir un seuil, ni à corriger des données.
- Scores toujours donnés **séparément** pour les phrases manuelles et les gabarits (plus faciles).

**Bibliothèques.** **pandas** (lire, filtrer, écrire les CSV ; `groupby` pour les comptes par
catégorie) ; `random` avec une graine fixe (42) pour que les gabarits et l'agenda soient identiques à
chaque génération ; `sqlite3` pour l'agenda.

---

## 4. La parole (WP2)

**Bibliothèques.** **faster-whisper** (transcription ; le moteur CTranslate2 exécute le réseau de
Whisper en int8 sur CPU) ; **soundfile** (lecture des fichiers audio) ; **SciPy** (`scipy.signal` :
filtre passe-haut de Butterworth, rééchantillonnage polyphasé à 16 kHz) ; **librosa** et **NumPy**
(énergie par trame, SNR, confiance) ; **gTTS** et **pyttsx3** (synthèse vocale en ligne / hors ligne) ;
**jiwer** (WER de référence dans les tests).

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

**Bibliothèques.** `re` (expressions régulières des règles d'urgence et de qualification) et
`unicodedata` (retrait des accents) de la bibliothèque standard ; **scikit-learn** pour la FAQ :
`TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` transforme chaque fiche en vecteur de
morceaux de 3 à 5 lettres (une faute de frappe ne change que quelques morceaux), et
`cosine_similarity` mesure la ressemblance entre la question et chaque fiche (1 = identiques).

### 5.1 Script d'urgence — `urgence.py`
Motifs regex regroupés par situation : douleur thoracique, respiration, perte de connaissance,
saignement, autres urgences vitales (AVC, convulsions, idées suicidaires…), intoxication, urgences
chirurgicales nommées (torsion testiculaire, appendicite, méningite… ajoutées le 10/12/2026). En
français, dialecte (arabizi) et arabe. Message **fixe** avec les numéros lus dans le `.env`
(`NUMERO_URGENCE`, 190 par défaut ; `NUMERO_TRANSFERT`).

Pourquoi des mots-clés : instantané, explicable (le journal dit quel motif a déclenché), testable.
Choix assumés : **mieux vaut une fausse alerte qu'une urgence ratée** ; la négation n'est pas gérée
(« je n'ai pas de douleur thoracique » déclenche quand même), car décider si c'est rassurant serait
interpréter un contenu médical.

### 5.2 Qualification en 4 branches — `qualification.py` (règles) et `intention.py` (modèle 2)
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

**Type, objet et contexte (ajout).** La question est d'abord rangée par TYPE (prix, horaires, résultats, CNAM) et seules les fiches de ce type restent candidates ; parmi elles, on classe par son OBJET (« prix IRM » → l'objet « irm »). Avant, le type et l'objet se mélangeaient : « prix prise de sang » donnait les horaires du laboratoire, « prix IRM » le tarif d'une consultation. Une question SANS objet (« prix », « c'est combien ? ») prend l'objet de la conversation (« examen sang », ou la prestation choisie et sa spécialité) ; le contexte aide à choisir parmi les fiches du type, jamais à changer de type. **Pendant le dialogue**, une question d'information que la phase n'attend pas (« c'est combien ? » après « De quelle analyse s'agit-il ? ») reçoit la réponse de la FAQ, puis la question en attente est reposée. Accuracy des réponses sur `faq_test.csv` : dev 78,1 → 84,4 %, test 79,3 % inchangé.

**Tarif selon la spécialité (ajout, démonstrateur).** « Je veux savoir le prix d'un consultation chez un genycoloque » recevait le tarif du généraliste : le TF-IDF ne connaît pas les spécialités, seul « consultation » ressemblait à une fiche, et la faute de frappe ne ressemblait à rien. Pour une question de prix, la phrase passe maintenant par la même recherche de prestation que la prise de rendez-vous (floue + modèle 4), qui tolère les fautes (« genycoloque » → Consultation gynécologique). Si c'est une **consultation**, la fiche est choisie par sa spécialité : médecine générale → F10, dentaire → F33, tout autre spécialiste → F11, en nommant la spécialité (« En gynécologie-obstétrique, une consultation de spécialiste coûte… »). Sans prestation nommée (« c'est combien ? »), celle déjà choisie dans le dialogue sert. Un examen (« prix IRM ») garde la recherche habituelle. Le modèle 4 seul ne suffisait pas (il proposait ORL ou gastro pour cette phrase) : c'est la combinaison avec la recherche floue qui comprend.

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

**Bibliothèques.** **RapidFuzz** : `fuzz.ratio(a, b)` donne une note de 0 à 100 à partir de la
distance d'édition (nombre de lettres à ajouter, enlever ou changer) ; « cardiologe » / « cardiologue »
→ 95. Écrite en C++, elle compare des centaines de mots-clés en 1 à 2 ms. `csv` pour lire le catalogue.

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

## 7. Les quatre modèles neuronaux (WP5 + extensions)

Code d'entraînement commun : `training.py`. Les quatre modèles suivent **la même recette** ; seules
les données, le nombre de classes et le critère du seuil changent.

**Bibliothèques.** **sentence-transformers** (encodeur de phrases gelé), **PyTorch** (le MLP et son
entraînement), **scikit-learn** (régression logistique de référence, `StratifiedGroupKFold` pour la
validation croisée), **NumPy** / **pandas** (données, grille), **Matplotlib** (courbes, matrices de
confusion), **tabulate** (tableaux des résumés).

**Architecture.** phrase → **embedding gelé** `paraphrase-multilingual-MiniLM-L12-v2` (384 nombres,
calculé une fois et mis en cache, jamais réentraîné) → **MLP** : couche(s) `Linear` + `ReLU` +
`Dropout` → sortie (1 neurone + sigmoïde pour le modèle 1 ; K neurones + softmax pour les modèles 2, 3,
4). Seul le MLP apprend : 24 700 à 57 800 paramètres, contre 118 millions dans l'encodeur.

#### 7.0.1 Les hyperparamètres (grille de 108 configurations)

| Hyperparamètre | Valeurs essayées | Ce qu'il règle |
|---|---|---|
| Taux d'apprentissage `lr` | 1e-2 · 1e-3 · 1e-4 | taille du pas de l'optimiseur : trop grand → instable, trop petit → lent |
| Taille de lot `batch` | 16 · 32 | phrases vues avant chaque mise à jour : petit lot = gradient plus bruité (qui régularise un peu) |
| Couches cachées | [64] · [128] · [128, 64] | capacité du réseau (nombre de neurones et de couches) |
| Dropout | 0,2 · 0,3 · 0,5 | part des neurones éteints au hasard à chaque lot pendant l'entraînement |
| Weight decay (L2) | 0 · 1e-4 | pénalité sur la taille des poids (des poids petits = une frontière plus lisse) |
| Époques max / patience | 100 / 10 (fixes) | arrêt anticipé : on s'arrête après 10 époques sans progrès de la perte de validation |
| Optimiseur | Adam (fixe) | ajuste le pas de chaque poids ; robuste sur de petits jeux |
| Perte | entropie croisée **pondérée par classe** (fixe) | une erreur sur une classe rare coûte plus cher : `pos_weight = n_négatifs / n_positifs` (modèle 1), poids `n / (K × n_classe)` (modèles 2–4) |
| Seuil de décision | 0,30 → 0,90 (choisi sur la validation) | à partir de quelle probabilité on croit le modèle |
| Graine | 42 (fixe) | mêmes poids initiaux, même ordre des lots : résultats reproductibles |

3 × 2 × 3 × 3 × 2 = **108 configurations** par modèle, toutes enregistrées dans
`results/grid_<modèle>.csv`. Note de la grille : F1 de validation (modèle 1) ou **F1 macro** de
validation (modèles 2, 3, 4 : la moyenne des F1 de chaque classe, pour que les petites classes
comptent autant que les grandes).

#### 7.0.2 Comment on limite le surapprentissage

Le surapprentissage, c'est apprendre **par cœur** les phrases d'entraînement au lieu de la règle
générale : très bon score sur le train, mauvais sur des phrases nouvelles. Nos jeux sont petits
(532 à 4 990 phrases), donc le risque est réel. Dix mesures, de la plus importante à la moins :

| # | Mesure | Pourquoi elle aide |
|---|---|---|
| 1 | **Encodeur gelé** | les 118 M de paramètres de MiniLM ne bougent pas (déjà entraînés sur des millions de phrases) ; seul un petit MLP (≈ 25 000 à 58 000 poids) apprend, il ne peut pas tout retenir |
| 2 | **Arrêt anticipé** (early stopping) | on surveille la perte de **validation** à chaque époque, on garde les poids de la **meilleure** époque et on s'arrête 10 époques plus tard sans progrès : l'entraînement s'arrête avant la phase « par cœur » (meilleure époque 4 à 44 sur 100 possibles) |
| 3 | **Dropout** 0,2 / 0,3 / 0,5 | chaque neurone peut disparaître : le réseau ne peut pas compter sur une combinaison précise de neurones |
| 4 | **Weight decay** (L2) | pénalise les grands poids → frontière de décision plus simple (retenu pour les modèles 3 et 4) |
| 5 | **Découpage par groupe** | une phrase et ses variantes (« je veux annuler » / « je voudrais annuler ») restent **du même côté** du découpage ; sinon le test contient des quasi-copies du train et le score est gonflé |
| 6 | **Stratification par catégorie** | chaque catégorie difficile (inquiétude, colère contre la maladie…) est présente en train, validation **et** test |
| 7 | **Test utilisé une seule fois** | tous les choix (configuration, seuil, garde-fous) sont faits sur la validation ; le test ne sert qu'à la fin, sinon on « surapprend » le test lui-même |
| 8 | **Test externe** | les 416 phrases annotées (et les holdouts jamais vus) viennent d'une autre source que les données d'entraînement : elles mesurent la généralisation réelle |
| 9 | **Validation croisée 5 plis** (par groupe) | mesure l'écart-type du score : un score qui varie beaucoup d'un pli à l'autre trahit un modèle instable |
| 10 | **Références plus simples** | règles et régression logistique sur les mêmes embeddings : si le MLP ne fait pas mieux, sa complexité n'est pas justifiée (c'est arrivé pour le modèle 3, dit honnêtement) |

Écart train / validation de la configuration retenue (accuracy, à la meilleure époque) :

| Modèle | Train | Validation | Écart | Validation croisée (F1) |
|---|---|---|---|---|
| 1 — frustration | 95,7 % | 93,0 % | 2,7 pts | 0,866 ± 0,049 |
| 2 — intention | 93,6 % | 85,4 % | 8,2 pts | 0,813 ± 0,040 (macro) |
| 3 — réponses | 99,4 % | 89,0 % | 10,4 pts | 0,826 ± 0,077 (macro) |
| 4 — prestation (181 classes) | 94,9 % | 75,7 % | 19,2 pts | non faite (20 min par entraînement) |

Lecture : le modèle 1 généralise très bien ; les modèles 2 et 3 gardent un écart modéré ; le modèle 4
a l'écart le plus grand (181 classes, ≈ 27 phrases par classe) : en mode hybride il ne sert qu'avec la
recherche floue ; en mode optionnel `PRESTATION=seul` il décide seul, au prix mesuré en 7.4 (défaut : hybride).

### 7.1 Modèle 1 — détecteur de frustration — `frustration.py`
1 = agacé **par le système** (incompréhension, attente, sarcasme) ; 0 sinon, y compris l'inquiétude
de santé et la colère contre la maladie. Données : 532 phrases (250 frustrées) ; train 370 ·
validation 86 · test 76.

**Hyperparamètres retenus (v2, en production)** : lr 0,01 · batch 32 · couches [64] · dropout 0,3 ·
weight decay 0 · **seuil 0,50** · 24 705 paramètres. (La v1 avait retenu lr 0,01, batch 16,
[128, 64], dropout 0,3.)

**Surapprentissage** : meilleure époque **4**, arrêt à l'époque 14 (early stopping) ; accuracy train
95,7 % contre validation 93,0 % (écart 2,7 points) ; validation croisée F1 0,866 ± 0,049. Le vrai test
de généralisation est le holdout jamais vu : F1 0,88 en français.

| Modèle | F1 validation | F1 test interne |
|---|---|---|
| Règles / lexique | 0,70 | 0,54 |
| Régression logistique | 0,90 | 0,85 |
| **MLP** | **0,93** | **0,90** |

**v2** : la v1 transférait des questions pratiques neutres (« Vous êtes conventionnés CNAM ? » à
0,98) ; 50 questions neutres ajoutées → transferts en trop 12 → 4. **F1 0,88** sur le holdout jamais
vu en français (P 0,94, R 0,83, n = 67) ; 0,67 toutes langues.

**Garde-fou du routeur** : le MLP **seul** (aucun mot du lexique) ne transfère plus une question
pratique reconnue (prix, horaires, résultats, CNAM) : « quels sont vos horaires » (0,78) reçoit sa
réponse. 0 frustration perdue ; transferts en trop v2 9 → 8.

Dans le dialogue, le MLP se trompe sur les réponses courtes (« non » 0,79). Règle de l'agent : le
**lexique** transfère tout de suite ; le **MLP** doit alerter **deux tours de suite** où le patient
ne répond pas à la question.

Expériences non retenues : données réelles anglaises (EmoWOZ, GoEmotions) → moins bien ; embeddings
e5-base (v3) → meilleure validation mais frustrations en dialecte 12/15 → 6/15.

### 7.2 Modèle 2 — classifieur d'intention — `intention.py`
Phrase du 1er tour → une des 4 branches (nouveau RDV, RDV existant, information, autre). Même méthode
que le modèle 1. Données : 820 phrases (`data/phrases/intentions.csv`, `scripts/build_intentions.py`) ;
train 578 · validation 151 · test 91 ; les 416 phrases annotées restent son **test externe**, jamais vu.

**Hyperparamètres retenus** : lr 0,01 · batch 32 · couches [128, 64] · dropout **0,5** (le plus fort de
la grille) · weight decay 0 · softmax sur 4 classes · 57 796 paramètres. **Seuil de confiance 0,70**,
fixé par un critère écrit **avant** de regarder : le plus petit seuil où les prédictions acceptées sont
justes à ≥ 90 % sur la validation (90 % justes, 86 % acceptées).

**Surapprentissage** : meilleure époque **4** / 14 ; train 93,6 % contre validation 85,4 % ; validation
croisée F1 macro 0,813 ± 0,040. La régression logistique (C = 100) fait 0,875 en validation : le MLP
n'est retenu qu'**avec** les règles, où l'hybride est le meilleur (92,3 % sur le test interne).

**Cinq garde-fous** : (1) si les règles trouvent une question médicale, des résultats ou une demande
d'humain, c'est « autre », quoi que dise le modèle ; (2) sous son seuil de confiance (0,70) le modèle
s'abstient et les règles décident ; (3) une phrase sans mot utile (« euh ») reste aux règles ;
(4) le modèle ne peut pas, seul, envoyer un appel vers « autre » (transfert) : seules les règles le peuvent (sans lui, 24 demandes de rendez-vous partaient chez un humain) ;
(5) une demande de rendez-vous reconnue par les règles (« examen de sang ») ne devient pas une question d'information sans aucun indice d'information (prix, horaires…) (« examen sang » partait à la FAQ : 4 phrases corrigées, 0 dégradée).

| Accuracy (391 phrases non urgentes des 416) | À l'aveugle | Après ajustement |
|---|---|---|
| Règles seules | 81,6 % | 95,7 % (ajustées sur ces phrases) |
| MLP seul | 79,3 % | 74,9 % |
| Hybride, garde-fous 1–3 | **84,9 %** | 87,5 % |
| Hybride, garde-fous 1–4 | — | 93,6 % (0 faux transfert) |
| **Hybride retenu (garde-fous 1–5)** | — | **94,6 %** |
| Questions pièges transférées | 32/32 | 32/32 |

À l'aveugle et sur le test interne (92,3 % contre 83,5 %), l'hybride généralise mieux que les règles ;
sur les 416, les règles ajustées restent devant. Seul, le MLP ne transfère que 22 pièges sur 32 : la
sécurité reste assurée par les règles. Agent (23 appels) : même résultat avec ou sans le modèle.
Revenir aux règles seules : `QUALIFICATION=regles` dans le `.env`.

### 7.3 Modèle 3 — classifieur de réponses aux questions fermées — `reponses.py`

**Rôle** : pendant le dialogue, comprendre la réponse à une question fermée : **oui · non · incertain ·
autre**. Les règles ne connaissent qu'une liste de mots (« ça m'arrange », « laissez tomber, je le
garde » leur échappent) et n'ont pas de doute (« aucune idée » contient « aucun » → lu « non »).
Données : 1 025 réponses (258 noyaux + variantes) ; train 718 · validation 164 · test 143 (un noyau
et ses variantes restent dans le même jeu) ; test externe : 120 réponses écrites à la main.

**Hyperparamètres retenus** : lr 0,01 · batch 16 · couches [64] · dropout 0,3 · weight decay **1e-4** ·
softmax sur 4 classes · 24 900 paramètres. **Seuil 0,70** : plus petit seuil à ≥ **95 %** de précision
en validation (critère plus strict que le modèle 2, car un faux « oui » peut réserver ou annuler ;
96 % justes, 84 % acceptées).

**Surapprentissage** : meilleure époque **13** / 23 ; train 99,4 % contre validation 89,0 % (le plus
grand écart des trois petits modèles : les réponses courtes sont faciles à retenir par cœur) ;
validation croisée F1 macro 0,826 ± 0,077. D'où le choix d'un réseau petit ([64]) avec weight decay,
et des garde-fous : le modèle n'agit jamais seul sur une réponse lourde de conséquences.

**Décision** (rules → modèle → LLM) : un « incertain » du modèle l'emporte (prudence) ; sinon le oui /
non des règles ; sinon celui du modèle (seuil 0,70, choisi pour 95 % de précision en validation).
**Garde-fous selon la conséquence** : sécurité → un « non » du modèle seul ne suffit pas, un doute
transfère ; annulation → il faut un « oui » des règles ; créneaux → le modèle ne sert qu'à « non ».

| Test externe (120 réponses) | Accuracy | Faux oui | Faux non |
|---|---|---|---|
| Règles seules | 65,0 % | 2 | 2 |
| Hybride à l'aveugle | 89,2 % | 3 | 1 |
| **Hybride retenu (ajusté)** | **91,7 %** | **1** | **0** |

Agent : **27/28** appels scriptés avec le modèle, **24/28** sans (5 nouveaux appels à réponses
naturelles : 5/5 contre 2/5). Sur le test interne, la régression logistique fait mieux (88,8 % contre
83,2 %) : dit honnêtement. `REPONSES=regles` dans le `.env` désactive le modèle.

### 7.4 Modèle 4 — classifieur de prestation — `prestation.py`
Phrase → une des 181 prestations. 4 990 phrases construites depuis les mots-clés et noms du catalogue
(**jamais un mot-clé de symptôme**), plus une variante fautive ; train 3 450 · validation 826 · test
714 (une phrase et sa variante fautive restent ensemble) ; test externe : les 416.

**Hyperparamètres retenus** : lr 0,01 · batch 32 · couches [64] · dropout 0,3 · weight decay **1e-4** ·
softmax sur 181 classes · 36 405 paramètres. **Seuil de confiance 0,40** (validation : 92 % justes sur
75 % acceptées) : sous ce seuil, le Bot ne propose pas la prestation du modèle.

**Surapprentissage** : meilleure époque **44** / 54 ; train 94,9 % contre validation 75,7 % : l'écart
le plus grand (181 classes, ≈ 27 phrases par classe). Test interne : top-1 74,4 %, top-3 86,0 % ;
416 phrases écrites à la main : top-1 67,7 %. C'est pourquoi le mode hybride le garde sous la recherche floue.

**Seul, il est moins bon que la recherche floue** (top-1 68 % contre 98,5 % sur les phrases écrites à la
main) : il travaille donc **avec** elle. Mots-clés exacts et RapidFuzz d'abord, puis le modèle :
- **repli** : rien de solide trouvé → le modèle propose, le patient confirme (il ne réserve jamais seul) ;
- **accord** : la recherche hésite, le modèle met le même 1er candidat → identification sans question
  (jamais pour une paire confondable, ni quand le patient hésite).

| Bot | manuel | gabarit | gabarit + fautes |
|---|---|---|---|
| Identifiée sans question : flou seul | 86,2 % | 85,1 % | 81,2 % |
| **Identifiée sans question : flou + modèle 4** | **87,7 %** | **86,2 %** | **83,4 %** |
| Top-1 avec fautes : flou seul → flou + modèle 4 | | | 96,1 → **96,7 %** |

Erreurs confiantes inchangées, symptômes → spécialiste 0 %. `PRESTATION=flou` revient au flou seul.

**Défaut (rétabli le 11/12/2026) : `PRESTATION=modele`** — règles + recherche floue + modèle 4 (hybride).
Option `PRESTATION=seul` (défaut du 10/12/2026, abandonné) — le modèle 4 décide seul (ni mots-clés, ni flou) :
≥ 0,80 → identifie ; sinon il fait confirmer ou choisir ; sous 0,40 → « Pouvez-vous préciser ? ».
Coût mesuré : top-1 manuel 98,5 → 60,0 % (gabarit 100 → 65,2 % ; fautes 96,7 → 47,5 %) ; appels
complets 27/28 → 24/28. D'où le retour à l'hybride.

### 7.5 Robustesse au bruit de transcription — `scripts/eval_bruit.py`

Phrases de test sans accents ni ponctuation, puis avec 10 / 20 / 30 % de mots écorchés (comme une
transcription ratée). Qualification : règles devant sur texte propre (95,7 % contre 94,6 %), courbes
croisées vers 20 %, hybride devant à 30 % (86 % contre 83 %). Réponses fermées : hybride devant à tous
les niveaux (81 % contre 63 % à 30 %). Figure : `results/bruit_courbes.png`.


### 7.6 Un essai retiré : le classifieur de spécialité
Un MLP « phrase → spécialité demandée » (20 classes, 777 phrases) a été entraîné, branché sous garde,
puis **retiré** : +2 points de top-1 sur son test (0,64 → 0,66), **0** sur les 416 phrases (0,99 → 0,99),
car la recherche floue fait déjà ce travail. Sa leçon reste : **seul**, il envoyait « j'ai mal au ventre
depuis trois jours » en gastro-entérologie à 0,87 (4 symptômes sur 15 vers un spécialiste). C'est la
preuve qu'un modèle appris ne peut pas garder le principe directeur : chaque modèle du projet est
donc placé sous la garde des règles. Le jeu de phrases (`data/phrases/specialites.csv`) est gardé :
il fournit les exemples « nouveau rendez-vous » du modèle 2.

### 7.7 Bilan : ce que chaque modèle apporte (du plus au moins utile)

| Rang | Modèle | Sans → avec le modèle | Rôle |
|---|---|---|---|
| 1 | **Modèle 3 — réponses** | réponses comprises 65 % → **91,7 %** ; agent 24/28 → **27/28** | à chaque question fermée, plusieurs fois par appel |
| 2 | **Modèle 1 — frustration** | frustrations transférées **3/20 → 18/20** | à chaque tour ; obligatoire (cahier des charges) |
| 3 | **Modèle 2 — intention** | texte propre : règles devant (95,7 % contre 94,6 %) ; nouveau ou bruité : modèle devant (à l'aveugle 84,9 % contre 81,6 % ; bruit 30 % : 86 % contre 83 %) | 1er tour ; filet pour les formulations imprévues |
| 4 | **Modèle 4 — prestation** | identifiée sans question 81,2 → **83,4 %** (phrases fautives) ; top-1 96,1 → 96,7 % | avec la recherche floue, quand elle hésite ou ne trouve rien |

---

## 8. Agent virtuel, LLM, agenda, escalade (WP6, WP7)

**Bibliothèques.** **anthropic** (SDK de l'API Claude : un appel par tour au plus, réponse forcée au
format JSON puis revalidée) ; `urllib` de la bibliothèque standard pour le LLM local **Ollama**
(qwen2.5:3b, gratuit, hors ligne) ; `sqlite3` (agenda et fichier patients : une réservation est une
transaction, deux patients ne peuvent pas prendre le même créneau) ; **python-dotenv** (lit le `.env` :
numéros, clé d'API, réglages `QUALIFICATION`, `REPONSES`, `PRESTATION`) ; **RapidFuzz** (nom du
patient retrouvé malgré une faute) ; `json` + `uuid` (journaux JSONL anonymisés, identifiant d'appel
aléatoire) ; `hashlib` (cache des réponses du LLM et des audios) ; **Gradio** (page web du
démonstrateur : micro, fichier ou texte).

### 8.1 Le dialogue — `agent.py`
À chaque tour, dans cet ordre : **urgence → demande d'un humain → question médicale → frustration →
phase du dialogue**. Une question d'information que la phase n'attend pas (« c'est combien ? ») reçoit la
réponse de la FAQ, avec l'objet de la conversation, puis la question en attente est reposée. Une
question n'est jamais prise pour un nom (« c'est combien ? » → avant : M. « Combien »).

| Phase | Ce qui se passe |
|---|---|
| `accueil` | 1er tour : le Routeur (urgence, frustration, qualification, FAQ, Bot), sans LLM |
| `prestation` | le Bot a hésité : le patient précise (LLM limité aux candidats du gazetteer) |
| `confirmer_mg` | proposition de médecine générale : oui → MG-01 |
| `infos` | nom → téléphone → âge → déjà venu ? → prise en charge (plusieurs à la fois possible) ; âge hors limites → humain |
| `dossier` | nom + numéro trouvés dans le fichier patients : « S'agit-il bien de ce patient ? » ; oui → âge et « déjà venu » repris |
| `securite` | 4 questions **fixes** avant certains actes (grossesse, stimulateur, allergie, anticoagulant) ; un « oui » → humain |
| `creneau` | 3 créneaux de l'agenda ; préférences comprises (« mardi à 10 h », « demain matin ») |
| `confirmation` | récapitulatif → « oui » → réservation SQLite → consignes de préparation |
| `rdv_tel` → `rdv_choix` → `rdv_action` → `annulation` | RDV existant : numéro → choix s'il y en a plusieurs → reporter ou annuler (sautée si déjà dit) |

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
| nom, âge, téléphone | **ancrage** : gardés seulement si leurs mots / chiffres sont dans la phrase ; numéro dicté chiffre par chiffre (« 7, 7, 4, … ») ou en lettres (« huit huit… », « quatre-vingt-huit… », `texte.chiffres_dictes`) accepté ; mauvais nombre de chiffres → « J'ai entendu 7 chiffres : … Il en faut huit. » ; aucun chiffre entendu → pas de confirmation audio, redemande « deux par deux », essai compté |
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
| `intention.py` | modèle 2 : qualification par un modèle | `ClassifieurIntention` · `qualifier_avec_modele` (cinq garde-fous) |
| `reponses.py` | modèle 3 : réponses aux questions fermées | `ClassifieurReponses` · `comprendre_reponse` (décision hybride) |
| `prestation.py` | modèle 4 : prestation (avec la recherche floue) | `ClassifieurPrestation.top` (k prestations les plus probables) |
| `faq.py` | RAG TF-IDF | `type_question` (prix, horaires…) · `objet_question` · `FAQ.scores` · `FAQ.repondre(question, contexte)` → `ReponseFAQ` |
| `langue.py` | français seulement | `est_dialecte` (caractères arabes, arabizi, mots du dialecte) |
| `frustration.py` | modèle 1 | `decouper` (70/15/15 par groupe) · `regle_frustration` (lexique) · `encoder` (embeddings + cache) · `DetecteurFrustration` |
| `training.py` | entraînement commun | `MLP` · `entrainer` (early stopping) · `predire_proba` · `scores` · `f1_macro` · `choisir_seuil` · `recherche_grille` |
| `bot.py` | Bot niveau 1 | `type_mot_cle` · `charger_catalogue` · `Bot.filtre_a` · `Bot.filtre_b` · `Bot.identifier` → `ResultatBot` |
| `medecins.py` | médecin demandé par son nom | `trouver_medecin` · `sans_medecin` |
| `routage.py` | 1er tour | `Routeur.router` : urgence → frustration → qualification → Bot / FAQ / agent / transfert |
| `garde.py` | filtre d'avis médical sur le texte du LLM | `contient_avis_medical` |
| `llm.py` | compréhension par tour | `SCHEMA` JSON · `LLMRegles` · `LLMClaude` · `LLMOllama` · `creer_llm` |
| `agent.py` | dialogue complet | `Agent` (ressources partagées) · `Conversation.tour` · `_dialogue` · `_comprendre` (règles, modèle 3, puis LLM) · `_reponse_fermee` · `_incertain` · `_ancrer` · une méthode `_phase_<nom>` par phase · `preference_creneau` |
| `agenda.py` | agenda SQLite + fichier patients | `creer_base` · `Agenda.creneaux_disponibles` · `creneaux_preference` · `reserver` · `annuler` · `reporter` · `patients` · `patient` (recherche floue nom + numéro) · horloge figée `maintenant` |
| `escalade.py` | catégorie, priorité, fiche | `categorie(raison)` · `fiche(...)` → `FicheTransfert` |
| `journal.py` | journaux anonymisés | `masquer` · `tranche_age` · `Journal.tour` · `Journal.fin` |
| `appel.py` | pipeline audio → audio | `Appel.tour_audio` · `tour_texte` · `_reponse_confirmation` · `_voix` |

### 10.2 `scripts/` — données, entraînement, évaluation

| Étape | Scripts |
|---|---|
| Données | `build_catalogue.py` · `build_phrases.py` · `build_frustration.py` · `build_specialites.py` · `build_intentions.py` · `build_reponses.py` · `build_prestations.py` · `build_agenda.py` · `build_emowoz.py` / `build_goemotions.py` (données externes) · `make_test_audios.py` |
| Entraînement | `train_frustration.py` · `train_intentions.py` · `train_reponses.py` · `train_prestations.py` |
| Évaluation | `eval_stt.py` · `bench_latence.py` · `eval_qualification.py` · `eval_bot.py` · `eval_routage.py` · `eval_urgence.py` · `eval_agent.py` · `eval_bruit.py` · `bilan.py` |
| Expériences | `experience_embeddings.py` · `experience_emowoz.py` · `experience_externe.py` |
| Démonstrations | `demo_wp2.py` · `demo_tts.py` · `demo_appel.py` (Gradio) · `journaux_exemple.py` |

### 10.3 `tests/` — 422 tests (pytest)
`test_wp2` (WER, qualité, porte), `test_wp3` (urgence, qualification, FAQ), `test_wp4` (Bot),
`test_wp5` (découpage, entraînement), `test_routage`, `test_agent`, `test_medecin_demande`, `test_wp7`
(journaux, escalade), `test_intention` (garde-fous du modèle 2), `test_reponses` (modèle 3 : décision
hybride et garde-fous de l'agent). Résultat actuel : 422 réussis, 0 échec (horloge de l'agenda figée dans les tests : le résultat ne dépend
plus de la date du jour).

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

1. **La sécurité se garantit par construction, pas par apprentissage** : le classifieur de spécialité
   (essayé puis retiré) choisissait un spécialiste à 0,87 de confiance ; seule une garde codée l'en
   empêchait. Les trois modèles gardés travaillent tous sous la garde des règles.
2. **Règles d'abord, LLM en secours** n'est pas qu'une économie : un LLM à chaque tour faisait moins
   bien que les règles (12/22 contre 21/22).
3. **Un score mesuré sur les données qui ont guidé les corrections ne dit rien de la suite** : chaque
   jeu jamais vu a trouvé des urgences ratées alors que le score connu était de 100 %.

---

## 13. Questions probables du jury (et réponses courtes)

- **Vos règles font 95,7 % sur la qualification : à quoi servent les modèles ?** Les règles ont été
  ajustées sur ces phrases mêmes. Sur ce qu'elles n'ont jamais vu, les modèles gagnent : qualification
  à l'aveugle 84,9 % contre 81,6 %, test interne 92,3 % contre 83,5 %, texte bruité à 30 % 86 % contre
  83 % ; réponses fermées 91,7 % contre 65 %, et l'agent réussit 27/28 appels au lieu de 24/28.
- **Un modèle peut-il prendre une décision dangereuse ?** Non, par construction : urgence et questions
  médicales restent aux règles ; aux questions de sécurité, un « non » du modèle seul ne suffit jamais
  et un doute transfère ; une annulation exige un « oui » des règles.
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
