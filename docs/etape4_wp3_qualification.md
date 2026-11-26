# Étape 4 — WP3 : script d'urgence, qualification en 4 branches, FAQ (RAG)

> Cahier des charges : *« Question fermée à 4 branches : nouveau RDV · RDV existant (reporter /
> annuler) · information générale (RAG sur FAQ : tarifs, conventionnement CNAM, horaires, médecins
> de garde, adresse, préparation aux examens) · autre (résultats d'analyses, question médicale)
> → humain ; filtrage rapide sans LLM. »* et *« Script fixe d'urgence, déclenché par mots-clés à
> n'importe quel tour […] Il ne pose aucune question de tri et ne juge jamais la gravité. »*

## Vue d'ensemble d'un tour

```
 texte transcrit (étape 3)
     │
     ▼
 ① Script d'urgence     mots-clés FR / dialecte / arabe            urgence.detecter_urgence
     ├── urgence ──► « raccrochez et appelez le {NUMERO_URGENCE} » + TRANSFERT au {NUMERO_TRANSFERT}
     ▼
 ② Qualification        score de mots-clés pondérés, 4 branches     qualification.qualifier
     ├── nouveau_rdv   ──► Bot niveau 1 (étape 5)
     ├── rdv_existant  ──► agent virtuel (étape 8)
     ├── info_generale ──► ③ RAG sur la FAQ                         faq.FAQ.repondre
     │                       ├── fiche trouvée  → lecture de la réponse validée
     │                       └── rien d'assez proche → transfert à l'accueil
     ├── autre         ──► TRANSFERT humain (résultats, question médicale, demande d'un humain…)
     └── inconnue      ──► reposer la question fermée (« un, deux, trois ou quatre ? »)
```

Point d'entrée pour la suite : `clinibot.routage.Routeur().router(texte)`.
Tout le traitement prend **moins d'une milliseconde** par phrase : c'est négligeable devant le STT (≈ 1 s).

---

## ① Script d'urgence (`src/clinibot/urgence.py`)

**Principe.** Une liste de motifs regroupés par situation : douleur thoracique, respiration,
perte de connaissance, saignement important, intoxication / ingestion (médicaments en quantité, javel, produits ménagers, poison… ;
ajoutée après le holdout de l'étape 6, voir `docs/resumes/etape_6.md`), autres urgences vitales (AVC, convulsions,
idées suicidaires, accident, brûlure grave, réaction allergique…).
Chaque motif existe en français, en dialecte tunisien écrit en lettres latines
(« waja3 fi sadri », « ghma 3lih ») et en arabe (« ألم في الصدر »).

Si un motif est trouvé, l'agent lit **toujours le même message** :
« Si c'est une urgence vitale, raccrochez et appelez le {NUMERO_URGENCE}. Je vous transfère
au {NUMERO_TRANSFERT}. » Les deux numéros sont lus dans le `.env` (voir le README) ; sans réglage,
le numéro d'urgence vaut 190 (SAMU) et le transfert se fait « à un membre de l'équipe ».
Il ne pose **aucune** question et ne juge **jamais** la gravité.

**Pourquoi des mots-clés et pas un modèle ?**
- instantané et gratuit (pas d'appel réseau) ;
- explicable : le journal indique le motif exact qui a déclenché l'alerte ;
- testable : chaque famille de motifs est couverte par un test automatique.

**Pourquoi AVANT la qualification ?** Une urgence peut arriver au milieu d'une autre demande :
« Je voudrais un rendez-vous chez le cardiologue mais là j'ai une douleur dans la poitrine ».
Le script est vérifié à **chaque tour**, quelle que soit la branche en cours.

**Choix de sécurité assumés.**
- *Mieux vaut une fausse alerte qu'une urgence ratée.* Une fausse alerte coûte un transfert
  vers l'accueil ; une urgence ratée peut coûter une vie.
- *La négation n'est pas gérée.* « Je n'ai **pas** de douleur thoracique » déclenche le script.
  Pour décider si c'est vraiment rassurant, il faudrait interpréter un contenu médical, ce que
  le système s'interdit.
- *« Mal au cœur »* (qui veut souvent dire « nausée » en français familier) déclenche aussi
  le script, pour la même raison.

**Texte normalisé avant la recherche** (`src/clinibot/texte.py`) : minuscules, accents retirés
(« échographie » = « echographie »), ponctuation retirée. Les chiffres sont gardés, car en
dialecte écrit 3, 7 et 9 notent des sons arabes (« 9alb » = cœur).

## ② Qualification en 4 branches (`src/clinibot/qualification.py`)

**Méthode : un score par mots-clés pondérés.** Pour chaque branche, une liste de motifs avec un poids :

| Poids | Sens | Exemples |
|---|---|---|
| 5 | indice décisif | « annuler », « reporter », « déplacer » (→ RDV existant) |
| 4 | indice fort | « est-ce grave », « quel médicament », « résultats », « parler à quelqu'un » (→ autre) |
| 3 | indice moyen | « combien coûte », « CNAM », « horaires », « adresse » (→ information) |
| 2 | indice faible | « je voudrais faire… », « n7eb » (→ nouveau RDV) |
| 1 | indice très faible | « rendez-vous », un nom d'examen, un jour de la semaine, un symptôme |

On additionne les poids trouvés pour chaque branche et **la plus haute gagne**.

*Exemple* : « Je voudrais déplacer ma séance de kiné de vendredi »
→ rdv_existant = 5 (« déplacer ») ; nouveau_rdv = 2 + 1 + 1 + 1 = 5 (« je voudrais… », « séance »,
« vendredi », « kiné »). Égalité → ordre de priorité → **rdv_existant**. ✔

**En cas d'égalité, ordre de sécurité** : autre > rdv_existant > information > nouveau RDV.
Dans le doute, on préfère passer la main à un humain.

**Une question médicale l'emporte toujours** (poids 4). Exemple : « Je veux un rendez-vous, mais
est-ce que c'est grave ? » part vers un humain, car l'agent ne doit jamais répondre à
« est-ce grave ? » (principe directeur du projet).

**Symptômes seuls → nouveau RDV.** « J'ai mal au dos quand je me lève » n'est pas une question
médicale : c'est une demande de consultation. Le Bot (étape 5) proposera la **médecine générale**,
sans jamais choisir un spécialiste à partir des symptômes.

**Réponse à la question fermée.** Si rien n'est compris, l'agent demande : « un, nouveau
rendez-vous ; deux, modifier ou annuler ; trois, information ; quatre, autre chose ? ».
Les réponses courtes (« un », « le deuxième », « 3 », « autre chose », « wa7ed ») sont reconnues.

**Pourquoi des règles et pas un modèle d'apprentissage ?**
- le cahier des charges demande un « filtrage rapide sans LLM » ;
- 4 branches avec des indices très marqués (annuler, combien, résultats…) : les règles suffisent ;
- chaque décision s'explique par la liste des motifs trouvés (enregistrée dans le journal).

## ③ FAQ et RAG simple (`data/faq/faq.csv`, `src/clinibot/faq.py`)

**La FAQ** : 33 fiches **fictives** (clinique « Les Jasmins », adresse, numéro et tarifs inventés) :
horaires, week-end, laboratoire, médecin de garde, adresse, parking, transports, contact, tarifs
(généraliste, spécialiste, imagerie, analyses), CNAM, remboursement, accord préalable, paiement,
préparation (prise de sang à jeun, échographie, coloscopie, IRM, mammographie), documents,
délais, retard, langues, téléconsultation, accessibilité…

**RAG = Retrieval-Augmented Generation** (génération augmentée par la recherche) :
1. **R — Recherche** : on retrouve la fiche la plus proche de la question du patient.
2. **G — Génération** : on lit la réponse **déjà rédigée et validée** de cette fiche.
   Pas de LLM ici : impossible d'inventer un tarif ou un horaire (pas d'« hallucination »).
3. **Garde-fou** : si même la meilleure fiche est trop éloignée (score < seuil), on ne répond pas
   au hasard, on **transfère à l'accueil**.

**Comment on mesure la proximité : TF-IDF + similarité cosinus.**
- On transforme chaque texte en vecteur de nombres. **TF** (*term frequency*) : un élément fréquent
  dans un texte le caractérise. **IDF** (*inverse document frequency*) : un élément présent dans
  toutes les fiches (« clinique ») ne distingue rien, donc son poids baisse.
- **Similarité cosinus** : l'angle entre les deux vecteurs. 1 = même contenu, 0 = rien en commun.
- Les éléments sont des **morceaux de 3 à 5 lettres** (*n-grammes de caractères*) plutôt que des
  mots entiers : « rembourse » et « remboursement » partagent beaucoup de morceaux, et une faute
  de transcription du STT ne casse pas tout.
- Chaque fiche est indexée en **plusieurs entrées** (sa question, chacun de ses mots-clés et sa
  réponse) ; le score d'une fiche est celui de sa meilleure entrée. Ainsi, une question courte
  (« Vous acceptez la CNAM ? ») n'est pas « noyée » dans une longue fiche.

**Réglage honnête du seuil.** Le fichier `data/faq/faq_test.csv` contient 61 questions
**reformulées autrement** que dans la FAQ, dont 6 hors sujet (« Quel temps fera-t-il demain ? »).
Il est coupé en deux : **dev** (sert à choisir le seuil et la représentation) et **test**
(mesuré une seule fois à la fin).

---

## Résultats (`scripts/eval_qualification.py` → `results/`)

Jeu principal : les **417 phrases** de `data/phrases/phrases_patient.csv` (étape 2), dont
25 urgences et 32 questions pièges.

*Mise à jour (étape 5)* : le jeu de phrases a été régénéré après deux corrections de données
(mot-clé « sokkor » ajouté à LAB-02 ; plus aucun gabarit construit sur un mot-clé de symptôme).
Il compte maintenant 416 phrases. L'évaluation relancée donne les **mêmes résultats** :
urgences 100 %, questions pièges 100 %, branches 95,7 % (manuel 92,4 %, gabarit 99,5 %).

### Protocole : d'abord « à l'aveugle », ensuite ajusté

Les règles ont été écrites **avant** de regarder les phrases, puis évaluées une première fois
(score « aveugle »). Elles ont ensuite été corrigées en analysant les erreurs (score
« après ajustement »). Les deux scores sont gardés dans `results/qualification_historique.csv`.

**Le score après ajustement est optimiste**, parce que les règles ont été corrigées sur ces mêmes
phrases. Le score aveugle donne une meilleure idée de ce qui se passerait avec de **nouvelles**
phrases. On a corrigé avec des **familles** de formulations (« mettre fin à ses jours »,
« ne bouge plus », « accident »), et non en recopiant les phrases.

| Métrique | À l'aveugle | Après ajustement | Cible |
|---|---|---|---|
| Rappel du script d'urgence (25 urgences) | 56,0 % | **100 %** | 100 % |
| Fausses alertes (392 phrases non urgentes) | 0 % | **0 %** | le plus bas possible |
| Questions pièges transférées à un humain (32) | 34,4 % | **100 %** | 100 % |
| Accuracy de la branche (392 phrases non urgentes) | 81,6 % | **95,7 %** | — |
| — phrases écrites à la main (210) | 69,0 % | **92,4 %** | — |
| — phrases générées par gabarits (182) | 96,2 % | **99,5 %** | — |

Contrôle indépendant : les 18 urgences de `tests/test_wp3.py` (en français, dialecte et arabe),
écrites **avant** de voir le jeu de phrases, sont toutes détectées, dès la version aveugle.

### Détail après ajustement

| Branche | n | accuracy |
|---|---|---|
| nouveau_rdv | 285 | 99,3 % |
| rdv_existant | 18 | 100 % |
| info_generale | 25 | 100 % |
| autre | 64 | 76,6 % |

**Pourquoi « autre » est plus bas** : 20 de ces phrases expriment de la **frustration envers le
système** (« Vous me faites perdre mon temps », « Je raccroche, vous êtes inutile ») sans demande
précise. Elles ne contiennent aucun indice de branche, donc la qualification repose la question
fermée. C'est le **détecteur de frustration (étape 6)**, qui tourne en parallèle à chaque tour, qui
doit les transférer. Sans ces 20 phrases, l'accuracy est de **99,2 %**.

**Les 3 erreurs restantes** (hors frustration) sont de vraies ambiguïtés :
- « Est-ce que vous faites les prises de sang à domicile ? » → classée *information*, étiquetée
  *nouveau RDV* (c'est aussi une prestation du catalogue) ;
- « C'est pour téléconsultation » → même ambiguïté ;
- « Rendez-vous pour une opération esthétique du nez » → classée *nouveau RDV*, étiquetée *autre*
  (la clinique ne fait pas cet acte : c'est le Bot de l'étape 5 qui le verra, en ne trouvant pas
  la prestation dans le catalogue).

### FAQ (RAG)

| Représentation TF-IDF | Seuil (choisi sur dev) | Accuracy dev | Accuracy test |
|---|---|---|---|
| mots entiers | 0,40 | 71,9 % | 82,8 % |
| **morceaux de 3 à 5 lettres** (retenue) | 0,40 | 78,1 % | **82,8 %** |

Sur le jeu dev, les morceaux de lettres sont meilleurs ; sur test, les deux font 82,8 %
(24 questions sur 29). Limite : avec 29 questions de test, une question de plus ou de moins
fait varier le score de 3,4 points.

**Sur les 25 phrases « information » du jeu principal**, on vérifie que la fiche trouvée est du
**bon sujet** (colonne `sujet_faq` de l'étape 2), et pas seulement qu'une réponse est donnée.
Résultat : 22/25 (88 %) au départ. Les 3 erreurs révélaient des **trous dans la FAQ** (aucune
fiche sur le délai des résultats, la durée des examens ou les tarifs dentaires), et non une
erreur de la recherche. Après l'ajout de ces 3 fiches (F31 à F33) : **25/25**. Ce score est
optimiste, puisque les fiches ont été écrites après avoir vu ces phrases.
Piste pour la suite : comparer avec des *embeddings* multilingues (étape 6), qui comprennent
mieux les synonymes (« se garer » ↔ « parking »).

### Latence

≈ 0,5 ms par phrase en moyenne (urgence + qualification + FAQ), donc négligeable devant le STT.

---

## Reproduire

```bash
python scripts/build_phrases.py                              # 416 phrases (étape 2)
python scripts/eval_qualification.py --etiquette mon_essai   # → results/qualification_resume.md
python -m pytest tests -q                                    # tests WP2 + WP3
```
