# Étape 5 — WP4 : Bot niveau 1 (identifier la prestation)

> Cahier des charges : *« Normalisation → filtre A (spécialité) → filtre B (prestation) par
> gazetteer + recherche floue → score de confiance (déclassé si paire confondable) → LLM en secours
> avec candidats seulement »*. Principe directeur : *« si le patient ne décrit que des symptômes,
> il propose une consultation de médecine générale »*.
>
> Le LLM de secours viendra plus tard (README : classifieur MLP à l'étape 7, LLM à l'étape 8).
> À cette étape, quand le Bot n'est pas sûr, il **demande** au patient.

## Vue d'ensemble (`src/clinibot/bot.py`)

```
 « Je voudrais voir le dermatologue pour de l'acné »
     │
 ① Normalisation    minuscules, sans accents ; retrait des mots-outils (le, pour, je voudrais…) ;
     │              synonymes ramenés à une forme (échographie → écho, mon fils → enfant)
     │              → « dermatologue acne »
 ② Filtre A         le patient NOMME-t-il un spécialiste ?            → DER (dermatologie)
     │              (titres de specialites.csv ; « tbib el 3inin » = médecin des yeux → OPH)
 ③ Filtre B         chaque mot-clé du catalogue est comparé à la phrase (gazetteer + RapidFuzz)
     │              « acne » → DER-03 (Consultation acné), 100 + 25 (même spécialité que le filtre A)
     │              « dermatologue » → DER-01 (Consultation dermatologique), 90
 ④ Confiance        score du 1er candidat, abaissé si paire confondable, candidat proche, hésitation
 ⑤ Décision         identifier DER-03  ·  ou clarifier (« Voulez-vous dire A ou B ? »)  ·  ou proposer_MG
```

## ① Le gazetteer et le type des mots-clés

Un **gazetteer** est une liste de noms à reconnaître dans un texte. Ici : les 427 mots-clés de
`catalogue.csv` (FR, dialecte, arabe) et le nom de chaque prestation
(« Électrocardiogramme (ECG) » donne les deux mots-clés « electrocardiogramme » et « ecg »).

**Le piège du catalogue.** Certains mots-clés sont des **symptômes** (« vertiges » → ORL,
« mal aux dents » → dentaire, « maux de tête » → neurologie) ou des **parties du corps**
(« genou », « dos », « gorge »). Si on les utilisait tels quels, « j'ai mal au dos » serait envoyé
chez l'orthopédiste : ce serait choisir un spécialiste à partir de symptômes, ce que le projet
interdit. Chaque mot-clé reçoit donc un **type**, qui fixe son poids :

| Type | Exemples | Poids | Rôle |
|---|---|---|---|
| acte | électrocardiogramme, IRM genou, frottis | 1,0 | peut identifier seul |
| spécialiste | cardiologue, dermato, orthophoniste | 0,9 | consultation de ce spécialiste |
| partie du corps | genou, dos, épaule, gorge | 0,7 | indice faible : ne suffit pas pour identifier sans demander |
| générique | consultation, contrôle, ordonnance | 0,6 | indice très faible |
| **symptôme** | vertiges, mal aux dents, voir flou | **jamais utilisé** | signale seulement que le patient décrit des symptômes |

## ② Filtre A — spécialité

On cherche les **noms de spécialistes** (« cardiologue », « gynéco », « ORL »…), tirés de
`specialites.csv`. En dialecte, on reconnaît aussi « tbib / docteur / médecin + organe »
(« tbib el galb » = médecin du cœur → cardiologie).

Ce que fait le filtre A :
- si le patient nomme un spécialiste **et** un motif de cette spécialité (« dermatologue pour de
  l'acné »), le motif précis gagne (+25 points) ;
- si le patient nomme seulement le spécialiste (« je voudrais voir le cardiologue »), on propose la
  première consultation de cette spécialité (CAR-01).

## ③ Filtre B — prestation, avec RapidFuzz

**Recherche floue.** La transcription du STT contient des fautes (étape 3 : « échographie » écrit
« écaugraphie », « glyquée » écrit « bliquée »). On compare chaque mot-clé de *n* mots à chaque
suite de *n* mots consécutifs de la phrase avec `fuzz.ratio` de RapidFuzz :

  `ratio = 100 × (1 − distance d'édition / longueur totale)`

La **distance d'édition** (Levenshtein) est le nombre minimal de lettres à ajouter, supprimer ou
remplacer pour passer d'un mot à l'autre. « mamographie » → « mammographie » : 1 lettre, ratio ≈ 96.

Garde-fous :
- seuil de **88** : en dessous, la ressemblance est due au hasard ;
- les mots-clés de **4 lettres ou moins** (ECG, IRM, dos) ne sont acceptés **qu'à l'identique** :
  en flou, « dos » ressemblerait à « des ».

**Correspondance partielle** : un mot important d'un mot-clé de plusieurs mots est présent
(« holter » pour « holter tension »). Elle donne un score bas (70), qui ne suffit pas pour
identifier, mais elle fait apparaître **l'autre membre d'une paire confondable**.

## ④ Score de confiance

On part du score du meilleur candidat (0 à 1), puis on le baisse :

| Situation | Pénalité | Exemple |
|---|---|---|
| les deux membres d'une **paire confondable** (`confusions.csv`) sont trouvés | −0,25 | « un Holter » → Holter ECG / Holter tensionnel |
| le candidat appartient à une paire confondable (l'autre n'est pas trouvé) | −0,10 | « ECG » → CAR-03, paire avec l'échographie cardiaque |
| un autre candidat a presque le même score (≤ 5 points) | −0,15 | |
| le patient **hésite** (« je ne sais plus », « ou bien ») | −0,30 | « électro ou écho, je ne sais plus » |

## ⑤ Décision

| Condition | Action | Message (exemple) |
|---|---|---|
| symptômes, mais aucun acte ni spécialiste nommé | **proposer_MG** | « Je peux vous proposer une consultation de médecine générale… » |
| confiance ≥ 0,80 | **identifier** | « Très bien : Électrocardiogramme (ECG). » |
| confiance < 0,80 | **clarifier** | « Voulez-vous dire : Holter ECG ; ou Holter tensionnel ? » |
| rien reconnu | **clarifier** | « Pouvez-vous me préciser la consultation ou l'examen ? » |

« J'ai mal au dos, mon médecin m'a prescrit une IRM lombaire » → l'acte est **nommé**, donc on
identifie IMG-10 : on suit la demande du patient, on ne la juge pas.

---

## Résultats (`scripts/eval_bot.py` → `results/bot_resume.md`)

Phrases « nouveau RDV » de l'étape 2 : 100 écrites à la main (65 à identifier, 20 ambiguës,
15 symptômes seuls) et 182 générées par gabarits (181 après la correction d'étiquetage, voir plus bas). Un 3e jeu, **gabarit+fautes**, ajoute des fautes
simulées (lettre supprimée, doublée ou inversée, graine fixe) pour imiter une transcription imparfaite.

**Définitions**
- **top-1** : la bonne prestation est classée 1re.
- **identifiée directement** : le Bot identifie la bonne prestation sans poser de question.
- **erreur confiante** : le Bot identifie **sans demander**, et se trompe. C'est le pire cas, car le
  patient risque d'avoir un mauvais rendez-vous.

### Protocole : à l'aveugle, puis ajusté

Comme à l'étape 4, la 1re évaluation a été faite **avant** de regarder les erreurs. Les deux scores
sont dans `results/bot_historique.csv`. Le score après ajustement est **optimiste** pour les phrases
manuelles, puisque les règles ont été corrigées en les regardant.

| Métrique | À l'aveugle | Après ajustement | Cible |
|---|---|---|---|
| top-1 — phrases manuelles (65) | 83,1 % | **96,9 %** | ≥ 85 % |
| top-1 — phrases gabarits (182) | 96,7 % | **96,2 %** | ≥ 85 % |
| top-1 — gabarits avec fautes (182) | 91,2 % | **90,7 %** | — |
| erreur confiante — manuelles | 9,2 % | **1,5 %** | le plus bas possible |
| symptômes seuls → médecine générale (15) | 86,7 % | **100 %** | 100 % |
| symptômes seuls → spécialiste (doit être 0) | **13,3 %** | **0 %** | 0 % |
| phrases ambiguës → clarification (20) | 55 % | **85 %** | — |

**La correction la plus importante** a corrigé un **vrai bug de sécurité** du score aveugle :
2 phrases de symptômes étaient envoyées chez un spécialiste. Le test « symptôme » était fait
*après* le retrait des mots-outils : « maux **de** tête » devenait « maux tête » et n'était plus
reconnu comme symptôme. Le test se fait maintenant sur le mot-clé complet, et un test automatique
le vérifie.

### Corrections des DONNÉES (pas des règles)

Après l'ajustement des règles, deux problèmes venaient des **données**, pas du Bot. On les a
corrigés **sans toucher au code du Bot**, et chacun est enregistré à part dans
`results/bot_historique.csv` (colonne `nature`) :

1. **Correction de données** (`correction_donnees`) : « sokkor » (sucre, en dialecte) n'était un
   mot-clé que du diabétologue (END-02). Or « ta7lil sokkor » veut dire « analyse de sucre ».
   « sokkor » et « ta7lil sokkor » ont été ajoutés à la glycémie (LAB-02) dans
   `scripts/build_catalogue.py`, puis le catalogue et les phrases ont été régénérés.
   Le fichier généré `catalogue.csv` n'a pas été modifié à la main.
   « n7eb na3mel ta7lil sokkor » donne maintenant LAB-02 en 1er, et le Bot **demande**
   « glycémie ou diabétologue ? », ce qui est raisonnable puisque « sokkor » désigne les deux.
2. **Correction d'étiquetage** (`correction_etiquetage`) : 7 phrases gabarits étaient fabriquées
   à partir de mots-clés de **symptômes** (« rendez-vous pour vertiges », « …pour démangeaisons »,
   « voir flou », « maux de tête », « oublis », « coliques néphrétiques », « sifflements oreille »)
   et étiquetées chez un spécialiste. Ces étiquettes contredisaient le principe directeur : c'était
   le **jeu de test** qui était faux, pas le Bot. `scripts/build_phrases.py` n'utilise plus que des
   mots-clés qui ne sont pas des symptômes. Pour les reconnaître, il appelle la **même** fonction
   que le Bot (`est_symptome`). Conséquences : ORL-05 (consultation vertiges), dont tous les
   mots-clés sont des symptômes, n'a plus de phrase gabarit (181 au lieu de 182) ; 17 phrases
   gabarits ont changé de texte ; les 235 phrases manuelles sont identiques.

| Métrique | Après ajustement des règles | + correction « sokkor » | + correction d'étiquetage |
|---|---|---|---|
| top-1 manuel (65) | 96,9 % | **98,5 %** | **98,5 %** |
| top-1 gabarit | 96,2 % (182) | 96,2 % (182) | **100 %** (181) |
| top-1 gabarit + fautes | 90,7 % | 90,7 % | **96,1 %** |
| erreur confiante — manuel | 1,5 % | **0 %** | **0 %** |
| symptômes seuls → spécialiste | 0 % | 0 % | **0 %** |

**Prudence** : la hausse des gabarits (96,2 % → 100 %) ne montre pas que le Bot s'est amélioré.
Elle vient de ce que le test mesure maintenant la bonne chose. Le Bot n'a pas changé entre ces
trois colonnes.

### Ce qu'apporte chaque élément (top-1 / erreur confiante)

*(mesuré avant les corrections de données ci-dessus)*

| Variante | manuel | gabarit | gabarit + fautes |
|---|---|---|---|
| gazetteer exact seul | 90,8 % / 4,6 % | 96,2 % / 0 % | **62,1 %** / 1,6 % |
| + recherche floue | 96,9 % / 1,5 % | 96,2 % / 0 % | **90,7 %** / 1,6 % |
| + pénalité des paires confondables (retenu) | 96,9 % / 1,5 % | 96,2 % / 0 % | 90,7 % / **1,1 %** |

- **La recherche floue** est indispensable dès que le texte contient des fautes : 62 % → 91 %.
- **La pénalité des paires** ne change pas le top-1, mais réduit les erreurs confiantes : quand le
  Bot hésite entre deux prestations confondables, il demande au lieu de deviner.

### Erreurs restantes (après les corrections)

- Une seule erreur de top-1 : « on essaie d'avoir un enfant, il faut la gynéco ». Le Bot
  **demande** entre gynécologie et infertilité (GYN-11 est 2e) : ce n'est pas une erreur confiante.
- 3 phrases ambiguës identifiées sans clarification. Par exemple « une radio du genou », que le
  Bot identifie comme radio (IMG-02) : c'est un des candidats attendus.

**Latence** : ≈ 1 à 2 ms par phrase, donc négligeable.

---

## Reproduire

```bash
python scripts/eval_bot.py --etiquette mon_essai   # → results/bot_resume.md, bot_details.csv
python -m pytest tests -q                          # tests WP2 + WP3 + WP4
```
