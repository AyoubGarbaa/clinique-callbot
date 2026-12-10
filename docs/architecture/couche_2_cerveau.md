# Couche 2 — Le cerveau (le dialogue)

← [Vue d'ensemble](00_vue_ensemble.md) · Au-dessus : [3 — Appel audio](couche_3_appel_audio.md) ·
En dessous : [1 — Spécialistes](couche_1_specialistes.md)

**Rôle** : comprendre le **texte** et **mener la conversation** jusqu'au bout : rendez-vous pris,
réponse donnée, ou transfert à un humain. Elle décide **quoi demander ensuite**.

## Les fichiers

| Fichier | Rôle en une ligne | Classes / fonctions clés | Bibliothèques |
|---|---|---|---|
| `agent.py` (≈ 1 140 lignes) | le **chef** : mène tout l'appel, phase par phase | `Agent`, `Conversation.tour()`, `Etat`, `Tour` | pandas, RapidFuzz |
| `routage.py` | l'**accueil** : trie la PREMIÈRE phrase | `Routeur.router()` → `DecisionRoutage`, `consultation_citee()` | — |
| `llm.py` | extrait les informations (nom, téléphone, âge…) | `LLMRegles`, `LLMClaude`, `LLMOllama`, `creer_llm()` | anthropic, `urllib` |
| `agenda.py` | l'agenda et le fichier patients | `Agenda.creneaux_disponibles()`, `reserver()`, `annuler()`, `reporter()`, `chercher()`, `patient()` | `sqlite3`, RapidFuzz |
| `escalade.py` | la **fiche** pour l'opérateur en cas de transfert | `fiche()` → `FicheTransfert`, `categorie()` | — |
| `journal.py` | journaux **anonymisés** | `Journal.tour()`, `Journal.fin()`, `masquer()` | `json`, `uuid` |

## 1. `agent.py` — deux classes à comprendre

- **`Agent`** : créé **une fois**. Il charge ce qui est partagé : catalogue, routeur, LLM, agenda,
  modèle 3. Sa méthode `conversation()` crée une nouvelle conversation.
- **`Conversation`** : créée **à chaque appel**. Elle a sa mémoire (`Etat`) : la phase, le dossier du
  patient (`patient = {nom, telephone, age…}`), la prestation choisie, les essais ratés…

### La méthode centrale : `Conversation.tour(texte)`

Appelée à **chaque** phrase du patient. Elle renvoie un `Tour` (message, action, transfert ?, fin ?).

```
tour(texte)
 ├─ numéro attendu ? → texte.chiffres_dictes()     « huit huit… » → « 8 8… »
 ├─ dialecte ? (langue.py)                         → « je ne comprends que le français »
 ├─ phase « accueil » ? → _accueil()               → routage.py décide (1re phrase)
 └─ sinon → _dialogue()
      ├─ urgence (urgence.py)                      À CHAQUE TOUR
      ├─ question médicale (garde.py)              → refus + transfert
      ├─ frustration : lexique tout de suite ; MLP seulement 2 tours de suite
      ├─ _comprendre() : règles → modèle 3 (reponses.py) → LLM en secours
      ├─ question d'information au milieu ? → _faq_en_cours() puis on repose la question
      └─ méthode de la phase en cours : _phase_<phase>()
 ├─ journal.tour()                                 (texte masqué)
 └─ transfert ? → escalade.fiche()
```

### Les phases (la « machine à états »)

Chaque phase a sa méthode `_phase_xxx`. La phase dit **ce que l'agent attend** maintenant.

```
NOUVEAU RENDEZ-VOUS
accueil ─► (prestation : « lequel ? ») ─► (confirmer_mg : « Consultation dentaire ? » / « médecine générale ? »)
        ─► infos : nom → téléphone → âge → déjà venu ? → prise en charge
        ─► dossier : « S'agit-il bien de ce patient ? » (si connu dans le fichier patients)
        ─► securite : grossesse ? stimulateur ? allergie ? anticoagulant ? (si l'examen l'exige)
        ─► creneau : 3 créneaux proposés (agenda.py)
        ─► confirmation : récapitulatif « Je confirme ? » → agenda.reserver() → consignes → FIN

RENDEZ-VOUS EXISTANT
accueil ─► rdv_tel (numéro) ─► rdv_choix (s'il y en a plusieurs) ─► rdv_action (reporter / annuler)
        ─► annulation (« Je confirme l'annulation ? ») ou creneau (report)
```

Une question ratée est reposée par `_reposer()`, avec un **compteur** : au-delà de 2 essais, transfert.

## 2. `routage.py` — l'accueil de la première phrase

`Routeur.router(texte)` applique un **ordre fixe**, de la sécurité au confort :

```
① urgence.detecter_urgence()          → script « appelez le 190 » + transfert   (toujours 1er)
② frustration (modèle 1)              → excuses + transfert
     garde-fou : MLP seul (sans mot du lexique) + question pratique → pas de transfert
③ qualification en 4 branches         → intention.py (modèle 2, sous garde des règles)
④ selon la branche :
     nouveau_rdv    → bot.identifier()  (recherche floue + modèle 4)
     info_generale  → faq.repondre()    (+ consultation_citee : le prix selon la spécialité)
     rdv_existant   → vers l'agent
     autre          → transfert (question médicale, résultats, demande d'un humain)
     inconnue       → question fermée « un, nouveau rendez-vous ; deux, … »
```

**Pourquoi l'urgence d'abord** : une urgence ne peut donc jamais être prise pour de la frustration,
ni refusée parce qu'elle est en dialecte.

## 3. `llm.py` — « le LLM comprend, le code décide »

Trois moteurs avec **la même méthode** `extraire(entree)` → même JSON :

| Moteur | Quand | Coût |
|---|---|---|
| `LLMRegles` | toujours d'abord ; seul s'il n'y a pas de clé | gratuit, instantané |
| `LLMClaude` | secours, si `LLM_API_KEY` est remplie | ≤ 1 appel par tour, ≈ 3 % des tours |
| `LLMOllama` | secours local gratuit (qwen2.5:3b) | hors ligne, plus lent |

Tout ce que renvoie le LLM est **revalidé** par `agent._ancrer()` : un nom, un âge ou un numéro n'est
gardé que s'il apparaît **réellement** dans la phrase du patient. Dates, prix, questions de sécurité
viennent **toujours** de l'agenda, du catalogue ou de gabarits, jamais du texte du LLM.

## 4. `agenda.py` — l'agenda SQLite

- Table des créneaux (25 médecins × 21 jours) et table `patients` (clé : téléphone + nom normalisé).
- `creneaux_disponibles()` / `creneaux_preference()` : propose 3 créneaux (en tenant compte de
  « plutôt le matin », « mardi »…).
- `reserver()` est une **transaction** : deux appels ne peuvent pas prendre le même créneau.
- `Agenda(…, maintenant=…)` : horloge figée pour les tests (le résultat ne dépend pas de la date du jour).

## 5. `escalade.py` et `journal.py` — après un transfert

| Fichier | Pour qui | Contient |
|---|---|---|
| `escalade.py` → `FicheTransfert` | l'**opérateur** humain | en clair : raison, prestation, nom, téléphone, dernière phrase |
| `journal.py` → `data/journaux/*.jsonl` | les **statistiques** | masqué : `[NOM]`, `[TEL]`, `[AGE]`, tranche d'âge, jamais la valeur exacte |

## Ce qu'elle appelle, ce qui l'appelle

```
appelée par :  appel.py (couche 3), scripts/eval_agent.py, tests/test_agent.py
appelle    :  toute la couche 1 (urgence, langue, garde, qualification, intention, bot, prestation,
              faq, medecins, frustration, reponses) + texte / config
```

## Chiffres à connaître

- 28 appels scriptés : **27/28** réussis ; 9/9 transferts attendus ; 32/32 questions pièges refusées.
- LLM appelé sur ≈ **3 %** des tours ; 0 appel si pas de clé (moteur par règles).
