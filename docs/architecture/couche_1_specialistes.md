# Couche 1 — Les spécialistes et les outils communs

← [Vue d'ensemble](00_vue_ensemble.md) · Au-dessus : [2 — Cerveau](couche_2_cerveau.md)

**Rôle** : chaque fichier fait **un seul petit travail** et le fait bien. Ils ne connaissent pas la
conversation : on leur donne une phrase, ils rendent une réponse. C'est pourquoi chacun a ses propres
tests, indépendants.

Trois familles : **règles de sécurité**, **compréhension** (règles + modèles), **outils communs**.

---

## A. Règles de sécurité (aucun apprentissage, volontairement)

| Fichier | Rôle | Fonction clé | Exemple |
|---|---|---|---|
| `urgence.py` | détecte une urgence vitale | `detecter_urgence(texte)` → `ResultatUrgence` | « il ne respire plus » → « raccrochez et appelez le 190 » |
| `garde.py` | détecte un avis médical (question ou réponse) | `contient_avis_medical(texte)` | « est-ce grave ? » → refus + transfert |
| `langue.py` | détecte le dialecte / l'arabe | `est_dialecte(texte)` | « n7eb maw3ed » → « je ne comprends que le français » |
| `qualification.py` | les **règles** des 4 branches | `qualifier(texte)` → `Qualification` | « je veux annuler » → rdv_existant |

**Pourquoi des règles et pas un modèle ici** : instantanées, explicables (le journal dit quel motif a
déclenché), et testables à 100 %. Un modèle peut rater une urgence ; une liste de motifs vérifiée ne
change pas d'avis.

---

## B. Compréhension : règles + modèles

### Sans modèle neuronal

| Fichier | Rôle | Fonction clé | Bibliothèque |
|---|---|---|---|
| `bot.py` | trouve la **prestation** dans le catalogue | `Bot.identifier(texte)` → `ResultatBot` | RapidFuzz |
| `faq.py` | trouve la **fiche** de la FAQ et lit sa réponse validée | `FAQ.repondre(question, contexte, consultation)` | scikit-learn (TF-IDF) |
| `medecins.py` | reconnaît un médecin demandé par son nom | `trouver_medecin(texte)` | RapidFuzz |

`bot.py` : mots-clés du catalogue comparés en **flou** (« cardiologe » ≈ « cardiologue ») ; un
mot-clé de **symptôme** n'est jamais un mot-clé de recherche. Symptômes seuls : avec `ORIENTATION=mg`,
médecine générale ; avec `ORIENTATION=specialiste` (défaut), un organe précis donne la spécialité par une
table de règles (`ORIENTATION_SYMPTOMES` : dents → DEN, peau → DER…), puis le modèle 4 choisit la première
consultation de cette spécialité (`consultation_orientee()`), toujours confirmée par le patient.

### Les 4 modèles neuronaux

Tous ont la **même forme** : phrase → MiniLM gelé (384 nombres) → petit MLP → probabilités.
Tous sont **sous la garde des règles** : aucun ne décide seul d'une action risquée.

| Fichier | Modèle | Question | Utilisé par | Garde des règles |
|---|---|---|---|---|
| `frustration.py` | **M1** | le patient est-il agacé par le bot ? | `routage.py`, `agent.py` | le lexique transfère tout de suite ; le MLP seul seulement 2 tours de suite, jamais sur une question pratique |
| `intention.py` | **M2** | que veut-il ? (4 branches) | `routage.py` | 5 garde-fous : seules les règles peuvent transférer… |
| `reponses.py` | **M3** | oui / non / incertain / autre ? | `agent.py` | un « non » du modèle seul refusé aux questions de sécurité… |
| `prestation.py` | **M4** | quelle prestation (181) ? | `bot.py` | ne réserve jamais seul : « S'agit-il bien de … ? » |

**Le lien caché** : `intention.py`, `reponses.py` et `prestation.py` importent `frustration.py`.
Pas pour la frustration : ce fichier contient aussi **`encoder()`** (MiniLM, avec cache) et
**`decouper()`** (découpage train / validation / test par groupe), partagés par les 4 modèles.

```
                    training.py  (recette du MLP : entraîner, grille, seuil, métriques)
                         ▲
                         │ importé par les 4
   ┌──────────────┬──────┴───────┬───────────────┐
frustration.py  intention.py  reponses.py   prestation.py
(M1 + encoder()   (M2)  │        (M3)          (M4)
 + decouper())          │
   ▲  ▲  ▲              └─► qualification.py (les règles qui le gardent)
   └──┴──┴── encoder() importé par M2, M3, M4
```

Chaque fichier de modèle fait la même chose au démarrage : `torch.load("models/<modèle>_mlp.pt")` →
recrée le `MLP` de `training.py` avec les mêmes couches → charge les poids → lit le **seuil** choisi
pendant l'entraînement.

---

## C. Outils communs (utilisés par presque tout le monde)

| Fichier | Rôle | Fonctions clés | Qui l'utilise |
|---|---|---|---|
| `texte.py` | nettoyer le texte | `normaliser()` (minuscules, sans accents ni ponctuation), `compiler()` (regex de mots-clés), `chiffres_dictes()` (« huit huit » → « 8 8 ») | **presque tous** les fichiers |
| `training.py` | la recette des MLP | `MLP`, `entrainer()` (early stopping), `recherche_grille()` (108 configs), `choisir_seuil()`, `f1_macro()` | les 4 modèles + `scripts/train_*.py` |
| `config.py` | lire le `.env` | `lire()`, `numero()` (refuse un numéro mal formé) | `urgence.py`, `llm.py`, `routage.py`, `agent.py` |

`normaliser()` est le point de départ de presque toutes les règles :

```
« Bonjour, j'AI une Douleur thoracique ! »  →  « bonjour j ai une douleur thoracique »
```

Ainsi une faute d'accent ou de majuscule ne fait jamais rater une urgence.

---

## Qui dépend de qui (imports réels)

```
urgence ──► config, texte          bot ──────► texte
langue ───► texte                  faq ──────► texte
garde ────► texte                  medecins ─► texte
qualification ─► texte             frustration ─► texte, training
intention ─► qualification, frustration, training, bot
reponses ──► frustration, training
prestation ► frustration, training
texte, training, config ─► (rien du projet : ce sont les fondations)
```

Les fondations (`texte`, `training`, `config`) n'importent **rien** du projet : on peut les tester
seules, et une erreur ailleurs ne peut pas les casser.

## Chiffres à connaître

| Composant | Résultat |
|---|---|
| Urgences (`urgence.py`) | 100 % rappel après corrections, 0 fausse alerte sur 392 phrases |
| Bot (`bot.py`) | top-1 **98,5 %** sur les phrases écrites à la main ; symptômes → spécialiste **0 %** |
| M1 frustration | F1 **0,88** sur un jeu jamais vu |
| M2 intention (hybride) | **94,6 %** sur 391 phrases ; pièges 32/32 |
| M3 réponses (hybride) | **91,7 %** contre 65 % pour les règles seules |
| M4 prestation (avec le flou) | identifiée sans question 81,2 → **83,4 %** (phrases fautives) |
