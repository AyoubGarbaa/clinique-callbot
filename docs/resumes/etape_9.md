# Étape 9 — Escalade, journaux anonymisés, démonstrateur audio → audio (WP7) : résumé

## Escalade (`src/clinibot/escalade.py`)

Cahier des charges : « transfert humain à tout moment (demande, hors périmètre, question
médicale, audio inexploitable, frustration, ambiguïté, urgence) ». Chaque transfert de l'agent
porte une raison interne ; elle est ramenée à une **catégorie**, avec une **priorité** :

| Catégorie | Raisons internes | Priorité |
|---|---|---|
| urgence | script d'urgence (1er tour ou en cours de dialogue, même sur une transcription douteuse) | immédiate |
| frustration | lexique, ou MLP deux fois sans réponse | haute |
| securite_acte | « oui » à une des 4 questions fixes avant un acte | haute |
| question_medicale | branche « autre » (règles), drapeau du LLM, FAQ sans réponse | normale |
| demande | « je veux parler à quelqu'un » | normale |
| ambiguite | prestation ou réponse non comprise après 2 relances, créneaux refusés | normale |
| audio_inexploitable | 3 tours audio ratés de suite (bruit, silence, confiance < 0,40) | normale |
| faisabilite | âge hors des limites de la prestation, agenda complet sur 3 semaines | normale |
| rdv_introuvable | aucun rendez-vous à venir pour ce numéro | normale |

À chaque transfert, une **fiche** est préparée pour l'opérateur : catégorie, priorité,
prestation, informations déjà recueillies **en clair** (sinon il faudrait tout redemander) et
dernière phrase du patient. La fiche n'est **jamais** écrite dans les journaux.

## Journaux anonymisés (`src/clinibot/journal.py`)

Une ligne JSON par tour et une par fin d'appel, dans `data/journaux/AAAA-MM-JJ.jsonl`
(non versionné). Rien d'identifiant n'est écrit (loi organique n° 2004-63) :
- textes du patient **et** de l'agent (qui répète le nom dans le récapitulatif) : téléphone →
  `[TEL]`, nom connu ou introduit (« je m'appelle… », « ismi… », « au nom de… ») → `[NOM]`, âge →
  `[AGE]`, date → `[DATE]`, courriel → `[COURRIEL]` ; côté patient, **tout chiffre restant** →
  `[NUM]` (un « 40 » donné comme âge, un numéro incomplet) ;
- les **valeurs** des entités ne sont jamais écrites, seulement leurs noms ;
- fin d'appel : issue, catégorie d'escalade, prestation, nombre de tours et d'appels LLM, âge
  **par tranche de 10 ans** ; identifiant d'appel aléatoire.

Les noms des médecins (fictifs, personnel de la clinique) restent lisibles. Exemple versionné
(livrable) : `results/journaux_exemple.jsonl`, produit par `scripts/journaux_exemple.py` sur 6
appels typiques, qui **vérifie** qu'aucun nom ni numéro de patient n'y figure. Trouvé en testant :
Whisper écrit les numéros avec des virgules (« 22,111,333 ») ; le masquage et l'extraction du
téléphone les acceptent maintenant.

## Pipeline audio → audio (`src/clinibot/appel.py`)

audio → filtrage + qualité (SNR) → Whisper + confiance → porte « confirmer / redemander /
transférer » (étape 3) → agent (étapes 4 à 8) → TTS → audio. Règles propres à l'audio :
- transcription douteuse → « J'ai compris : … Est-ce bien cela ? » ; « oui » → la phrase part à
  l'agent ; « non » → on redemande ; **une reformulation bien transcrite** (ni oui ni non)
  remplace la phrase douteuse ; 3 échecs → transfert « audio inexploitable » ;
- **sécurité** : une urgence trouvée dans une transcription, **même douteuse**, déclenche le
  script tout de suite (on ne fait pas confirmer « il ne respire plus ») ;
- chaque étape est chronométrée ; les modèles sont **préchauffés** au démarrage
  (`Agent.prechauffer`) : sans cela, le 1er tour prenait 8,8 s.

Essai bout en bout (Whisper small int8 sur CPU, moteur par règles, TTS pyttsx3 ; phrases du
patient synthétisées par pyttsx3) : **3,4 s par tour en moyenne** (max 6,5 s au 1er tour), dont
Whisper ≈ 3 s, l'agent quelques dizaines de ms et le TTS ≈ 0,2 s. Un tour où le LLM local est
appelé (4 % des tours) ajoute ≈ 4 s (qwen2.5:3b) : ces tours-là dépassent l'objectif de 5 s.
La voix de synthèse est mal transcrite par Whisper (« La CNAM » à 0,25 de confiance) : la porte
redemande, puis transfère, comme prévu ; une vraie voix devrait faire mieux (à mesurer).

## Démonstrateur (`scripts/demo_appel.py`, Gradio)

`python scripts/demo_appel.py` ouvre le navigateur : le patient parle au micro, envoie un fichier
audio ou tape sa phrase ; l'agent répond à voix haute. Panneau de droite : phase, action,
latence de chaque étape, qualité audio et confiance du STT, moteur LLM utilisé et, en cas de
transfert, la fiche de l'opérateur. Le moteur LLM se choisit dans le `.env`
(`LLM_MOTEUR=regles|ollama|claude`). Testé automatiquement par le client Gradio : une
réservation complète (confirmation + consignes) et une question piège (transfert + fiche) ;
le journal écrit ne contenait ni nom ni numéro de patient.

## Tests (`tests/test_wp7.py`, 26 tests ; 282 au total)

Masquage (noms sans accents ni casse, téléphone avec +216 ou virgules, âge, dates, courriel) ;
catégories d'escalade ; **un appel complet journalisé ne contient ni le nom, ni le numéro, ni
l'âge du patient** ; la fiche de transfert est en clair mais absente du journal ; pipeline audio
avec un STT simulé : urgence douteuse sans confirmation, confirmation « oui », reformulation,
3 échecs → « audio inexploitable ».

## Reste à faire

- Enregistrer de **vrais** tours de dialogue (voix humaines) pour mesurer le pipeline audio
  au-delà de la voix de synthèse ; vidéo de démonstration (2–3 min).
- Étape 10 : évaluation complète et rapport.

## Périmètre : français seulement (décision du projet)

L'agent ne traite que le **français**. Une phrase en dialecte tunisien (arabizi) ou en arabe
(`src/clinibot/langue.py` : chiffres-lettres de l'arabizi « 3andi », « n7eb » hors heures et
ordinaux français, écriture arabe, ou deux mots courants du dialecte) reçoit « Je suis désolé, je
ne comprends que le français. Pouvez-vous reformuler… ? » ; la 2e fois, transfert (catégorie
`langue`). Mesure sur les jeux existants : **0 % des phrases françaises refusées** (416,
frustration, spécialités) ; 82 à 94 % des phrases en dialecte reconnues.

Deux exceptions de sécurité, testées **avant** la langue, dans toutes les langues :
l'**urgence** (« bouya ma ya9derch yetnaffes » → 190) et la **question médicale** (« fama dwa lel
ka7a ? » → transfert immédiat). Aucune donnée n'a été supprimée : les phrases en dialecte des jeux
d'entraînement restent ; les scores du rapport sont donnés sur le français.

Corrections issues des essais à la voix (démo) : nom propre accepté sans confirmation (Whisper
sous-estime sa confiance sur les noms inconnus) ; « Non, … » suivi d'une correction ; jour, heure
et moment demandés cherchés dans l'agenda ; texte libre du LLM jamais lu au patient ; un texte
lisible à confiance 0,15–0,40 est fait confirmer au lieu d'être redemandé ; et surtout
**« je ne peux pas respirer » n'était pas détecté** par le script d'urgence (correction 3 :
la respiration en français parlé, `results/urgence_historique.md`).
