# Couche 4 — Le démonstrateur

← [Vue d'ensemble](00_vue_ensemble.md) · Couche du dessous : [3 — Appel audio](couche_3_appel_audio.md)

**Rôle** : la seule partie que l'on **voit**. Une page web où l'on parle au bot (micro), où l'on
envoie un fichier audio, ou bien où l'on tape une phrase. La page affiche la réponse, la joue à voix
haute, et montre ce qui s'est passé à l'intérieur (confiance de Whisper, phase, latences).

## Le fichier

| Fichier | Lignes | Bibliothèque |
|---|---|---|
| `scripts/demo_appel.py` | ≈ 130 | **Gradio** (page web en Python, sans HTML à écrire) |

Lancer : `python scripts/demo_appel.py` → http://127.0.0.1:7860 (option `--tts gtts` ou `pyttsx3`).

## Ce qu'il fait, dans l'ordre

1. **Au démarrage** (une seule fois, c'est lent) :
   - crée l'`Agent` (`agent.py`) : charge le catalogue, l'agenda, les modèles ;
   - charge Whisper (`WhisperSTT("small")`, `stt.py`) et le **préchauffe** sur une seconde de silence,
     pour que le premier vrai tour ne soit pas lent.
2. **Pour chaque appel** : crée un objet `Appel` (`appel.py`). Un appel = une conversation, avec sa
   propre mémoire (phase, nom, téléphone…).
3. **Pour chaque tour** (fonction `repondre`) :
   - audio reçu → `Appel.tour_audio(audio)` ;
   - texte tapé → `Appel.tour_texte(texte)` ;
   - affiche la réponse, joue l'audio, ajoute au panneau de droite : verdict audio, SNR, confiance,
     phase, latence de chaque étape. Si Whisper a été jugé douteux : « « … » (non retenu) ».

## Ce qu'il appelle

```
demo_appel.py
  ├─ clinibot.agent.Agent        (couche 2) — une fois
  ├─ clinibot.stt.WhisperSTT     (couche 3) — une fois
  └─ clinibot.appel.Appel        (couche 3) — un par appel, puis tour_audio / tour_texte à chaque tour
```

Il **ne contient aucune logique** du bot : il ne fait qu'afficher. Toute décision est prise plus bas.
C'est voulu : la même logique sert aux tests et aux évaluations, sans page web.

## Autres démonstrateurs (plus petits)

| Script | Montre |
|---|---|
| `scripts/demo_tts.py` | les réponses types lues par les 2 moteurs de synthèse + grille d'écoute |
| `scripts/demo_wp2.py` | un seul tour audio : qualité → Whisper → porte (utilise `speech.py`) |

## À dire au jury

- « La page n'est qu'une vitrine : si on l'enlève, le bot marche pareil dans les tests. »
- Mémoire : Whisper *small* + MiniLM + les 4 MLP tiennent en mémoire ensemble ; sur une machine
  chargée, fermer les autres programmes.
