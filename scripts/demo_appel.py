"""Étape 9 — Démonstrateur : appel simulé audio → audio (Gradio).

Le patient parle au micro (ou envoie un fichier audio, ou tape sa phrase) ; l'agent répond à
voix haute. Panneau de droite : transcription, confiance, phase, latence de chaque étape et,
en cas de transfert, la FICHE lue par l'opérateur (escalade.py). Les journaux anonymisés sont
écrits dans data/journaux/ (journal.py). Agenda : data/agenda/agenda.sqlite
(scripts/build_agenda.py). Tout est fictif.

Moteur LLM : LLM_MOTEUR dans le .env (regles · ollama · claude), voir README.
Usage : python scripts/demo_appel.py [--tts pyttsx3|gtts] [--port 7860]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")
# Modèles déjà téléchargés (étapes 3 et 6) : ne pas interroger Hugging Face à chaque démarrage
# (sans réseau, la bibliothèque réessaie pendant ~25 s). HF_HUB_OFFLINE=0 pour forcer.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import gradio as gr  # noqa: E402

from clinibot.agent import Agent  # noqa: E402
from clinibot.appel import Appel  # noqa: E402
from clinibot.journal import DOSSIER  # noqa: E402
from clinibot.langue import langues_acceptees  # noqa: E402
from clinibot.llm import creer_llm  # noqa: E402
from clinibot.stt import STTBilingue, WhisperSTT  # noqa: E402
from clinibot.tts import synthesize  # noqa: E402

ACCUEIL = ("Bonjour, vous êtes bien à la clinique. Je suis l'assistant vocal. "
           "Comment puis-je vous aider ?")


def charger(tts: str):
    t0 = time.perf_counter()
    llm = creer_llm()
    agent = Agent(llm=llm, journaux=DOSSIER)
    agent.prechauffer()
    # Extension dialecte (LANGUES=fr,darija) : la langue de chaque tour est identifiée, puis le
    # darija est transcrit par le Whisper affiné darija (stt.STTBilingue) ; sinon, français seul.
    stt = STTBilingue() if "darija" in langues_acceptees() else WhisperSTT("small")
    import numpy as np
    stt.transcribe(np.zeros(16000, dtype="float32"), already_preprocessed=True)   # préchauffe Whisper
    synthesize(ACCUEIL, engine=tts)
    print(f"Prêt en {time.perf_counter() - t0:.0f} s — moteur LLM : {llm.nom}"
          + (f" ({llm.modele})" if hasattr(llm, "modele") else "") + f" — STT : {stt.engine}")
    return agent, stt


def construire(agent: Agent, stt, tts: str) -> gr.Blocks:
    def nouvel_appel():
        appel = Appel(agent, stt, tts=tts)
        accueil = synthesize(ACCUEIL, engine=tts).path
        return appel, str(accueil), f"**Agent** : {ACCUEIL}", "Nouvel appel.", ""

    def repondre(appel: Appel, audio, texte, historique):
        if appel is None:
            appel, *_ = nouvel_appel()
        if appel.conv.e.termine:
            return appel, None, historique, "Appel terminé : cliquez sur « Nouvel appel ».", "", None, ""
        if audio:
            r = appel.tour_audio(audio)
        elif texte and texte.strip():
            r = appel.tour_texte(texte.strip())
        else:
            return appel, None, historique, "Parlez au micro, envoyez un fichier ou tapez une phrase.", "", None, ""
        a = r.details.get("audio") or {}
        entendu = r.patient if r.patient is not None else (f"« {a.get('texte', '')} » (non retenu)" if a else "")
        historique = (historique or "") + f"\n\n**Patient** : {entendu}\n\n**Agent** : {r.message}"
        lat = " · ".join(f"{k} {v:.2f} s" for k, v in r.latences.items())
        etat = [f"Phase : `{appel.conv.e.phase}` · action : `{r.action}`",
                f"Latences : {lat}"]
        if a:
            etat.append(f"Audio : {a.get('verdict')} · SNR {a.get('snr_db')} dB · confiance STT {a.get('confiance')}"
                        + (f" · langue {a['langue']}" if a.get("langue") else ""))
        if r.details.get("llm"):
            etat.append(f"LLM : {r.details['llm']} · appelé : {bool(r.details.get('appel_api'))} · "
                        f"entités : {sorted((r.details.get('entites') or {}).keys())}")
        if r.fin or r.transfert:
            etat.append(f"**Issue de l'appel : {appel.conv.issue}**")
        fiche = appel.conv.fiche.resume() if appel.conv.fiche else ""
        return (appel, str(r.audio) if r.audio else None, historique, "\n\n".join(etat), fiche, None, "")

    with gr.Blocks(title="CliniBot — appel simulé") as demo:
        gr.Markdown("# CliniBot — appel simulé (données fictives)\n"
                    "Parlez au micro, envoyez un fichier audio, ou tapez la phrase du patient. "
                    "L'agent ne donne jamais d'avis médical ; une urgence déclenche le script fixe.")
        appel = gr.State(None)
        with gr.Row():
            with gr.Column(scale=3):
                reponse = gr.Audio(label="Réponse de l'agent", autoplay=True, interactive=False)
                historique = gr.Markdown()
                micro = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Patient (micro ou fichier)")
                texte = gr.Textbox(label="… ou tapez la phrase du patient", placeholder="Je voudrais un rendez-vous…")
                with gr.Row():
                    envoyer = gr.Button("Envoyer", variant="primary")
                    nouveau = gr.Button("Nouvel appel")
            with gr.Column(scale=2):
                etat = gr.Markdown("Cliquez sur « Nouvel appel ».")
                fiche = gr.Textbox(label="Fiche de transfert (opérateur)", lines=6, interactive=False)
        sorties = [appel, reponse, historique, etat, fiche, micro, texte]
        nouveau.click(nouvel_appel, None, [appel, reponse, historique, etat, fiche])
        envoyer.click(repondre, [appel, micro, texte, historique], sorties)
        texte.submit(repondre, [appel, micro, texte, historique], sorties)
        micro.stop_recording(repondre, [appel, micro, texte, historique], sorties)
    return demo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", default="pyttsx3", choices=["pyttsx3", "gtts"],
                    help="pyttsx3 : hors ligne, rapide (défaut) ; gtts : plus naturel, réseau")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    agent, stt = charger(args.tts)
    construire(agent, stt, args.tts).launch(server_port=args.port, inbrowser=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
