"""Pipeline complet d'UN appel : audio du patient → audio de l'agent (cahier des charges § 4).

    audio ─► filtrage + qualité (SNR) ─► Whisper + confiance ─► porte « confirmer / redemander /
    transférer » (speech_gate.py) ─► agent (urgence, frustration, qualification, Bot, LLM, agenda)
    ─► TTS ─► audio de réponse

Règles propres à l'audio :
    - transcription douteuse (qualité dégradée ou confiance < 0,75) → « J'ai compris : … ? » ;
      « oui » → le texte part à l'agent ; « non » → on redemande ; 3 échecs → transfert
      (catégorie « audio inexploitable ») ;
    - SÉCURITÉ : si une transcription, même douteuse, contient une urgence, le script d'urgence
      passe tout de suite (on ne fait pas confirmer « il ne respire plus ») ;
    - chaque étape est chronométrée (objectif < 5 s par tour).
Le démonstrateur (scripts/demo_appel.py) et le banc de latence utilisent cette classe.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .agent import Agent, Conversation, Tour
from .audio_quality import assess, load_audio, preprocess
from .llm import LLMRegles
from .speech_gate import CONF_MIN, MSG_CONFIRM, Action, SpeechGate
from .tts import synthesize
from .urgence import detecter_urgence


_NEGATION_INITIALE = re.compile(r"^\s*(?:(?:ce n'est pas ça|ce n'est pas ca|c'est pas ça|c'est pas ca|"
                                r"pas du tout|pas ça|pas ca|merci beaucoup|merci|non|nan)[\s,.;!]*)+", re.IGNORECASE)


@dataclass
class TourAudio:
    patient: str | None              # transcription retenue (None si rien d'exploitable)
    message: str                     # texte lu par l'agent
    audio: Path | None               # fichier audio de la réponse
    action: str
    transfert: bool = False
    fin: bool = False
    details: dict = field(default_factory=dict)
    latences: dict = field(default_factory=dict)       # secondes par étape


class Appel:
    def __init__(self, agent: Agent, stt=None, tts: str = "pyttsx3", voix: bool = True):
        """stt : WhisperSTT déjà chargé (None : seulement des tours texte) ; voix=False : pas de TTS."""
        self.agent, self.stt, self.tts, self.voix = agent, stt, tts, voix
        if hasattr(stt, "nouvel_appel"):            # STT bilingue : l'état de langue est par appel
            stt.nouvel_appel()
        self.conv: Conversation = agent.conversation()
        self.gate = SpeechGate()
        self.en_attente: str | None = None       # transcription douteuse que le patient doit confirmer

    # ------------------------------------------------------------------ tours
    def tour_texte(self, texte: str) -> TourAudio:
        """Tour tapé au clavier (démo, tests) : pas de STT, mais la même réponse vocale.

        Si un tour audio attend « J'ai compris : … Est-ce bien cela ? », la réponse tapée y répond :
        « oui » → la phrase audio part à l'agent ; « non » → on redemande ; autre chose → le texte
        tapé (sûr) la remplace. Sans cela, le « oui » tapé partait à l'agent comme réponse à
        « quel âge ? », et l'âge confirmé (« 37 ») était perdu : l'agent redemandait l'âge.
        """
        t0 = time.perf_counter()
        texte = (texte or "").strip()
        if self.en_attente is not None:
            attendu, self.en_attente = self.en_attente, None
            rep = LLMRegles().extraire({"texte": texte, "champ_attendu": None}).donnees["entites"]["oui_non"]
            if detecter_urgence(texte).urgence:
                pass                                   # SÉCURITÉ : l'urgence tapée passe telle quelle
            elif rep == "oui":
                self.gate.accept_confirmation()
                texte = attendu
            elif rep == "non":
                reste = _NEGATION_INITIALE.sub("", texte).strip(" ,.;!")
                if re.search(r"[A-Za-zÀ-ÿ0-9]{2,}", reste):
                    texte = reste                      # « non, 47 » : la correction
                else:
                    d = self.gate.reject_confirmation()
                    if d.action == Action.TRANSFER:
                        t = self.conv.transferer("audio", d.message, {})
                        return self._voix(TourAudio(texte, t.message, None, t.action, True, True, t.details,
                                                    {"agent": time.perf_counter() - t0}))
                    return self._voix(TourAudio(texte, d.message, None, "redemander",
                                                latences={"agent": time.perf_counter() - t0}))
            else:
                self.gate.accept_confirmation()
        t = self.conv.tour(texte)
        return self._voix(TourAudio(texte, t.message, None, t.action, t.transfert, t.fin, t.details,
                                    {"agent": time.perf_counter() - t0}))

    def tour_audio(self, audio: str | Path | np.ndarray) -> TourAudio:
        lat = {}
        t0 = time.perf_counter()
        y = audio if isinstance(audio, np.ndarray) else load_audio(audio)
        q = assess(y)
        lat["qualite"] = time.perf_counter() - t0
        det = {"audio": {"verdict": q.verdict, "snr_db": round(q.snr_db, 1)}}

        decision = self.gate.before_stt(q)
        tr = None
        if decision is None:
            t1 = time.perf_counter()
            tr = self.stt.transcribe(preprocess(y), already_preprocessed=True)
            lat["stt"] = time.perf_counter() - t1
            det["audio"] |= {"confiance": round(tr.confidence, 2), "texte": tr.text}
            if getattr(self.stt, "engine", "").startswith("bilingue"):   # extension dialecte
                det["audio"]["langue"] = f"{tr.language} ({tr.language_prob:.2f}) → {tr.engine}"
            texte = tr.text.strip()
            # SÉCURITÉ : une urgence n'attend pas de confirmation, même si la transcription est douteuse
            if texte and detecter_urgence(texte).urgence:
                self.en_attente = None
                return self._agent(texte, det, lat)
            if self.en_attente is not None:
                return self._reponse_confirmation(texte, q, tr, det, lat)
            if self._nom_acceptable(texte, tr):
                self.gate.accept_confirmation()
                return self._agent(texte, det | {"nom_sans_confirmation": True}, lat)
            decision = self.gate.after_stt(q, tr)
        elif self.en_attente is not None:              # rien d'audible en réponse à « est-ce bien cela ? »
            self.en_attente = None

        if decision.action == Action.CONTINUE:
            return self._agent(tr.text.strip(), det, lat)
        det["audio"]["raisons"] = decision.reasons
        if decision.action == Action.CONFIRM:
            self.en_attente = tr.text.strip()
            return self._voix(TourAudio(None, decision.message, None, "confirmer_audio", details=det, latences=lat))
        if decision.action == Action.REPEAT:
            return self._voix(TourAudio(None, decision.message, None, "redemander", details=det, latences=lat))
        t = self.conv.transferer("audio", decision.message, det)
        return self._voix(TourAudio(None, t.message, None, t.action, True, True, t.details, lat))

    # ------------------------------------------------------------------ outils
    def _reponse_confirmation(self, texte: str, q, tr, det: dict, lat: dict) -> TourAudio:
        rep = LLMRegles().extraire({"texte": texte, "champ_attendu": None}).donnees["entites"]["oui_non"]
        attendu, self.en_attente = self.en_attente, None
        if rep == "non":
            # « Non, non. Ahmed Meliti. » : le « non » est suivi d'une CORRECTION ; on garde la correction
            reste = _NEGATION_INITIALE.sub("", texte).strip(" ,.;!")
            if re.search(r"[A-Za-zÀ-ÿ]{2,}", reste):
                if self._nom_acceptable(reste, tr) or self.gate.after_stt(q, tr).action == Action.CONTINUE:
                    self.gate.accept_confirmation()
                    return self._agent(reste, det | {"correction": True}, lat)
                self.en_attente = reste
                return self._voix(TourAudio(None, MSG_CONFIRM.format(text=reste), None, "confirmer_audio",
                                            details=det, latences=lat))
        if rep is None and texte:
            # ni oui ni non : le patient a REFORMULÉ. Bien transcrite, la nouvelle phrase remplace l'ancienne.
            d = self.gate.after_stt(q, tr)
            if d.action == Action.CONTINUE:
                return self._agent(texte, det | {"reformulation": True}, lat)
        if rep == "oui":
            self.gate.accept_confirmation()
            return self._agent(attendu, det | {"confirme": True}, lat)
        d = self.gate.reject_confirmation()
        if d.action == Action.TRANSFER:
            t = self.conv.transferer("audio", d.message, det)
            return self._voix(TourAudio(None, t.message, None, t.action, True, True, t.details, lat))
        return self._voix(TourAudio(None, d.message, None, "redemander", details=det, latences=lat))

    def _nom_acceptable(self, texte: str, tr) -> bool:
        """Réponse à « quel est le nom ? » : Whisper donne TOUJOURS une confiance basse aux noms
        propres qu'il ne connaît pas (« Meliti »), même bien écrits. Au-dessus du seuil « rien
        compris » (0,40), on l'accepte sans « J'ai compris : … ? » : le nom est relu au patient
        dans le récapitulatif avant la réservation."""
        return (self.conv.e.champ_attendu == "nom" and bool(texte)
                and tr is not None and tr.confidence >= CONF_MIN)

    def _agent(self, texte: str, det: dict, lat: dict) -> TourAudio:
        t0 = time.perf_counter()
        t: Tour = self.conv.tour(texte)
        lat["agent"] = time.perf_counter() - t0
        return self._voix(TourAudio(texte, t.message, None, t.action, t.transfert, t.fin,
                                    t.details | det, lat))

    def _voix(self, r: TourAudio) -> TourAudio:
        if self.voix:
            t0 = time.perf_counter()
            res = synthesize(r.message, engine=self.tts)
            r.audio = res.path
            r.latences["tts"] = time.perf_counter() - t0
        r.latences["total"] = sum(v for k, v in r.latences.items() if k != "total")
        return r
