"""WP2 — Politique « dégradé → confirmer, redemander, puis transférer ».

Combine la qualité audio (mesurée AVANT Whisper) et la confiance STT (APRÈS)
pour décider quoi faire du tour courant. Une échelle de « tentatives
ratées » consécutives garantit qu'on ne boucle jamais : au bout de la 3e,
le patient est transféré à un humain (cf. WP7, motif « audio inexploitable »).

    tour correct (audio ok + confiance ≥ 0.75)       → CONTINUER, compteur remis à 0
    1er tour douteux, transcription non vide         → CONFIRMER (« J'ai compris : … ? »)
    1er tour inexploitable / rien compris            → REDEMANDER
    2e tour douteux consécutif                       → REDEMANDER
    3e tour douteux consécutif                       → TRANSFÉRER

Si le patient répond « non » à une confirmation, le gestionnaire de dialogue
appelle `reject_confirmation()`, ce qui compte comme un échec.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from clinibot.audio_quality import QualityReport
from clinibot.stt import Transcription

CONF_OK = 0.75       # au-dessus : on fait confiance à la transcription
CONF_MIN = 0.40      # en dessous : transcription peu fiable
# Essais à la voix (démo) : Whisper donne 0,38 à une phrase JUSTE (« Je suis … et je ne peux pas
# respirer »). Redemander toute la phrase coûte plus qu'un « J'ai compris : … ? ». Entre
# CONF_CONFIRMER et CONF_MIN, un texte non vide est donc FAIT CONFIRMER (1er échec) au lieu d'être
# redemandé ; en dessous de CONF_CONFIRMER, ou sans texte, on redemande.
CONF_CONFIRMER = 0.15
MAX_FAILURES = 3

MSG_CONFIRM = "J'ai compris : « {text} ». Est-ce bien cela ?"
MSG_REPEAT = ("Excusez-moi, je n'ai pas bien entendu. Pouvez-vous répéter, "
              "si possible dans un endroit plus calme ?")
MSG_TRANSFER = ("Je n'arrive pas à bien vous entendre. Je vous mets en relation "
                "avec un membre de l'accueil, merci de patienter.")


# Hériter de `str` ET de `Enum` : chaque action se compare à une chaîne
# (Action.CONTINUE == "continuer") et s'écrit directement en JSON dans les journaux.
class Action(str, Enum):
    """Décision de la porte après une transcription (hérite de str : la valeur s'écrit telle quelle dans les journaux)."""
    CONTINUE = "continuer"
    CONFIRM = "confirmer"
    REPEAT = "redemander"
    TRANSFER = "transferer"


@dataclass
class GateDecision:
    """Décision prise pour un tour : action, message à lire, raisons et nombre d'échecs."""
    action: Action
    message: str | None          # texte à synthétiser (None si on continue)
    reasons: list[str] = field(default_factory=list)
    failures: int = 0


class SpeechGate:
    """Un objet par appel (il garde le compteur d'échecs consécutifs)."""

    def __init__(self, max_failures: int = MAX_FAILURES):
        """max_failures : nombre d'échecs de transcription avant le transfert à un humain."""
        self.max_failures = max_failures
        self.failures = 0

    def _fail(self, reasons: list[str], can_confirm: bool, text: str) -> GateDecision:
        """Enregistre un échec et choisit la réponse selon l'échelle confirmer → redemander → transférer."""
        self.failures += 1
        if self.failures >= self.max_failures:
            return GateDecision(Action.TRANSFER, MSG_TRANSFER, reasons, self.failures)
        # Confirmer n'est proposé qu'au 1er échec, et seulement s'il y a un texte lisible à relire.
        if self.failures == 1 and can_confirm:
            return GateDecision(Action.CONFIRM, MSG_CONFIRM.format(text=text), reasons, self.failures)
        return GateDecision(Action.REPEAT, MSG_REPEAT, reasons, self.failures)

    def before_stt(self, quality: QualityReport) -> GateDecision | None:
        """Appelé avant Whisper : si l'audio est inexploitable, on n'appelle même pas le STT."""
        if quality.verdict == "inexploitable":
            return self._fail(quality.reasons, can_confirm=False, text="")
        return None   # None = « pas d'objection, on peut transcrire »

    def after_stt(self, quality: QualityReport, stt: Transcription) -> GateDecision:
        """Appelé après Whisper : combine qualité audio et confiance de la transcription."""
        reasons = list(quality.reasons)   # copie, pour ne pas modifier la liste du rapport
        # Cas 1 : rien reconnu, ou confiance très basse.
        if not stt.text or stt.confidence < CONF_MIN:
            reasons.append(f"transcription peu fiable (confiance {stt.confidence:.2f})")
            # Texte non vide et confiance ≥ 0,15 : on préfère le faire confirmer que le redemander.
            lisible = bool(stt.text.strip()) and stt.confidence >= CONF_CONFIRMER
            return self._fail(reasons, can_confirm=lisible, text=stt.text.strip() if lisible else "")
        # Cas 2 : audio dégradé ou confiance moyenne (entre 0,40 et 0,75) → faire confirmer.
        if quality.verdict == "degrade" or stt.confidence < CONF_OK:
            if stt.confidence < CONF_OK:
                reasons.append(f"confiance moyenne ({stt.confidence:.2f})")
            if stt.low_conf_words:
                reasons.append("mots incertains : " + ", ".join(stt.low_conf_words))
            return self._fail(reasons, can_confirm=True, text=stt.text)
        # Cas 3 : tout va bien → on remet le compteur à zéro et on continue.
        self.failures = 0
        return GateDecision(Action.CONTINUE, None, reasons, 0)

    def accept_confirmation(self) -> None:
        """Le patient a répondu « oui » : la transcription est validée."""
        self.failures = 0

    def reject_confirmation(self) -> GateDecision:
        """Le patient a répondu « non » : on redemande (ou on transfère)."""
        return self._fail(["confirmation refusée par le patient"], can_confirm=False, text="")
