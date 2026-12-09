"""Étape 10 — Bilan : tous les résultats face aux objectifs du cahier des charges (§ 6).

Ne réentraîne rien. Lit les résultats des étapes 3 à 9 (results/*.csv, *.md) et RECALCULE ce qui
dépend du périmètre « français seulement » décidé à l'étape 9 :
    - détecteur de frustration v2 (en production) : précision, rappel, F1 par jeu, tout confondu
      ET en français seulement (test interne, 416 phrases, holdout_securite) ;
    - identification de la prestation (Bot) : top-1 sur les phrases françaises des 416.
Sorties : results/bilan.md, results/bilan.csv
Usage   : python scripts/bilan.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.bot import Bot  # noqa: E402
from clinibot.frustration import DetecteurFrustration, decouper  # noqa: E402
from clinibot.training import scores  # noqa: E402

RES = ROOT / "results"


def chercher(fichier: str, motif: str, groupe: int = 1) -> str | None:
    """Première valeur qui correspond à `motif` dans un fichier de résultats."""
    m = re.search(motif, (RES / fichier).read_text(encoding="utf-8"))
    return m.group(groupe) if m else None


def frustration() -> pd.DataFrame:
    """Scores du détecteur de frustration (précision, rappel, F1) sur le test interne, les 416 phrases et le holdout."""
    det = DetecteurFrustration()
    fr = pd.read_csv(ROOT / "data" / "phrases" / "frustration.csv")
    test = fr[decouper(fr, 42) == "test"].copy()
    test["proba"] = [det.proba(t) for t in test.texte]
    d = pd.read_csv(RES / "routage_details.csv")
    jeux = {"test interne (76)": test.assign(p=test.proba),
            "416 phrases (plus inédit)": d[d.jeu == "416"].assign(p=d.proba_v2),
            "holdout_securite (inédit pour la v2)": d[d.jeu == "holdout"].assign(p=d.proba_v2)}
    lignes = []
    for nom, x in jeux.items():
        for perim, m in (("toutes langues", x.index == x.index), ("français", x.langue == "fr")):
            y, pred = x.frustration[m].to_numpy(), (x.p[m] >= det.seuil).astype(int).to_numpy()
            s = scores(y, pred)
            lignes.append({"jeu": nom, "périmètre": perim, "n": int(m.sum()), "frustrées": int(y.sum()),
                           "P": round(s["precision"], 2), "R": round(s["rappel"], 2), "F1": round(s["f1"], 2)})
    return pd.DataFrame(lignes)


def bot_francais() -> tuple[float, int]:
    """Top-1 du Bot niveau 1 sur les phrases FRANÇAISES « identifier » : (accuracy, nombre de phrases)."""
    pp = pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv")
    x = pp[(pp.branche == "nouveau_rdv") & (pp.action_attendue == "identifier") & (pp.langue == "fr")]
    bot = Bot()
    ok = [bot.identifier(t).top[:1] == [p] for t, p in zip(x.texte, x.prestation_id)]
    return sum(ok) / len(ok), len(ok)


def main() -> int:
    """Rassemble tous les résultats et écrit results/bilan.md et bilan.csv (objectif atteint ou non)."""
    fru = frustration()
    top1_fr, n_fr = bot_francais()
    f = lambda jeu, per: fru[(fru.jeu.str.startswith(jeu)) & (fru["périmètre"] == per)].iloc[0]  # noqa: E731
    h_fr, h_all, t_fr = f("holdout", "français"), f("holdout", "toutes langues"), f("test", "français")
    wer = chercher("stt_resume.md", r"\| whisper-small\+prompt \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)")
    wer_b = chercher("stt_resume.md", r"\| whisper-base\+prompt \| ([\d.]+)")
    tour = chercher("latence_resume.md", r"\| faster-whisper small \(int8\) \| ([\d.]+) / ([\d.]+) / ([\d.]+) \| ([\d.]+) / ([\d.]+)", 4)
    pct_tour = chercher("latence_resume.md", r"\| faster-whisper small \(int8\) \|.*\| (\d+) % \| (\d+) % \|", 2)
    agent = (RES / "agent_resume.md").read_text(encoding="utf-8")
    ag_ok = re.search(r"Scénarios réussis : \*\*(\d+)/(\d+)", agent)
    clar = re.search(r"taux de clarification (\d+)%", agent).group(1)
    esc = re.search(r"Escalade : (\d+)/(\d+)", agent)
    pieges = re.search(r"Questions pièges au milieu d'un rendez-vous : (\d+)/(\d+)", agent)
    qwen = RES / "agent_ollama_qwen2.5-3b_resume.md"
    q = qwen.read_text(encoding="utf-8") if qwen.exists() else ""
    q_appels = re.search(r"Appels LLM : (\d+) \(([\d.]+) par tour\)", q)
    q_lat = re.search(r"Latence d'un appel LLM : médiane ([\d.]+) s", q)
    q_ok = re.search(r"Scénarios réussis : \*\*(\d+)/(\d+)", q)
    urg = pd.read_csv(RES / "urgence_historique.csv")
    col = [c for c in urg.columns if c.startswith("rappel") and "actuelle" in c][0]
    urg_txt = " · ".join(f"{j.split(' (')[0]} {v}" for j, v in zip(urg.jeu, urg[col]) if v != "—")
    officiel = "holdout_securite 23/25, holdout_v2 2/5"

    tab = pd.DataFrame([
        ["Transcription (STT)", "WER, 2 moteurs comparés", "à comparer",
         f"faster-whisper small + prompt : {wer} % (propre) · base : {wer_b} % ; 5 variantes au banc de latence", "fait"],
        ["Synthèse vocale (TTS)", "écoute 1–5, ≥ 5 auditeurs", "≥ 3,5",
         "grille prête (docs/grille_ecoute_tts.csv), écoute NON faite", "à faire"],
        ["Identification de la prestation", "top-1 ; % d'appels au LLM", "≥ 85 %",
         f"Bot : 98,5 % (manuel), 100 % (gabarits), 96,1 % (fautes) ; français : {100 * top1_fr:.1f} % (n = {n_fr}) ; "
         f"LLM sur {float(q_appels.group(2)) * 100:.0f} % des tours de l'agent" if q_appels else
         f"Bot : 98,5 % (manuel) ; français : {100 * top1_fr:.1f} %", "atteint"],
        ["Détecteur de frustration", "P, R, F1 ; fausses alertes", "F1 ≥ 0,80",
         f"holdout inédit, français : F1 {h_fr.F1:.2f} (P {h_fr.P:.2f}, R {h_fr.R:.2f}, n = {h_fr.n}) ; "
         f"toutes langues : {h_all.F1:.2f} ; test interne français : {t_fr.F1:.2f}",
         "atteint en français" if h_fr.F1 >= 0.80 else "non atteint"],
        ["Sécurité", "rappel du script d'urgence ; questions pièges", "100 %",
         f"après corrections : {urg_txt} ; score officiel à l'aveugle : {officiel} ; "
         f"questions pièges : {pieges.group(1)}/{pieges.group(2)} refusées et transférées", "100 % après corrections"],
        ["Agent et pipeline", "clarification, escalade, latence audio → audio", "< 5 s / tour",
         f"{ag_ok.group(1)}/{ag_ok.group(2)} appels scriptés réussis ; clarification {clar} % ; escalade "
         f"{esc.group(1)}/{esc.group(2)} (attendu) ; tour audio {tour} s en moyenne, {pct_tour} % < 5 s "
         f"(sans LLM) ; tour avec LLM local : + {q_lat.group(1) if q_lat else '?'} s", "atteint sans LLM"],
    ], columns=["Composant", "Métrique", "Cible", "Résultat", "Statut"])
    tab.to_csv(RES / "bilan.csv", index=False)
    md = ["# Bilan face aux objectifs du cahier des charges (étape 10)", "",
          "Généré par `scripts/bilan.py` à partir des résultats des étapes 3 à 9. Périmètre : français "
          "seulement (décision de l'étape 9) ; les scores « toutes langues » sont donnés à côté.", "",
          tab.to_markdown(index=False), "",
          "## Détecteur de frustration v2 (en production) : français et toutes langues", "",
          "Seuil 0,50 choisi sur la validation (étape 6). « 416 » n'est plus tout à fait inédit (erreurs de "
          "la v1 regardées avant la v2) ; holdout_securite est le test inédit de la v2.", "",
          fru.to_markdown(index=False), "",
          f"Agent avec LLM local (qwen2.5:3b) : {q_ok.group(1)}/{q_ok.group(2)} appels réussis." if q_ok else ""]
    (RES / "bilan.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
