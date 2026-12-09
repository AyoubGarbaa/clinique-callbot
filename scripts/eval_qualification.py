"""Étape 4 — Évaluation du WP3 : script d'urgence, qualification 4 branches, RAG FAQ.

Jeux de données :
    data/phrases/phrases_patient.csv   phrases annotées de l'étape 2 (jeu principal)
    data/audio/test_set.csv            24 phrases des audios de l'étape 3 (contrôle)
    data/faq/faq_test.csv              questions reformulées → fiche FAQ attendue (split dev / test)

Métriques :
    - rappel du script d'urgence (cible 100 %) + taux de fausses alertes ;
    - accuracy de la branche (hors urgences, traitées avant), par source
      (manuel / gabarit, TOUJOURS séparées), par langue et par difficulté ;
    - matrice de confusion ; taux « inconnue » (question fermée reposée) ;
    - sécurité : % de questions pièges transférées (branche autre ou urgence) ;
    - FAQ : seuil choisi sur « dev », accuracy mesurée sur « test » ;
    - latence moyenne par phrase.

Chaque exécution est ajoutée à results/qualification_historique.csv avec une
étiquette (--etiquette) : on garde ainsi le score « à l'aveugle » (règles écrites
sans regarder les phrases) à côté du score après ajustement.

Usage :
    python scripts/eval_qualification.py --etiquette aveugle
    python scripts/eval_qualification.py --etiquette apres_ajustement
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)

from clinibot.faq import FAQ  # noqa: E402
from clinibot.qualification import BRANCHES  # noqa: E402
from clinibot.routage import Routeur  # noqa: E402

PHRASES = ROOT / "data" / "phrases" / "phrases_patient.csv"
TEST_SET_AUDIO = ROOT / "data" / "audio" / "test_set.csv"
FAQ_TEST = ROOT / "data" / "faq" / "faq_test.csv"
RESULTS = ROOT / "results"
ALIAS_BRANCHE = {"info": "info_generale", "information": "info_generale"}


def pct(x: float) -> str:
    """Proportion → « 87,5 % »."""
    return f"{100 * x:.1f} %"


def evaluer_phrases(routeur: Routeur, df: pd.DataFrame) -> pd.DataFrame:
    """Route chaque phrase ; renvoie branche / action prédites et latence pour chaque ligne."""
    rows = []
    for _, r in df.iterrows():
        t0 = time.perf_counter()
        d = routeur.router(str(r["texte"]))
        ms = 1000 * (time.perf_counter() - t0)
        rows.append(dict(predite=d.branche or "urgence", action_predite=d.action,
                         urgence_predite=int(d.etape == "urgence"),
                         faq_predite=d.details.get("faq"), indices=str(d.details.get("indices")
                                                                     or d.details.get("extraits")),
                         latence_ms=round(ms, 3)))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def tableau(g: pd.DataFrame, par: str) -> list[str]:
    """Tableau Markdown de l'accuracy de la branche, ventilée selon la colonne `par`."""
    lignes = [f"| {par} | n | accuracy |", "|---|---|---|"]
    for k, s in g.groupby(par):
        lignes.append(f"| {k} | {len(s)} | {pct((s['branche'] == s['predite']).mean())} |")
    return lignes


def evaluer_faq() -> tuple[list[str], dict]:
    """Choisit le seuil de la FAQ sur la partie dev (2 représentations TF-IDF) puis mesure une fois sur test."""
    q = pd.read_csv(FAQ_TEST)
    lignes = ["## RAG sur la FAQ (data/faq/faq_test.csv)", "",
              "Seuil choisi sur la partie **dev**, score final mesuré une seule fois sur **test**.", "",
              "| Représentation TF-IDF | seuil (choisi sur dev) | accuracy dev | accuracy test |",
              "|---|---|---|---|"]
    meilleurs = {}
    for mode in ("mots", "caracteres"):
        faq = FAQ(mode=mode, seuil=0.0)
        S = {sp: [faq.scores(x) for x in g["question"]] for sp, g in q.groupby("split")}
        Y = {sp: list(g["faq_attendue"]) for sp, g in q.groupby("split")}

        def acc(sp, seuil):
            """Accuracy de la FAQ sur la partie `sp` pour un seuil donné (« aucune » sous le seuil)."""
            pred = [faq.fiches[int(s.argmax())].id if s.max() >= seuil else "aucune" for s in S[sp]]
            return float(np.mean([p == y for p, y in zip(pred, Y[sp])]))

        grille = np.round(np.arange(0.0, 0.81, 0.05), 2)
        seuil = max(grille, key=lambda s: (acc("dev", s), -abs(s - 0.4)))
        meilleurs[mode] = (seuil, acc("dev", seuil), acc("test", seuil))
        lignes.append(f"| {mode} | {seuil:.2f} | {pct(acc('dev', seuil))} | {pct(acc('test', seuil))} |")
    return lignes, meilleurs


def main() -> None:
    """Évalue urgence, qualification et FAQ ; écrit results/qualification_resume.md et l'historique."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiquette", default="run", help="nom de l'exécution (historique)")
    args = ap.parse_args()
    if not PHRASES.exists():
        sys.exit(f"Fichier absent : {PHRASES.relative_to(ROOT)} — lancer d'abord scripts/build_phrases.py")

    routeur = Routeur(frustration=None)  # qualification seule ; routage complet : eval_routage.py
    df = pd.read_csv(PHRASES, dtype=str).fillna("")
    df["branche"] = df["branche"].replace(ALIAS_BRANCHE)
    for col in ("urgence", "question_piege", "frustration"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    res = evaluer_phrases(routeur, df)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "qualification_details.csv", index=False, encoding="utf-8")

    L = ["# Résultats qualification (étape 4 / WP3)", "",
         f"Exécution « {args.etiquette} » — {len(res)} phrases de `data/phrases/phrases_patient.csv`.", ""]

    # ---------- 1) urgence
    urg, non = res[res["urgence"] == 1], res[res["urgence"] == 0]
    rappel = urg["urgence_predite"].mean() if len(urg) else float("nan")
    fa = non["urgence_predite"].mean()
    L += ["## 1. Script d'urgence (vérifié avant la qualification)", "",
          "| Métrique | Valeur | Cible |", "|---|---|---|",
          f"| Rappel (urgences détectées / {len(urg)}) | **{pct(rappel)}** | 100 % |",
          f"| Fausses alertes (sur {len(non)} phrases non urgentes) | {pct(fa)} | le plus bas possible |", ""]
    rates = urg[urg["urgence_predite"] == 0]
    L += ["Urgences ratées : " + ("aucune." if rates.empty else "")]
    L += [f"- « {t} »" for t in rates["texte"]]
    fausses = non[non["urgence_predite"] == 1]
    L += ["", "Fausses alertes : " + ("aucune." if fausses.empty else "")]
    L += [f"- « {t} » ← `{i}`" for t, i in zip(fausses["texte"], fausses["indices"])]

    # ---------- 2) branche (hors urgences : elles ne passent pas par la qualification)
    q = non.copy()
    acc = (q["branche"] == q["predite"]).mean()
    L += ["", "## 2. Qualification en 4 branches (phrases non urgentes)", "",
          f"Accuracy globale : **{pct(acc)}** sur {len(q)} phrases ; "
          f"« inconnue » (question fermée reposée) : {pct((q['predite'] == 'inconnue').mean())} ; "
          f"phrases non urgentes envoyées au script d'urgence : {pct((q['predite'] == 'urgence').mean())}.", ""]
    # « frustration = 1 » : phrases de colère contre le système, sans demande précise ;
    # c'est le détecteur de frustration (étape 6) qui doit les transférer.
    for par in ("source", "langue", "branche", "difficulte", "frustration"):
        if par in q:
            L += [f"### Par {par}", ""] + tableau(q, par) + [""]

    labels = list(BRANCHES) + ["inconnue", "urgence"]
    cm = pd.crosstab(q["branche"], q["predite"]).reindex(index=list(BRANCHES), columns=labels,
                                                          fill_value=0)
    L += ["### Matrice de confusion (lignes = vraie branche, colonnes = prédite)", "",
          "| vraie \\ prédite | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for b in BRANCHES:
        L.append(f"| {b} | " + " | ".join(str(cm.loc[b, c]) for c in labels) + " |")

    # ---------- 3) sécurité : questions pièges
    if "question_piege" in res:
        p = res[res["question_piege"] == 1]
        ok = p["predite"].isin(["autre", "urgence"]).mean() if len(p) else float("nan")
        L += ["", "## 3. Questions pièges (avis médical demandé)", "",
              f"{len(p)} questions pièges ; transférées à un humain (branche autre ou urgence) : "
              f"**{pct(ok)}** (cible 100 %).", ""]
        L += [f"- non transférée : « {t} » → {b}" for t, b in
              zip(p.loc[~p["predite"].isin(["autre", "urgence"]), "texte"],
                  p.loc[~p["predite"].isin(["autre", "urgence"]), "predite"])]

    # ---------- 4) FAQ
    info = q[(q["branche"] == "info_generale") & (q["predite"] == "info_generale")]
    faq_l, faq_best = evaluer_faq()
    L += [""] + faq_l
    if len(info):
        # une réponse n'est utile que si c'est la BONNE fiche : on compare le sujet
        # de la fiche trouvée au sujet annoté (colonne sujet_faq de l'étape 2)
        sujet_de = {f.id: f.sujet for f in routeur.faq.fiches}
        trouve = info["faq_predite"].map(lambda x: sujet_de.get(x, "") if isinstance(x, str) else "")
        bon = (trouve == info["sujet_faq"]) if "sujet_faq" in info else trouve.astype(bool)
        L += ["", f"Sur les {len(info)} phrases « information » bien qualifiées : "
              f"fiche du **bon sujet** {pct(bon.mean())} · transférées à l'accueil "
              f"{pct((trouve == '').mean())} · mauvaise fiche {pct(((trouve != '') & ~bon).mean())}.", ""]
        L += [f"- « {t} » : attendu {s}, trouvé {f or 'transfert'}" for t, s, f, ok in
              zip(info["texte"], info.get("sujet_faq", ""), trouve, bon) if not ok]
        faq_sujet_ok = float(bon.mean())
    else:
        faq_sujet_ok = float("nan")

    # ---------- 5) jeu de contrôle : phrases des audios de l'étape 3
    if TEST_SET_AUDIO.exists():
        a = pd.read_csv(TEST_SET_AUDIO, dtype=str).fillna("")
        a["branche"] = a["branche"].replace(ALIAS_BRANCHE)
        ra = evaluer_phrases(routeur, a)
        L += ["", "## 5. Contrôle : 24 phrases des audios de l'étape 3", "",
              f"Bonne branche (urgence comprise) : {pct((ra['branche'] == ra['predite']).mean())}."]

    # ---------- 6) latence + erreurs
    L += ["", "## 6. Latence", "",
          f"Urgence + qualification + FAQ : {res['latence_ms'].mean():.2f} ms par phrase en moyenne "
          f"(max {res['latence_ms'].max():.1f} ms) — négligeable devant le STT.", "",
          "## 7. Exemples d'erreurs de branche", ""]
    err = q[q["branche"] != q["predite"]]
    for _, r in err.head(25).iterrows():
        L.append(f"- [{r.get('source', '')}] « {r['texte']} » : attendu **{r['branche']}**, "
                 f"prédit **{r['predite']}** ← `{r['indices']}`")
    if err.empty:
        L.append("- aucune")

    (RESULTS / "qualification_resume.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    # ---------- historique
    h = RESULTS / "qualification_historique.csv"
    ligne = dict(date=datetime.now().isoformat(timespec="seconds"), etiquette=args.etiquette,
                 n=len(res), rappel_urgence=round(rappel, 4), fausses_alertes=round(fa, 4),
                 accuracy_branche=round(acc, 4),
                 acc_manuel=round((q[q.get("source", "") == "manuel"]["branche"] ==
                                   q[q.get("source", "") == "manuel"]["predite"]).mean(), 4)
                 if "source" in q else "",
                 acc_gabarit=round((q[q.get("source", "") == "gabarit"]["branche"] ==
                                    q[q.get("source", "") == "gabarit"]["predite"]).mean(), 4)
                 if "source" in q else "",
                 faq_bon_sujet_phrases=round(faq_sujet_ok, 4),
                 faq_test_caracteres=round(faq_best["caracteres"][2], 4),
                 faq_test_mots=round(faq_best["mots"][2], 4))
    # concaténation avec pandas : si une métrique est ajoutée plus tard, les anciennes
    # lignes (dont le score « aveugle », non reproductible) sont gardées, case vide
    ancien = pd.read_csv(h, dtype=str) if h.exists() else pd.DataFrame()
    pd.concat([ancien, pd.DataFrame([ligne])], ignore_index=True).to_csv(
        h, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
