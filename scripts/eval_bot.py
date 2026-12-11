"""Étape 5 — Évaluation du Bot niveau 1 (filtre A + filtre B + confiance + clarification).

Jeu : phrases « nouveau_rdv » de data/phrases/phrases_patient.csv dont l'action attendue est
identifier, clarifier ou proposer_MG (les phrases de frustration, à transférer, sont exclues :
c'est le rôle du détecteur de l'étape 6).

Trois jeux, TOUJOURS rapportés séparément :
    manuel           phrases écrites à la main (variées, difficiles)
    gabarit          phrases générées depuis les mots-clés du catalogue (faciles)
    gabarit+fautes   mêmes phrases avec des fautes simulées (lettre supprimée, doublée
                     ou échangée, comme une transcription STT imparfaite ; graine fixe)

Métriques :
    top-1 / top-3        la bonne prestation est-elle 1re / dans les 3 premières ?
    identifiée direct    action = identifier ET bonne prestation (aucune question posée)
    erreur confiante     action = identifier ET MAUVAISE prestation (le pire cas)
    clarification        % de phrases où le Bot pose une question
    filtre A             bonne spécialité en 1re position
    symptômes seuls      % orientés vers la médecine générale ; % orientés vers un
                         spécialiste (doit être 0 : principe directeur)
    phrases ambiguës     % où le Bot clarifie ; % où le top-1 est l'un des candidats attendus

Variantes comparées : gazetteer exact seul · + recherche floue · + pénalité des paires ·
gazetteer exact + classifieur de prestation (modèle 4, à la place de la recherche floue).
Le Bot évalué en détail (sections 1 à 3) est celui du pipeline : --moteur modele (défaut si le
modèle 4 est entraîné) ou flou.
Historique : results/bot_historique.csv (--etiquette).

Usage : python scripts/eval_bot.py --etiquette aveugle
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)

from clinibot.bot import Bot  # noqa: E402

PHRASES = ROOT / "data" / "phrases" / "phrases_patient.csv"
RESULTS = ROOT / "results"


def pct(x: float) -> str:
    """Proportion → « 87,5 % » (tiret si la valeur manque)."""
    return "—" if pd.isna(x) else f"{100 * x:.1f} %"


def ajouter_fautes(texte: str, rng: random.Random, taux: float = 0.5) -> str:
    """Une faute dans ~la moitié des mots de ≥ 6 lettres : suppression, doublement ou
    inversion de deux lettres (erreurs typiques d'une transcription approximative)."""
    mots = texte.split()
    for i, m in enumerate(mots):
        if len(m) >= 6 and m.isalpha() and rng.random() < taux:
            j = rng.randrange(1, len(m) - 2)
            op = rng.choice(("suppr", "double", "inverse"))
            if op == "suppr":
                m = m[:j] + m[j + 1:]
            elif op == "double":
                m = m[:j] + m[j] + m[j:]
            else:
                m = m[:j] + m[j + 1] + m[j] + m[j + 2:]
            mots[i] = m
    return " ".join(mots)


def evaluer(bot: Bot, df: pd.DataFrame) -> pd.DataFrame:
    """Passe chaque phrase au Bot ; renvoie un tableau (action, top-1 / top-3 correct, latence…)."""
    rows = []
    for _, r in df.iterrows():
        t0 = time.perf_counter()
        res = bot.identifier(r["texte"])
        ms = 1000 * (time.perf_counter() - t0)
        attendus = set(r["prestation_id"].split("|"))
        top = res.top
        spec1 = bot.prestations[top[0]].specialite if top else ""
        rows.append(dict(
            id=r["id"], jeu=r["jeu"], texte=r["texte"], action_attendue=r["action_attendue"],
            attendu=r["prestation_id"], specialite_attendue=r["specialite_code"],
            action=res.action, top1=top[0] if top else "", top3="|".join(top[:3]),
            confiance=res.confiance, ok_top1=bool(top) and top[0] in attendus,
            ok_top3=bool(attendus & set(top[:3])), ok_specialite=spec1 in r["specialite_code"].split("|"),
            specialiste_sur_symptomes=(r["action_attendue"] == "proposer_MG" and res.action != "proposer_MG"
                                       and bool(top) and spec1 != "MG"),
            raisons=" ; ".join(res.raisons), latence_ms=round(ms, 2)))
    return pd.DataFrame(rows)


def resume(res: pd.DataFrame) -> dict:
    """Indicateurs globaux : top-1, top-3, identification directe, erreurs « sûres », clarifications."""
    ident = res[res["action_attendue"] == "identifier"]
    return dict(
        n_identifier=len(ident),
        top1=ident["ok_top1"].mean(), top3=ident["ok_top3"].mean(),
        direct=((ident["action"] == "identifier") & ident["ok_top1"]).mean(),
        erreur_confiante=((ident["action"] == "identifier") & ~ident["ok_top1"]).mean(),
        clarification=(ident["action"] == "clarifier").mean(),
        filtre_a=ident["ok_specialite"].mean(),
    )


def _classifieur():
    """Classifieur de prestation (modèle 4, models/prestation_mlp.pt), ou None s'il n'est pas entraîné."""
    from clinibot.prestation import FICHIER_MODELE, ClassifieurPrestation
    return ClassifieurPrestation() if FICHIER_MODELE.exists() else None


def main() -> None:
    """Évalue le Bot niveau 1 (plusieurs variantes) et écrit results/bot_resume.md et l'historique."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiquette", default="run")
    # Nature du changement depuis l'exécution précédente — à distinguer dans le rapport :
    #   evaluation_aveugle    règles écrites sans avoir vu les phrases
    #   ajustement_regles     règles du Bot modifiées après analyse des erreurs (score optimiste)
    #   correction_donnees    catalogue corrigé (mot-clé manquant…), règles inchangées
    #   correction_etiquetage phrases de test mal étiquetées corrigées, règles inchangées
    ap.add_argument("--nature", default="ajustement_regles",
                    choices=["evaluation_aveugle", "ajustement_regles", "correction_donnees",
                             "correction_etiquetage"])
    ap.add_argument("--moteur", choices=["seul", "modele", "flou"], default=None,
                    help="Bot détaillé : modèle 4 seul, hybride (flou + modèle 4) ou recherche floue "
                         "(défaut : comme le pipeline, hybride flou + modèle 4)")
    args = ap.parse_args()

    df = pd.read_csv(PHRASES, dtype=str).fillna("")
    df = df[(df["branche"] == "nouveau_rdv") &
            df["action_attendue"].isin(["identifier", "clarifier", "proposer_MG"])].copy()
    df["jeu"] = df["source"]
    rng = random.Random(42)
    fautes = df[df["source"] == "gabarit"].copy()
    fautes["texte"] = [ajouter_fautes(t, rng) for t in fautes["texte"]]
    fautes["jeu"] = "gabarit+fautes"
    data = pd.concat([df, fautes], ignore_index=True)
    jeux = ["manuel", "gabarit", "gabarit+fautes"]

    clf = _classifieur()
    moteur = args.moteur or ("modele" if clf is not None else "flou")
    # Les symptômes sont évalués en mode « cahier des charges » (orienter=False) : la section 2 mesure
    # le principe directeur ; l'orientation vers un spécialiste a ses propres tests.
    bot = (Bot(classifieur=clf, seul=(moteur == "seul"), orienter=False) if moteur != "flou" and clf is not None
           else Bot(orienter=False))
    res = evaluer(bot, data)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "bot_details.csv", index=False, encoding="utf-8")

    L = ["# Résultats du Bot niveau 1 (étape 5 / WP4)", "",
         f"Exécution « {args.etiquette} » — Bot détaillé : **{ {'seul': 'modèle 4 seul', 'modele': 'recherche floue + modèle 4 (hybride)'}.get(moteur, 'recherche floue')}**. Phrases « nouveau RDV » : "
         + ", ".join(f"{j} = {len(res[res['jeu'] == j])}" for j in jeux) + ".", "",
         "## 1. Identification de la prestation (phrases à action « identifier »)", "",
         "| Jeu | n | top-1 | top-3 | identifiée directement | erreur confiante | clarification | filtre A (spécialité) |",
         "|---|---|---|---|---|---|---|---|"]
    stats = {}
    for j in jeux:
        s = resume(res[res["jeu"] == j])
        stats[j] = s
        L.append(f"| {j} | {s['n_identifier']} | **{pct(s['top1'])}** | {pct(s['top3'])} | {pct(s['direct'])} | "
                 f"{pct(s['erreur_confiante'])} | {pct(s['clarification'])} | {pct(s['filtre_a'])} |")

    # symptômes seuls
    sym = res[res["action_attendue"] == "proposer_MG"]
    L += ["", "## 2. Symptômes seuls (principe directeur)", "",
          f"{len(sym)} phrases. Médecine générale proposée : **{pct((sym['action'] == 'proposer_MG').mean())}** · "
          f"orientées vers un spécialiste : **{pct(sym['specialiste_sur_symptomes'].mean())}** (doit être 0 %).", ""]
    L += [f"- « {t} » → {a} {t1}" for t, a, t1 in
          zip(sym.loc[sym["action"] != "proposer_MG", "texte"], sym.loc[sym["action"] != "proposer_MG", "action"],
              sym.loc[sym["action"] != "proposer_MG", "top1"])]

    # phrases ambiguës
    amb = res[res["action_attendue"] == "clarifier"]
    L += ["", "## 3. Phrases ambiguës (paires confondables)", "",
          f"{len(amb)} phrases. Le Bot clarifie : **{pct((amb['action'] == 'clarifier').mean())}** · "
          f"top-1 parmi les candidats attendus : {pct(amb['ok_top1'].mean())} · "
          f"au moins un candidat attendu dans le top-3 : {pct(amb['ok_top3'].mean())}.", ""]
    L += [f"- « {t} » : attendu {a}, Bot → {act} {t3}" for t, a, act, t3 in
          zip(amb["texte"], amb["attendu"], amb["action"], amb["top3"]) if act != "clarifier"]

    # variantes
    L += ["", "## 4. Comparaison des variantes (top-1 / erreur confiante)", "",
          "| Variante | " + " | ".join(jeux) + " |", "|---|" + "---|" * len(jeux)]
    for nom, kw in [("gazetteer exact seul", dict(flou=False, penalite_paires=True)),
                    ("gazetteer + flou, sans pénalité des paires", dict(flou=True, penalite_paires=False)),
                    ("gazetteer + flou + pénalité des paires", dict(flou=True, penalite_paires=True)),
                    ("gazetteer exact + modèle 4 (à la place du flou)", dict(flou=False, classifieur=clf)),
                    ("flou + modèle 4 en repli", dict(classifieur=clf, accord=False)),
                    ("flou + modèle 4 en repli et accord", dict(classifieur=clf, accord=True)),
                    ("modèle 4 seul (ni gazetteer ni flou)", dict(classifieur=clf, seul=True))]:
        if "modèle 4" in nom and clf is None:
            continue                        # modèle 4 pas entraîné : lignes absentes
        r = evaluer(Bot(**kw, orienter=False), data)
        cells = []
        for j in jeux:
            s = resume(r[r["jeu"] == j])
            cells.append(f"{pct(s['top1'])} / {pct(s['erreur_confiante'])}")
        L.append(f"| {nom} | " + " | ".join(cells) + " |")

    # erreurs
    L += ["", "## 5. Erreurs de top-1 (phrases « identifier », hors fautes simulées)", ""]
    err = res[(res["action_attendue"] == "identifier") & ~res["ok_top1"] & (res["jeu"] != "gabarit+fautes")]
    for _, r in err.iterrows():
        L.append(f"- [{r['jeu']}] « {r['texte']} » : attendu {r['attendu']}, top-3 = {r['top3'] or 'aucun'} "
                 f"({r['action']}, conf. {r['confiance']}) ← {r['raisons']}")
    if err.empty:
        L.append("- aucune")
    L += ["", f"Latence moyenne : {res['latence_ms'].mean():.1f} ms par phrase (max {res['latence_ms'].max():.0f} ms)."]

    (RESULTS / "bot_resume.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    ligne = dict(date=datetime.now().isoformat(timespec="seconds"), etiquette=args.etiquette,
                 nature=args.nature)
    for j in jeux:
        for k in ("top1", "top3", "direct", "erreur_confiante"):
            ligne[f"{j}_{k}"] = round(stats[j][k], 4)
    ligne["mg_sur_symptomes"] = round((sym["action"] == "proposer_MG").mean(), 4)
    ligne["specialiste_sur_symptomes"] = round(sym["specialiste_sur_symptomes"].mean(), 4)
    ligne["clarifie_ambigues"] = round((amb["action"] == "clarifier").mean(), 4)
    h = RESULTS / "bot_historique.csv"
    ancien = pd.read_csv(h, dtype=str) if h.exists() else pd.DataFrame()
    pd.concat([ancien, pd.DataFrame([ligne])], ignore_index=True).to_csv(h, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
