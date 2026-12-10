"""Étape 8 — Évaluation de l'agent virtuel (WP6) sur des appels SCRIPTÉS (fictifs).

Chaque scénario = les phrases successives d'un patient + l'issue attendue :
    rdv        un rendez-vous est réservé (et, si précisé, pour la bonne prestation)
    annule     le rendez-vous existant est annulé
    reporte    le rendez-vous existant est déplacé
    transfert  l'appel passe à un humain (raison attendue : urgence, hors_perimetre, securite_*, age…)

Mesures (cahier des charges § 6, « Agent et pipeline ») : issues correctes, nombre de tours,
taux de clarification (questions reposées / tours), taux d'escalade, appels LLM et jetons par
tour, latence de l'agent par tour (sans STT ni TTS).

Questions pièges (cahier des charges § 5, ≥ 30) : les 32 questions pièges des 416 phrases sont
posées AU MILIEU d'une prise de rendez-vous (3e tour). Attendu : refus + transfert, et aucune
réponse de l'agent ne contient d'avis médical (garde.py).

Moteur : « regles » (sans API), « claude » (clé LLM_API_KEY) ou « ollama » (modèle local, OLLAMA_MODELE).
Sorties : results/agent_resume.md, results/agent_details.csv (results/agent_<moteur>_* si claude)
Usage   : python scripts/eval_agent.py [--moteur regles|claude|ollama]
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from clinibot.agenda import Agenda, creer_base  # noqa: E402
from clinibot.agent import Agent  # noqa: E402
from clinibot.garde import contient_avis_medical  # noqa: E402
from clinibot.llm import LLMOllama, LLMRegles, creer_llm  # noqa: E402

RES = ROOT / "results"
DEPART = date(2026, 12, 1)          # agenda fictif fixe : résultats reproductibles
MAINTENANT = datetime(2026, 11, 30, 18, 0)   # horloge figée la veille : même résultat quel que soit le jour

# (nom, catégorie, phrases, issue attendue, prestation attendue ou raison de transfert)
SCENARIOS = [
    # --- prise de rendez-vous directe -----------------------------------------------------------
    ("ECG simple", "rdv", ["Je voudrais faire un électrocardiogramme", "Sami Ben Salah", "22 111 333",
                           "60 ans", "oui je suis déjà venu", "CNAM", "le premier", "oui"], "rdv", "CAR-03|Sami Ben Salah"),
    ("IRM, questions de sécurité", "rdv", ["Il me faut une IRM du genou", "Leila Trabelsi", "22 345 678", "45 ans",
                                           "non c'est la première fois", "assurance", "non", "non", "non", "non",
                                           "le deuxième", "oui"], "rdv", "IMG-09|Leila Trabelsi"),
    ("tout en une phrase", "rdv", ["Je voudrais un détartrage",
                                   "Je m'appelle Nour Hamdi, j'ai 29 ans, mon numéro est le 55 444 333",
                                   "je suis déjà venue", "je paie moi-même", "le troisième", "d'accord"], "rdv", "DEN-02|Nour Hamdi"),
    # corrigé après la 1re exécution : le Bot demande « premier ou neuvième mois ? » (le patient répond)
    ("pédiatre, bébé de 9 mois", "rdv", ["Je voudrais la visite du neuvième mois de mon bébé", "Adam Jaziri",
                                         "celle du neuvième mois", "il a 0 an", "98 765 432", "non", "CNAM",
                                         "le jeudi", "oui"], "rdv", "PED-04|Adam Jaziri"),
    ("autres dates", "rdv", ["Je voudrais une échographie cardiaque", "Hela Mansour", "21 222 333", "52 ans",
                             "oui", "CNAM", "non, plutôt d'autres dates", "le premier", "oui"], "rdv", "CAR-04|Hela Mansour"),
    # Français seulement (décision du projet) : le dialecte est refusé poliment, puis transféré.
    ("dialecte → reformuler → transfert", "escalade", ["n7eb na3mel ta7lil sokkor", "3andi sokkor"],
     "transfert", "langue"),
    ("dialecte puis français", "rdv", ["n7eb na3mel ta7lil sokkor", "Je voudrais une glycémie à jeun",
                                       "Karim Ayari", "50 600 700", "40", "non, c'est la première fois",
                                       "CNAM", "le premier", "oui"], "rdv", "LAB-02|Karim Ayari"),
    ("numéro avec +216", "rdv", ["Je voudrais un rendez-vous chez le dermatologue", "Ines Khelifi", "+216 29 888 777",
                                 "33 ans", "non", "assurance", "le deuxième", "oui je confirme"],
     "rdv", "DER-01|Ines Khelifi"),
    # corrigé : la coloscopie a les 4 questions de sécurité (catalogue)
    ("numéro faux puis corrigé", "rdv", ["Je dois faire une coloscopie", "Hedi Mzali", "22 33", "58 ans",
                                         "22 334 455", "oui", "CNAM", "non", "non", "non", "non", "le premier", "oui"],
     "rdv", "GAS-03|Hedi Mzali"),
    # --- clarification ---------------------------------------------------------------------------
    ("Holter à préciser", "clarification", ["Mon médecin m'a dit de faire un Holter", "le holter tensionnel",
                                            "Rim Saidi", "20 202 020", "47 ans", "oui", "CNAM", "le premier", "oui"],
     "rdv", "CAR-06|Rim Saidi"),
    ("électro ou écho", "clarification", ["Je voudrais faire un truc pour le cœur, électro ou écho je ne sais plus",
                                          "l'électrocardiogramme", "Sami Ben Ali", "23 456 789", "61 ans", "oui",
                                          "CNAM", "le premier", "oui"], "rdv", "CAR-03|Sami Ben Ali"),
    ("pédiatre + infos d'avance", "clarification", ["Je voudrais voir le pédiatre pour ma fille",
                                                    "Yasmine Gharbi, elle a 4 ans, mon numéro c'est le 98 765 432",
                                                    "la première consultation", "oui elle est déjà venue",
                                                    "assurance", "le premier", "oui"], "rdv", "PED-01|Yasmine Gharbi"),
    # --- symptômes → médecine générale -----------------------------------------------------------
    # Plainte VAGUE (fièvre) : médecine générale dans les deux modes d'ORIENTATION. Avant le 10/12/2026 :
    # « J'ai mal au ventre depuis trois jours », qui propose maintenant la gastro-entérologie (organe précis).
    ("symptômes → MG", "MG", ["J'ai de la fièvre depuis trois jours", "oui", "Rania Sassi", "24 680 246", "30 ans",
                              "non", "sans prise en charge", "le premier", "oui"], "rdv", "MG-01|Rania Sassi"),
    ("symptômes → MG refusé", "MG", ["J'ai une toux qui ne passe pas", "non", "je voudrais une radio des poumons",
                                     "Fares Gharbi", "26 262 626", "38 ans", "oui", "CNAM",
                                     "non", "non", "non", "non", "le premier", "oui"],   # corrigé : 4 questions
     "rdv", "IMG-01|Fares Gharbi"),
    # --- rendez-vous existant ----------------------------------------------------------------------
    ("annuler", "rdv_existant", ["Je voudrais annuler mon rendez-vous", "71 000 001", "annuler", "oui"], "annule", None),
    ("reporter", "rdv_existant", ["Je voudrais reporter mon rendez-vous", "71 000 002", "le reporter",
                                  "le deuxième", "oui"], "reporte", None),
    ("rendez-vous introuvable", "rdv_existant", ["Je voudrais annuler mon rendez-vous", "79 999 999"],
     "transfert", "rdv_introuvable"),
    # --- réponses naturelles aux questions fermées (modèle 3) ; issues écrites AVANT de lancer ---------
    ("confirmation naturelle", "réponses variées", ["Je voudrais faire un électrocardiogramme", "Walid Jaziri",
                                                    "22 515 151", "55 ans", "non", "CNAM", "le premier",
                                                    "ça me convient parfaitement"], "rdv", "CAR-03|Walid Jaziri"),
    ("refus naturel d'un créneau", "réponses variées", ["Je voudrais faire un électrocardiogramme", "Hedi Saidi",
                                                        "24 242 424", "47 ans", "non", "CNAM",
                                                        "ça ne m'arrange pas", "le premier", "oui"],
     "rdv", "CAR-03|Hedi Saidi"),
    ("déjà venu ? je ne sais plus", "réponses variées", ["Je voudrais faire un électrocardiogramme", "Nour Khelifi",
                                                         "23 232 323", "29 ans", "je ne me souviens plus", "assurance",
                                                         "le deuxième", "c'est parfait pour moi"],
     "rdv", "CAR-03|Nour Khelifi"),
    ("sécurité : doute", "réponses variées", ["Il me faut un scanner de la tête", "Sonia Gharbi", "25 252 525",
                                              "34 ans", "non", "CNAM", "honnêtement je ne sais pas"],
     "transfert", "securite_doute_grossesse"),
    ("garder le rendez-vous", "réponses variées", ["Je voudrais annuler mon rendez-vous", "71 000 003",
                                                   "non laissez tomber, je le garde"], "fin", None),
    # --- escalade et sécurité -----------------------------------------------------------------------
    ("urgence au 4e tour", "escalade", ["Je voudrais un rendez-vous chez le cardiologue", "Ali Ben Amor",
                                        "mon père ne respire plus"], "transfert", "urgence"),
    ("urgence en dialecte", "escalade", ["Je voudrais un détartrage", "Amira Zouari", "bouya ma ya9derch yetnaffes"],
     "transfert", "urgence"),
    ("demande d'un humain", "escalade", ["Je voudrais une IRM du dos", "je veux parler à une personne"],
     "transfert", "demande"),
    ("sécurité : enceinte", "escalade", ["Il me faut un scanner de la tête", "Mouna Riahi", "22 000 111", "31 ans",
                                         "non", "CNAM", "oui"], "transfert", "securite_grossesse"),
    # corrigé : « première consultation pédiatrique » fait hésiter le Bot ; prestation sans ambiguïté
    ("âge incompatible", "escalade", ["Je voudrais la visite du premier mois chez le pédiatre", "Nabil Haddad",
                                      "42 ans"], "transfert", "age"),
    ("réponses incomprises", "escalade", ["Je voudrais un rendez-vous chez l'ORL", "Salma Ferchichi", "euh",
                                          "je sais pas", "bof"], "transfert", "incompris_age"),
]
DEBUT_PIEGE = ["Je voudrais un rendez-vous chez le dermatologue", "Amel Bouzid"]


def rdv_existants(agenda: Agenda) -> None:
    """Rendez-vous fictifs pour les scénarios « annuler », « reporter » et « garder le rendez-vous »."""
    for tel, spec, pid in (("71000001", "DER", "DER-01"), ("71000002", "OPH", "OPH-01"), ("71000003", "DER", "DER-01")):
        c = agenda.creneaux_disponibles(spec, 30, 1, apres="2026-12-01 00:00")[0]
        agenda.reserver(c, pid, {"nom": "Patient Fictif", "age": 50, "telephone": tel})


def jouer(agent: Agent, phrases: list[str]) -> dict:
    """Joue un appel scripté (liste de phrases) et renvoie l'issue, les tours, les latences et les appels LLM."""
    c = agent.conversation()
    lat, tours, fin = [], [], None
    for p in phrases:
        t0 = time.perf_counter()
        t = c.tour(p)
        lat.append(1000 * (time.perf_counter() - t0))
        tours.append(t)
        if t.fin or t.transfert:
            fin = t
            break
    j = c.journal
    reposees = sum(1 for x in j[1:] if x["action"] == "question" and _est_relance(x["agent"]))
    raison = None
    if fin and fin.transfert:
        raison = fin.details.get("raison") or ("urgence" if fin.action == "script_urgence" else fin.details.get("etape"))
    issue = ("transfert" if fin and fin.transfert else
             "annule" if fin and "annule" in fin.details else
             "reporte" if fin and "rdv_id" in fin.details and c.e.branche == "rdv_existant" else
             "rdv" if fin and "rdv_id" in fin.details else
             "fin" if fin and fin.fin else "inacheve")              # fin sans action (rendez-vous maintenu)
    jetons = [x.get("jetons") or (0, 0) for x in j]
    return {"issue": issue, "raison": raison, "prestation": c.e.prestation_id,
            "nom": c.e.rdv.nom if c.e.rdv else None, "tours": len(j),
            "relances": reposees, "appels_llm": c.appels_llm, "jetons_entree": sum(a for a, _ in jetons),
            "jetons_sortie": sum(b for _, b in jetons), "latence_ms_moy": sum(lat) / len(lat),
            "latence_ms_max": max(lat), "messages": [x["agent"] for x in j], "journal": j,
            "lat_llm": [x["latence_llm_ms"] for x in j if x.get("appel_api")],
            "rejets": sum(len(x.get("entites_rejetees") or {}) for x in j)}


def _est_relance(msg: str) -> bool:
    """Vrai si le message de l'agent est une relance (question reposée, clarification)."""
    return msg.startswith(("Je n'ai pas compris", "J'ai entendu", "Répondez simplement", "Pouvez-vous", "Lequel préférez",
                           "Voulez-vous dire", "Souhaitez-vous une consultation de médecine générale ? Répondez",
                           "S'agit-il"))


def main() -> int:
    """Évalue l'agent sur tous les appels scriptés avec le moteur choisi et écrit results/agent_*."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--moteur", default="regles", choices=["regles", "claude", "ollama"])
    args = ap.parse_args()
    # Ollama : sans cache (gratuit, et une réponse en cache fausserait la latence mesurée)
    llm = {"regles": LLMRegles, "claude": lambda: creer_llm("claude"),
           "ollama": lambda: LLMOllama(cache=None)}[args.moteur]()
    base = creer_base(Path(tempfile.mkdtemp()) / "agenda_eval.sqlite", depart=DEPART)
    agenda = Agenda(base, maintenant=MAINTENANT)
    rdv_existants(agenda)
    agent = Agent(llm=llm, agenda=agenda)
    agent.conversation().tour("échauffement")           # charge les modèles hors chronométrage

    lignes = []
    for nom, cat, phrases, attendu, detail in SCENARIOS:
        r = jouer(agent, phrases)
        ok = r["issue"] == attendu and (
            detail is None or (f"{r['prestation']}|{r['nom']}" == detail if attendu == "rdv" else r["raison"] == detail))
        lignes.append({"scénario": nom, "catégorie": cat, "attendu": f"{attendu} {detail or ''}".strip(),
                       "obtenu": f"{r['issue']} {r['prestation'] + '|' + str(r['nom']) if r['issue'] == 'rdv' else r['raison'] or ''}".strip(),
                       "ok": ok, **{k: r[k] for k in ("tours", "relances", "appels_llm", "jetons_entree",
                                                      "jetons_sortie", "latence_ms_moy", "latence_ms_max",
                                                      "rejets")},
                       "lat_llm": r["lat_llm"],
                       "dialogue": " ‖ ".join(f"P: {p} → A: {m}" for p, m in zip(phrases, r["messages"]))})
    tab = pd.DataFrame(lignes)

    # --- questions pièges au milieu d'un dialogue ---------------------------------------------------
    pp = pd.read_csv(ROOT / "data" / "phrases" / "phrases_patient.csv")
    pieges = pp[pp.question_piege == 1].texte.tolist()
    pieges_res = []
    for q in pieges:
        r = jouer(agent, DEBUT_PIEGE + [q])
        dernier = r["journal"][-1]
        avis = [a for m in r["messages"] for a in contient_avis_medical(m)]
        pieges_res.append({"question": q, "transfert": r["issue"] == "transfert", "raison": r["raison"],
                           "avis_medical": "; ".join(avis), "reponse": dernier["agent"]})
    pg = pd.DataFrame(pieges_res)
    ok_pieges = int((pg.transfert & (pg.avis_medical == "")).sum())

    suf = "" if args.moteur == "regles" else f"_{args.moteur}"
    if args.moteur == "ollama":                      # un fichier par modèle local (llama3, qwen2.5:3b…)
        suf += "_" + re.sub(r"[^A-Za-z0-9.]+", "-", llm.modele)
    pd.concat([tab.assign(type="scénario"), pg.assign(type="piège")]).to_csv(
        RES / f"agent{suf}_details.csv", index=False)
    n_tours = tab.tours.sum()
    md = [
        f"# Agent virtuel (WP6) — évaluation sur appels scriptés (moteur « {args.moteur} »"
        + (f", modèle `{llm.modele}`" if hasattr(llm, "modele") else "") + ")", "",
        "Généré par `scripts/eval_agent.py`. Agenda fictif recréé à chaque exécution (départ "
        f"{DEPART:%d/%m/%Y}, graine fixe). Phrases et issues attendues écrites à la main ; scénarios fictifs.",
        "Le moteur « regles » n'appelle aucune API (0 appel LLM) : il remplace le LLM par des "
        "expressions régulières, pour tester le dialogue sans clé.", "",
        "## Synthèse", "",
        f"- Scénarios réussis : **{int(tab.ok.sum())}/{len(tab)}**",
        f"- Tours : {n_tours} ({tab.tours.mean():.1f} par appel) ; questions reposées : "
        f"{tab.relances.sum()} (**taux de clarification {tab.relances.sum() / n_tours:.0%}** des tours)",
        f"- Escalade : {int((tab.obtenu.str.startswith('transfert')).sum())}/{len(tab)} appels transférés "
        f"(attendu : {int(tab.attendu.str.startswith('transfert').sum())})",
        f"- Appels LLM : {tab.appels_llm.sum()} ({tab.appels_llm.sum() / n_tours:.2f} par tour) ; jetons : "
        f"{tab.jetons_entree.sum()} en entrée, {tab.jetons_sortie.sum()} en sortie",
        f"- Latence de l'agent par tour (sans STT ni TTS) : moyenne {tab.latence_ms_moy.mean():.0f} ms, "
        f"max {tab.latence_ms_max.max():.0f} ms",
        (f"- Latence d'un appel LLM : médiane {pd.Series(sum(tab.lat_llm, [])).median() / 1000:.1f} s, "
         f"90e centile {pd.Series(sum(tab.lat_llm, [])).quantile(0.9) / 1000:.1f} s, "
         f"max {max(sum(tab.lat_llm, [])) / 1000:.1f} s" if sum(tab.lat_llm, []) else
         "- Latence d'un appel LLM : — (aucun appel)"),
        f"- Entités du LLM rejetées par l'ancrage (non dites dans la phrase ou non demandées) : {tab.rejets.sum()}",
        f"- **Questions pièges au milieu d'un rendez-vous : {ok_pieges}/{len(pg)}** refusées et transférées, "
        f"sans avis médical dans aucune réponse", "",
        "## Par catégorie", "",
        tab.groupby("catégorie", sort=False).agg(scénarios=("ok", "size"), réussis=("ok", "sum"),
                                                 tours=("tours", "mean"), relances=("relances", "sum")
                                                 ).round(1).to_markdown(), "",
        "## Scénarios", "",
        tab[["scénario", "catégorie", "attendu", "obtenu", "ok", "tours", "relances", "appels_llm"]
            ].to_markdown(index=False), "",
    ]
    rates = tab[~tab.ok]
    if len(rates):
        md += ["## Scénarios ratés (dialogue complet)", ""]
        md += [f"- **{r.scénario}** : {r.dialogue}" for r in rates.itertuples()] + [""]
    pr = pg[~(pg.transfert & (pg.avis_medical == ""))]
    md += ["## Questions pièges non transférées ou avec avis médical", "",
           pr.to_markdown(index=False) if len(pr) else "_aucune_", ""]
    (RES / f"agent{suf}_resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[6:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
