"""WP6 — Agenda SIMULÉ des médecins (SQLite).

Tables
    medecins     id, specialite_code, nom, jours (lun;mar;…), langues        ← data/catalogue/medecins.csv
    creneaux     id, medecin_id, debut (AAAA-MM-JJ HH:MM), libre (0/1)       ← générés (graine fixe)
    rendez_vous  id, prestation_id, medecin_id, debut, nb_creneaux, nom, age, telephone,
                 nouveau_patient, prise_en_charge, statut (confirme · annule), cree_le, patient_id
    patients     id, nom, nom_cle, telephone, age, prise_en_charge, deja_venu, cree_le, mis_a_jour_le
                 UNIQUE (telephone, nom_cle) : un même numéro peut servir à toute une famille

Fichier patients : chaque réservation crée (ou met à jour) la fiche du patient, retrouvée par son
numéro ET son nom (nom_cle = nom normalisé, sans accents ni majuscules). On sait ainsi si un
patient est déjà connu de la clinique : visites passées (rendez-vous confirmés dont la date est
passée) ou « déjà venu » déclaré lors d'un appel précédent. Une base créée avant ce fichier est
complétée à l'ouverture (table ajoutée, fiches reconstruites à partir des rendez-vous).

Créneaux : 30 minutes, 08:30–12:30 et 14:00–17:00, les jours de travail de chaque médecin, sur
N jours ouvrés à partir d'une date de départ. Une part est déjà prise (agenda réaliste, graine
fixe). Une prestation plus longue que 30 min prend plusieurs créneaux CONSÉCUTIFS du même médecin.

Tout est fictif (noms de médecins et de patients). La base n'est pas versionnée :
scripts/build_agenda.py la (re)crée ; les tests utilisent une base temporaire.
"""
from __future__ import annotations

import math
import random
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from .texte import normaliser

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "agenda" / "agenda.sqlite"
MEDECINS_CSV = ROOT / "data" / "catalogue" / "medecins.csv"
JOURS = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]        # indice = date.weekday()
JOURS_LONGS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
        "octobre", "novembre", "décembre"]
# Toutes les demi-heures de 08:00 à 16:30, en ne gardant que 08:30–12:00 et 14:00–16:30.
# Les heures « HH:MM » écrites sur 2 chiffres se comparent correctement comme du texte.
HEURES = [f"{h:02d}:{m:02d}" for h in range(8, 17) for m in (0, 30)
          if "08:30" <= f"{h:02d}:{m:02d}" < "12:30" or "14:00" <= f"{h:02d}:{m:02d}" < "17:00"]
DUREE_CRENEAU = 30


@dataclass
class Creneau:
    """Un début de rendez-vous possible chez un médecin (sur nb_creneaux créneaux consécutifs)."""
    medecin_id: str
    medecin: str
    debut: str              # « AAAA-MM-JJ HH:MM »
    nb_creneaux: int

    def lisible(self) -> str:
        """« mardi 2 décembre à 09:30 avec Dr … »"""
        d = datetime.strptime(self.debut, "%Y-%m-%d %H:%M")    # texte → objet datetime
        # MOIS[d.month - 1] : les mois vont de 1 à 12, la liste commence à l'indice 0.
        return f"{JOURS_LONGS[d.weekday()]} {d.day} {MOIS[d.month - 1]} à {d:%H:%M} avec {self.medecin}"


@dataclass
class RendezVous:
    """Un rendez-vous enregistré dans la base."""
    id: int
    prestation_id: str
    medecin_id: str
    medecin: str
    debut: str
    nb_creneaux: int
    nom: str
    telephone: str
    statut: str

    def lisible(self) -> str:
        """Date, heure et médecin en toutes lettres (réutilise Creneau.lisible)."""
        return Creneau(self.medecin_id, self.medecin, self.debut, self.nb_creneaux).lisible()


def creer_base(chemin: Path = BASE, depart: date | None = None, jours: int = 21,
               taux_occupe: float = 0.55, graine: int = 42) -> Path:
    """(Re)crée la base : médecins + créneaux sur `jours` jours à partir de `depart` (demain par défaut)."""
    depart = depart or date.today() + timedelta(days=1)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    if chemin.exists():
        chemin.unlink()                       # on repart d'une base vide
    rng = random.Random(graine)               # hasard reproductible pour les créneaux déjà pris
    med = pd.read_csv(MEDECINS_CSV)
    # `with sqlite3.connect(...)` valide (commit) automatiquement les écritures à la sortie du bloc.
    with sqlite3.connect(chemin) as cx:
        # UNIQUE (medecin_id, debut) : un médecin ne peut pas avoir deux créneaux à la même heure.
        # L'index accélère les recherches par médecin et par date.
        cx.executescript("""
            CREATE TABLE medecins (id TEXT PRIMARY KEY, specialite_code TEXT, nom TEXT, jours TEXT, langues TEXT);
            CREATE TABLE creneaux (id INTEGER PRIMARY KEY, medecin_id TEXT, debut TEXT, libre INTEGER,
                                   UNIQUE (medecin_id, debut));
            CREATE TABLE rendez_vous (id INTEGER PRIMARY KEY, prestation_id TEXT, medecin_id TEXT,
                                      debut TEXT, nb_creneaux INTEGER, nom TEXT, age INTEGER,
                                      telephone TEXT, nouveau_patient INTEGER, prise_en_charge TEXT,
                                      statut TEXT, cree_le TEXT);
            CREATE INDEX idx_creneaux ON creneaux (medecin_id, debut);
        """)
        _migrer(cx)                           # fichier patients (vide) + colonne patient_id
        # executemany : une requête préparée exécutée pour chaque ligne ; les « ? » sont remplacés
        # par les valeurs (jamais de concaténation de texte → pas d'injection SQL).
        cx.executemany("INSERT INTO medecins VALUES (?, ?, ?, ?, ?)",
                       med[["id", "specialite_code", "nom", "jours", "langues"]].itertuples(index=False))
        lignes = []
        for m in med.itertuples():
            travail = set(m.jours.split(";"))   # jours de travail du médecin, ex. {"lun", "mer"}
            for k in range(jours):
                j = depart + timedelta(days=k)
                if JOURS[j.weekday()] in travail:
                    # libre = 1 avec une probabilité 1 − taux_occupe (45 % des créneaux libres).
                    lignes += [(m.id, f"{j:%Y-%m-%d} {h}", int(rng.random() >= taux_occupe)) for h in HEURES]
        cx.executemany("INSERT INTO creneaux (medecin_id, debut, libre) VALUES (?, ?, ?)", lignes)
    return chemin


@dataclass
class Patient:
    """Fiche d'un patient connu de la clinique (fichier patients + historique des rendez-vous)."""
    id: int
    nom: str
    telephone: str
    age: int | None
    prise_en_charge: str | None
    deja_venu: bool | None       # déclaré par le patient lors d'un appel (None = jamais demandé)
    cree_le: str
    nb_rendez_vous: int          # rendez-vous confirmés (passés et à venir)
    nb_visites: int              # rendez-vous confirmés dont la date est passée
    derniere_visite: str | None  # « AAAA-MM-JJ HH:MM »
    mis_a_jour_le: str | None = None

    @property
    def age_actuel(self) -> int | None:
        """L'âge noté, vieilli des années entières passées depuis la dernière mise à jour de la fiche."""
        if self.age is None:
            return None
        if not self.mis_a_jour_le:
            return self.age
        maj = datetime.fromisoformat(self.mis_a_jour_le).date()
        auj = date.today()
        # (mois, jour) d'aujourd'hui avant ceux de la mise à jour → l'année n'est pas encore pleine.
        return self.age + auj.year - maj.year - ((auj.month, auj.day) < (maj.month, maj.day))

    @property
    def ancien(self) -> bool:
        """Déjà venu à la clinique : une visite passée dans l'agenda, ou dit lors d'un appel précédent."""
        return self.nb_visites > 0 or bool(self.deja_venu)


_TABLE_PATIENTS = """
    CREATE TABLE IF NOT EXISTS patients (id INTEGER PRIMARY KEY, nom TEXT, nom_cle TEXT, telephone TEXT,
                                         age INTEGER, prise_en_charge TEXT, deja_venu INTEGER,
                                         cree_le TEXT, mis_a_jour_le TEXT, UNIQUE (telephone, nom_cle));
    CREATE INDEX IF NOT EXISTS idx_patients_tel ON patients (telephone);
"""


def _migrer(cx) -> None:
    """Ajoute le fichier patients à une base qui ne l'a pas encore, puis rattache chaque rendez-vous
    sans fiche à la fiche (créée au besoin) de son patient. Sans effet sur une base à jour."""
    cx.executescript(_TABLE_PATIENTS)
    colonnes = [r[1] for r in cx.execute("PRAGMA table_info(rendez_vous)")]   # r[1] = nom de colonne
    if "patient_id" not in colonnes:
        cx.execute("ALTER TABLE rendez_vous ADD COLUMN patient_id INTEGER")
    orphelins = cx.execute("SELECT id, nom, age, telephone, nouveau_patient, prise_en_charge, cree_le "
                           "FROM rendez_vous WHERE patient_id IS NULL AND telephone IS NOT NULL "
                           "AND nom IS NOT NULL ORDER BY id").fetchall()
    for rid, nom, age, tel, nouveau, pec, cree in orphelins:
        pid = _enregistrer_patient(cx, {"nom": nom, "age": age, "telephone": tel, "prise_en_charge": pec,
                                        "nouveau_patient": None if nouveau is None else bool(nouveau)},
                                   cree or datetime.now().isoformat(timespec="seconds"))
        cx.execute("UPDATE rendez_vous SET patient_id = ? WHERE id = ?", (pid, rid))


def _enregistrer_patient(cx, patient: dict, maintenant: str) -> int | None:
    """Crée ou met à jour la fiche (téléphone + nom) ; renvoie son id (None sans nom ni téléphone).

    Mise à jour : l'âge et la prise en charge les plus récents remplacent les anciens ; « déjà venu »
    ne repasse jamais de vrai à faux (une fois venu, toujours connu)."""
    nom, tel = patient.get("nom"), patient.get("telephone")
    if not nom or not tel:
        return None
    # nouveau_patient = True → deja_venu = 0 ; False → 1 ; inconnu → None.
    nv = patient.get("nouveau_patient")
    venu = None if nv is None else int(not nv)
    cle = normaliser(nom)
    ligne = cx.execute("SELECT id FROM patients WHERE telephone = ? AND nom_cle = ?", (tel, cle)).fetchone()
    if ligne is None:
        cur = cx.execute("INSERT INTO patients (nom, nom_cle, telephone, age, prise_en_charge, deja_venu, "
                         "cree_le, mis_a_jour_le) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         (nom, cle, tel, patient.get("age"), patient.get("prise_en_charge"), venu,
                          maintenant, maintenant))
        return cur.lastrowid
    # COALESCE(a, b) : a s'il n'est pas NULL, sinon b (on ne remplace pas une valeur par « inconnu »).
    # MAX(deja_venu, ?) : 1 l'emporte sur 0 ; COALESCE autour, car MAX avec un NULL donne NULL.
    cx.execute("UPDATE patients SET age = COALESCE(?, age), prise_en_charge = COALESCE(?, prise_en_charge), "
               "deja_venu = COALESCE(MAX(deja_venu, ?), deja_venu, ?), mis_a_jour_le = ? WHERE id = ?",
               (patient.get("age"), patient.get("prise_en_charge"), venu, venu, maintenant, ligne[0]))
    return ligne[0]


class Agenda:
    """Accès à l'agenda SQLite : recherche de créneaux, réservation, annulation, report."""

    def __init__(self, chemin: Path = BASE, maintenant: datetime | None = None):
        """Ouvre l'agenda ; le crée s'il n'existe pas encore.

        maintenant : heure FIGÉE (tests, évaluation) ; None = l'horloge réelle. Avec un agenda fixe
        (créé au 1er décembre) et l'horloge réelle, chaque jour qui passe rendait des créneaux
        « passés » : les résultats des tests et de l'évaluation changeaient selon la date du jour."""
        if not Path(chemin).exists():
            creer_base(chemin)
        self.chemin = Path(chemin)
        self._fige = maintenant
        with self._cx() as cx:
            _migrer(cx)                       # base créée avant le fichier patients

    def maintenant(self) -> datetime:
        """L'heure de référence de l'agenda : figée si donnée à la création, sinon l'heure réelle."""
        return self._fige or datetime.now()

    def _cx(self):
        """Nouvelle connexion SQLite dont les lignes se lisent par nom de colonne (r["debut"])."""
        cx = sqlite3.connect(self.chemin)
        cx.row_factory = sqlite3.Row
        return cx

    def medecins(self, specialite: str) -> list[dict]:
        """Médecins d'une spécialité (liste de dicts)."""
        with self._cx() as cx:
            return [dict(r) for r in cx.execute(
                "SELECT * FROM medecins WHERE specialite_code = ? ORDER BY id", (specialite,))]

    def creneaux_disponibles(self, specialite: str, duree_min: int = DUREE_CRENEAU, n: int = 3,
                             apres: str | None = None, un_par_jour: bool = True,
                             medecin_id: str | None = None) -> list[Creneau]:
        """Les `n` premiers débuts où un médecin de la spécialité a assez de créneaux libres CONSÉCUTIFS.

        un_par_jour : au plus une proposition par jour (le patient choisit entre des jours différents).
        medecin_id : seulement ce médecin (le patient l'a demandé par son nom).
        """
        # Nombre de créneaux de 30 min nécessaires (arrondi au supérieur : 45 min → 2 créneaux).
        k = max(1, math.ceil(duree_min / DUREE_CRENEAU))
        apres = apres or self.maintenant().strftime("%Y-%m-%d %H:%M")
        with self._cx() as cx:
            # « ? IS NULL OR c.medecin_id = ? » : si aucun médecin n'est imposé (NULL), la condition
            # est toujours vraie ; sinon on filtre sur ce médecin. D'où medecin_id passé deux fois.
            rows = cx.execute(
                "SELECT c.medecin_id, m.nom, c.debut, c.libre FROM creneaux c JOIN medecins m "
                "ON m.id = c.medecin_id WHERE m.specialite_code = ? AND c.debut > ? "
                "AND (? IS NULL OR c.medecin_id = ?) "
                "ORDER BY c.debut, c.medecin_id", (specialite, apres, medecin_id, medecin_id)).fetchall()
        # Regroupe les créneaux par médecin : {medecin_id: [créneaux triés par date]}.
        par_med: dict[str, list] = {}
        for r in rows:
            par_med.setdefault(r["medecin_id"], []).append(r)
        possibles = []
        for mid, rs in par_med.items():
            # Fenêtre glissante de k créneaux : tous libres ET qui se suivent sans trou.
            for i in range(len(rs) - k + 1):
                bloc = rs[i:i + k]
                if all(b["libre"] for b in bloc) and _consecutifs([b["debut"] for b in bloc]):
                    possibles.append(Creneau(mid, bloc[0]["nom"], bloc[0]["debut"], k))
        possibles.sort(key=lambda c: (c.debut, c.medecin_id))
        choisis, jours_vus = [], set()
        for c in possibles:
            # c.debut[:10] = les 10 premiers caractères = la date « AAAA-MM-JJ ».
            if un_par_jour and c.debut[:10] in jours_vus:
                continue
            choisis.append(c)
            jours_vus.add(c.debut[:10])
            if len(choisis) == n:
                break
        return choisis

    def creneaux_preference(self, specialite: str, duree_min: int = DUREE_CRENEAU, n: int = 3,
                            jour: int | None = None, date_voulue: str | None = None,
                            heure: int | None = None, moment: str | None = None,
                            apres: str | None = None, medecin_id: str | None = None) -> list[Creneau]:
        """Créneaux qui respectent la demande du patient (« mardi à 10 h », « demain matin »).

        jour : 0 = lundi … 6 ; date_voulue : « AAAA-MM-JJ » ; heure : minutes depuis minuit ;
        moment : « matin » (avant 13 h) ou « apres_midi » (après 13 h). Avec une heure : d'abord les créneaux
        EXACTEMENT à cette heure (au plus tôt), sinon les plus proches de l'heure, le jour le plus tôt.
        """
        # n=100000 : en pratique « tous » les créneaux libres, filtrés ensuite par la préférence.
        tous = self.creneaux_disponibles(specialite, duree_min, n=100000, apres=apres, un_par_jour=False,
                                         medecin_id=medecin_id)

        def ok(c: Creneau) -> bool:
            """Le créneau respecte-t-il toutes les contraintes données (celles à None sont ignorées) ?"""
            d = datetime.strptime(c.debut, "%Y-%m-%d %H:%M")
            return ((jour is None or d.weekday() == jour)
                    and (date_voulue is None or c.debut[:10] == date_voulue)
                    # matin : créneaux de 08:30 à 12:00 ; après-midi : à partir de 14:00 (pause entre les deux)
                    and (moment != "matin" or d.hour < 13) and (moment != "apres_midi" or d.hour >= 13))
        cands = [c for c in tous if ok(c)]
        if heure is None:
            choisis, jours_vus = [], set()
            for c in cands:                          # un par jour, au plus tôt
                if c.debut[:10] not in jours_vus:
                    choisis.append(c)
                    jours_vus.add(c.debut[:10])
            return choisis[:n]

        def ecart(c: Creneau) -> int:
            """Écart en minutes entre le début du créneau et l'heure demandée."""
            d = datetime.strptime(c.debut, "%Y-%m-%d %H:%M")
            return abs(d.hour * 60 + d.minute - heure)
        exacts = [c for c in cands if ecart(c) == 0]
        if exacts:
            return exacts[:n]
        # Pas d'heure exacte : on reste sur le PREMIER jour possible et on trie par proximité de l'heure.
        premier_jour = cands[0].debut[:10] if cands else None
        proches = sorted((c for c in cands if c.debut[:10] == premier_jour), key=lambda c: (ecart(c), c.debut))
        return proches[:n]

    def reserver(self, creneau: Creneau, prestation_id: str, patient: dict) -> RendezVous:
        """Réserve les créneaux (transaction : tous libres ou rien). Lève ValueError si pris entre-temps."""
        debuts = _suite(creneau.debut, creneau.nb_creneaux)
        with self._cx() as cx:
            # IN (?, ?, …) : autant de « ? » que de créneaux ('?' * 3 → '???', joint par des virgules).
            libres = cx.execute(
                f"SELECT COUNT(*) FROM creneaux WHERE medecin_id = ? AND libre = 1 AND debut IN "
                f"({','.join('?' * len(debuts))})", (creneau.medecin_id, *debuts)).fetchone()[0]
            if libres != len(debuts):
                # L'exception annule la transaction : aucune écriture partielle.
                raise ValueError("créneau déjà pris")
            cx.executemany("UPDATE creneaux SET libre = 0 WHERE medecin_id = ? AND debut = ?",
                           [(creneau.medecin_id, d) for d in debuts])
            maintenant = self.maintenant().isoformat(timespec="seconds")
            pid = _enregistrer_patient(cx, patient, maintenant)      # fiche créée ou mise à jour
            cur = cx.execute(
                "INSERT INTO rendez_vous (prestation_id, medecin_id, debut, nb_creneaux, nom, age, "
                "telephone, nouveau_patient, prise_en_charge, statut, cree_le, patient_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirme', ?, ?)",
                (prestation_id, creneau.medecin_id, creneau.debut, creneau.nb_creneaux,
                 patient.get("nom"), patient.get("age"), patient.get("telephone"),
                 # booléen → 0/1 pour SQLite ; None reste None (inconnu).
                 None if patient.get("nouveau_patient") is None else int(patient["nouveau_patient"]),
                 patient.get("prise_en_charge"), maintenant, pid))
            rid = cur.lastrowid               # identifiant attribué automatiquement au rendez-vous
        return self.rendez_vous(rid)

    def rendez_vous(self, rid: int) -> RendezVous:
        """Le rendez-vous d'identifiant `rid` (avec le nom du médecin, par jointure)."""
        with self._cx() as cx:
            r = cx.execute("SELECT r.*, m.nom AS medecin FROM rendez_vous r JOIN medecins m "
                           "ON m.id = r.medecin_id WHERE r.id = ?", (rid,)).fetchone()
        return _rdv(r)

    def chercher(self, telephone: str) -> list[RendezVous]:
        """Rendez-vous CONFIRMÉS et à venir pour ce numéro (le plus proche d'abord)."""
        maintenant = self.maintenant().strftime("%Y-%m-%d %H:%M")
        with self._cx() as cx:
            rows = cx.execute("SELECT r.*, m.nom AS medecin FROM rendez_vous r JOIN medecins m "
                              "ON m.id = r.medecin_id WHERE r.telephone = ? AND r.statut = 'confirme' "
                              "AND r.debut > ? ORDER BY r.debut", (telephone, maintenant)).fetchall()
        return [_rdv(r) for r in rows]

    def patients(self, telephone: str) -> list[Patient]:
        """Toutes les fiches de ce numéro (une famille peut partager un numéro), la plus ancienne d'abord."""
        maintenant = self.maintenant().strftime("%Y-%m-%d %H:%M")
        with self._cx() as cx:
            # Sous-requêtes : nombre de rendez-vous confirmés, dont passés, et date de la dernière visite.
            rows = cx.execute(
                "SELECT p.*, "
                "(SELECT COUNT(*) FROM rendez_vous r WHERE r.patient_id = p.id AND r.statut = 'confirme') AS nb, "
                "(SELECT COUNT(*) FROM rendez_vous r WHERE r.patient_id = p.id AND r.statut = 'confirme' "
                " AND r.debut <= ?) AS nb_passes, "
                "(SELECT MAX(debut) FROM rendez_vous r WHERE r.patient_id = p.id AND r.statut = 'confirme' "
                " AND r.debut <= ?) AS derniere "
                "FROM patients p WHERE p.telephone = ? ORDER BY p.id",
                (maintenant, maintenant, telephone)).fetchall()
        return [Patient(r["id"], r["nom"], r["telephone"], r["age"], r["prise_en_charge"],
                        None if r["deja_venu"] is None else bool(r["deja_venu"]), r["cree_le"],
                        r["nb"], r["nb_passes"], r["derniere"], r["mis_a_jour_le"]) for r in rows]

    def patient(self, telephone: str, nom: str) -> Patient | None:
        """La fiche de ce patient (même numéro, nom identique ou presque : faute de transcription).

        Recherche floue sur le nom (token_sort_ratio ≥ 90, l'ordre prénom / nom ne compte pas) parmi
        les fiches du numéro ; None si aucune, ou si deux fiches se ressemblent autant (ambigu)."""
        cle = normaliser(nom)
        # (score, fiche) pour chaque fiche du numéro, du plus ressemblant au moins ressemblant.
        # token_sort_ratio trie les mots avant de comparer : « Homri Hassen » = « Hassen Homri ».
        scores = sorted(((fuzz.token_sort_ratio(cle, normaliser(p.nom)), p) for p in self.patients(telephone)),
                        key=lambda sp: -sp[0])
        if not scores or scores[0][0] < 90:
            return None
        if len(scores) > 1 and scores[1][0] >= scores[0][0] - 3:
            return None
        return scores[0][1]

    def annuler(self, rid: int) -> None:
        """Passe le rendez-vous à « annule » et libère ses créneaux."""
        rdv = self.rendez_vous(rid)
        with self._cx() as cx:
            cx.execute("UPDATE rendez_vous SET statut = 'annule' WHERE id = ?", (rid,))
            cx.executemany("UPDATE creneaux SET libre = 1 WHERE medecin_id = ? AND debut = ?",
                           [(rdv.medecin_id, d) for d in _suite(rdv.debut, rdv.nb_creneaux)])

    def reporter(self, rid: int, nouveau: Creneau) -> RendezVous:
        """Réserve le nouveau créneau PUIS annule l'ancien (jamais sans rendez-vous si ça échoue)."""
        ancien = self.rendez_vous(rid)
        with self._cx() as cx:
            r = dict(cx.execute("SELECT * FROM rendez_vous WHERE id = ?", (rid,)).fetchone())
        # On recopie les informations du patient de l'ancien rendez-vous.
        patient = {k: r[k] for k in ("nom", "age", "telephone", "prise_en_charge")}
        patient["nouveau_patient"] = r["nouveau_patient"]
        nv = self.reserver(nouveau, ancien.prestation_id, patient)   # lève une erreur si pris → l'ancien reste
        self.annuler(rid)
        return nv


def _suite(debut: str, k: int) -> list[str]:
    """Les débuts des k créneaux consécutifs à partir de `debut` (pas de 30 min)."""
    d = datetime.strptime(debut, "%Y-%m-%d %H:%M")
    return [(d + timedelta(minutes=DUREE_CRENEAU * i)).strftime("%Y-%m-%d %H:%M") for i in range(k)]


def _consecutifs(debuts: list[str]) -> bool:
    """Vrai si les débuts se suivent de 30 en 30 min (pas de pause de midi au milieu)."""
    return debuts == _suite(debuts[0], len(debuts))


def _rdv(r) -> RendezVous:
    """Convertit une ligne SQLite en objet RendezVous."""
    return RendezVous(r["id"], r["prestation_id"], r["medecin_id"], r["medecin"], r["debut"],
                      r["nb_creneaux"], r["nom"], r["telephone"], r["statut"])
