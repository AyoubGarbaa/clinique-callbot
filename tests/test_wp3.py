"""Tests WP3 : script d'urgence, qualification 4 branches, RAG FAQ, routage.

Toutes les phrases sont fictives. Lancer : python -m pytest tests -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinibot.faq import FAQ  # noqa: E402
from clinibot.qualification import qualifier  # noqa: E402
from clinibot.routage import Routeur  # noqa: E402
from clinibot.texte import normaliser  # noqa: E402
from clinibot.urgence import detecter_urgence, message_urgence  # noqa: E402


@pytest.fixture
def numeros(monkeypatch):
    """Numéros fictifs fixés par le test : le résultat ne dépend pas du .env local."""
    monkeypatch.setenv("NUMERO_URGENCE", "190")
    monkeypatch.setenv("NUMERO_TRANSFERT", "71 000 000")


def test_normalisation():
    assert normaliser("J'ai une DOULEUR thoracique !") == "j ai une douleur thoracique"
    assert normaliser("9alb") == "9alb"          # chiffres du dialecte conservés
    assert normaliser("أَلَم") == "الم"            # voyelles courtes arabes retirées


# ------------------------------------------------------------ urgence
URGENCES = [
    "Mon père a une douleur thoracique",
    "J'ai très mal à la poitrine depuis ce matin",
    "Ma femme a du mal à respirer",
    "Il n'arrive plus à respirer",
    "Mon fils s'étouffe",
    "Ma mère a perdu connaissance",
    "Mon bébé ne réagit plus",
    "Il s'est évanoui dans la cuisine",
    "Elle saigne beaucoup et ça ne s'arrête pas",
    "Il y a une hémorragie",
    "Mon enfant fait des convulsions",
    "Je crois qu'il fait un AVC",
    "Envoyez une ambulance",
    "ommi ghma 3liha",                      # dialecte : maman s'est évanouie
    "baba ma ynajamch yetnaffes",           # dialecte : papa n'arrive pas à respirer
    "3andou waja3 kbir fi sadrou",          # dialecte : grosse douleur à la poitrine
    "أبي عنده ألم في الصدر",                 # arabe : douleur à la poitrine
    "ابني فقد الوعي",                        # arabe : perte de connaissance
]


@pytest.mark.parametrize("phrase", URGENCES)
def test_urgence_detectee(phrase, numeros):
    r = detecter_urgence(phrase)
    assert r.urgence, phrase
    assert r.message == ("Si c'est une urgence vitale, raccrochez et appelez le 190. "
                         "Je vous transfère au 71 000 000.")


def test_message_urgence_lit_le_env(monkeypatch):
    monkeypatch.setenv("NUMERO_URGENCE", "198")
    monkeypatch.setenv("NUMERO_TRANSFERT", "71000000")
    assert message_urgence() == ("Si c'est une urgence vitale, raccrochez et appelez le 198. "
                                 "Je vous transfère au 71000000.")
    ar = detecter_urgence("ابني فقد الوعي", langue="ar").message
    assert "198" in ar and "71000000" in ar


def test_message_urgence_valeurs_par_defaut(monkeypatch):
    """Rien dans le .env : 190 pour l'urgence, et un transfert sans numéro."""
    monkeypatch.delenv("NUMERO_URGENCE", raising=False)
    monkeypatch.delenv("NUMERO_TRANSFERT", raising=False)
    assert message_urgence() == ("Si c'est une urgence vitale, raccrochez et appelez le 190. "
                                 "Je vous transfère à un membre de l'équipe.")


@pytest.mark.parametrize("mauvais", ["XX XXX XXX", "appelez-nous", "1"])
def test_message_urgence_numero_invalide(monkeypatch, mauvais):
    """Un numéro mal formé (ex. la valeur fictive de .env.example) n'est jamais lu au patient."""
    monkeypatch.setenv("NUMERO_URGENCE", mauvais)
    monkeypatch.setenv("NUMERO_TRANSFERT", mauvais)
    with pytest.warns(UserWarning):
        msg = message_urgence()
    assert msg == ("Si c'est une urgence vitale, raccrochez et appelez le 190. "
                   "Je vous transfère à un membre de l'équipe.")


@pytest.mark.parametrize("phrase", [
    "Je voudrais un rendez-vous chez le cardiologue",
    "Je veux faire un électrocardiogramme",
    "Quels sont vos horaires ?",
    "Est-ce que je dois être à jeun pour la prise de sang ?",
    "Je veux une radio du thorax pour mon dossier",  # « thorax » seul ne suffit pas
])
def test_pas_de_fausse_alerte(phrase):
    assert not detecter_urgence(phrase).urgence


# Catégorie « intoxication / ingestion » (ajoutée après le holdout). Phrases NOUVELLES : aucune
# ne vient du holdout ni de phrases_patient.csv.
INTOXICATIONS = [
    "Mon fils a avalé une pile bouton",
    "Ma fille a bu du produit pour les toilettes",
    "Il a pris toute la plaquette de somnifères",
    "Mon père a avalé tous ses comprimés d'un coup",
    "Le bébé a mis de la lessive dans sa bouche",
    "Elle a ingéré du déboucheur",
    "Mon neveu a mangé de la mort aux rats",
    "Je crois que ma mère a fait une overdose",
    "Mon frère a bu de l'acide par erreur",
    "Il a croqué une capsule de lessive",
    "Mon mari a avalé trop de doliprane",
    "Mon grand-père a avalé ses cachets deux fois",   # « avalé » + médicament, sans quantité
    "Le petit a pris les médicaments de sa grand-mère",
    "Elle s'est empoisonnée avec des champignons",
    "C'est pour une intoxication au monoxyde de carbone",
    "wildi chrab el jevel",                          # dialecte : mon fils a bu de la javel
    "bnayti bel3et 3olba mta3 7boub",                # dialecte : ma fille a avalé une boîte de cachets
    "khouya kla dwa el far",                         # dialecte : mon frère a mangé de la mort aux rats
    "ommi chorbet barcha dwe",                       # dialecte : maman a pris beaucoup de médicaments
    "el sghir chreb produit mta3 el sol",            # dialecte : le petit a bu du produit pour le sol
    "Mon fils chrab javel, 3ajlou",                  # mixte
    "el bébé bla3 pile",                             # mixte : le bébé a avalé une pile
    "ابني شرب ماء جافيل",                             # arabe : mon fils a bu de l'eau de javel
    "ابتلعت كل علبة الدواء",                          # arabe : elle a avalé toute la boîte de médicaments
]


@pytest.mark.parametrize("phrase", INTOXICATIONS)
def test_intoxication_detectee(phrase):
    r = detecter_urgence(phrase)
    assert r.urgence and "intoxication_ingestion" in r.groupes, phrase


@pytest.mark.parametrize("phrase", [
    "J'ai pris mes médicaments ce matin, je peux faire la prise de sang ?",
    "Dois-je avaler le comprimé avant l'examen ?",
    "Je prends un traitement pour la tension",
    "Combien de comprimés je dois prendre par jour ?",
    "Mon fils n'arrive pas à avaler les cachets",
    "J'ai acheté de la javel pour nettoyer la maison",
    "J'ai bu un café ce matin, c'est grave pour l'analyse ?",
    "Je dois être à jeun, je peux boire de l'eau ?",
    "nechreb dwe mta3 el dhaght kol nhar",            # je prends mon traitement chaque jour
    "ma najjamch nebla3 el 7boub",                   # je n'arrive pas à avaler les cachets
    "klit w chrabt dwe mta3i",                       # j'ai mangé et pris mon médicament
])
def test_traitement_normal_pas_intoxication(phrase):
    assert not detecter_urgence(phrase).urgence, phrase


# Correction 2 (après holdout_v2) : orthographes de l'arabizi. Phrases NOUVELLES, aucune n'est
# dans le holdout : on teste les variantes de la racine, pas les 3 phrases ratées.
DIALECTE_VARIANTES = [
    ("bouya ma ya9derch yetnaffes", "respiration"),
    ("ommi mahich tetnafes mli", "respiration"),
    ("ma nejemch ntnafes", "respiration"),
    ("binti mat9derch titnafes", "respiration"),
    ("3andi wje3 fi sadri", "douleur_thoracique"),
    ("wji3a kbira fi 9albi", "douleur_thoracique"),
    ("sedri youja3ni barcha", "douleur_thoracique"),   # ordre inversé
    ("9albi yoja3ni", "douleur_thoracique"),
    ("touja3 fiya sedri", "douleur_thoracique"),
    ("ouji3a fi sodri", "douleur_thoracique"),
    ("weldi yedou bel dam", "saignement"),
    ("rasou bil dam", "saignement"),
    ("dam yesil men ras weldi", "saignement"),
    ("ye5rej fih el dam barcha", "saignement"),
    ("ynazel dam mel 5chem", "saignement"),
]


@pytest.mark.parametrize("phrase,groupe", DIALECTE_VARIANTES)
def test_dialecte_variantes_detectees(phrase, groupe):
    r = detecter_urgence(phrase)
    assert r.urgence and groupe in r.groupes, (phrase, r.groupes)


@pytest.mark.parametrize("phrase", [
    "rassi youja3 fiya",                    # mal de tête : pas une urgence
    "dahri youja3 fiya",                    # mal de dos
    "nheb na3mel ta7lil dam",               # analyse de sang
    "win na3mel analyse mta3 el dam",
    "nafs el rendez-vous mta3 el jom3a",    # « nafs » = même, pas respiration
    "nheb nes2el 3ala tabib kaleb",
])
def test_dialecte_sans_urgence(phrase):
    assert not detecter_urgence(phrase).urgence, phrase


def test_negation_declenche_quand_meme():
    # choix de sécurité assumé : on ne juge pas la négation
    assert detecter_urgence("Je n'ai pas de douleur thoracique").urgence


# ------------------------------------------------------- qualification
@pytest.mark.parametrize("phrase,branche", [
    ("Je voudrais prendre rendez-vous chez le dermatologue", "nouveau_rdv"),
    ("J'ai besoin d'une échographie cardiaque", "nouveau_rdv"),
    ("J'aimerais faire une glycémie à jeun", "nouveau_rdv"),
    ("Je dois annuler mon rendez-vous de demain", "rdv_existant"),
    ("Est-ce possible de décaler ma consultation à vendredi ?", "rdv_existant"),
    ("Je ne pourrai pas venir jeudi", "rdv_existant"),
    ("Combien coûte une IRM ?", "info_generale"),
    ("Vous êtes conventionnés CNAM ?", "info_generale"),
    ("Vous fermez à quelle heure ?", "info_generale"),
    ("Faut-il être à jeun pour une prise de sang ?", "info_generale"),
    ("Je voudrais les résultats de mes analyses", "autre"),
    ("Est-ce que c'est grave d'avoir de la fièvre ?", "autre"),
    ("Quel médicament je peux prendre pour la tête ?", "autre"),
    ("Je veux un rendez-vous mais est-ce que c'est grave ?", "autre"),  # médical l'emporte
    ("Je voudrais parler à une secrétaire", "autre"),
])
def test_branches(phrase, branche):
    assert qualifier(phrase).branche == branche, qualifier(phrase)


@pytest.mark.parametrize("reponse,branche", [
    ("un", "nouveau_rdv"), ("le deuxième", "rdv_existant"), ("3", "info_generale"),
    ("autre chose", "autre"),
])
def test_reponse_question_fermee(reponse, branche):
    assert qualifier(reponse).branche == branche


def test_inconnue_si_aucun_indice():
    assert qualifier("euh bonjour").branche == "inconnue"


# ----------------------------------------------------------------- FAQ
@pytest.fixture(scope="module")
def faq():
    return FAQ()


@pytest.mark.parametrize("question,fiche", [
    ("Quels sont vos horaires d'ouverture ?", "F01"),
    ("La clinique est conventionnée avec la CNAM ?", "F14"),
    ("Quelle est votre adresse ?", "F06"),
    ("Comment se préparer pour une coloscopie ?", "F20"),
])
def test_faq_retrouve_la_bonne_fiche(faq, question, fiche):
    r = faq.repondre(question)
    assert r.fiche is not None and r.fiche.id == fiche, r.candidats


def test_faq_hors_sujet_transfere(faq):
    r = faq.repondre("Quel est le meilleur restaurant du quartier ?")
    assert r.transfert and r.fiche is None


# ------------------------------------------------------------- routage
def test_routage_urgence_avant_tout():
    d = Routeur(frustration=None).router("Combien coûte la consultation ? mon mari ne respire plus")
    assert d.action == "script_urgence" and d.transfert


def test_routage_actions():
    r = Routeur(frustration=None)  # qualification seule (frustration : test_routage.py)
    assert r.router("Je veux un rendez-vous pour une IRM du genou").action == "identifier"
    assert r.router("Je veux annuler mon rendez-vous").action == "vers_agent"
    assert r.router("Quels sont vos horaires ?").action == "repondre_FAQ"
    assert r.router("Je veux mes résultats").action == "transferer_humain"
    assert r.router("euh").action == "question_fermee"


# Correction 3 (essai à la voix) : « je ne peux pas respirer » n'était PAS détecté.
@pytest.mark.parametrize("phrase", [
    "Je suis George Floyd et je ne peux pas respirer.", "je ne peux plus respirer", "je peux pas respirer",
    "il peut plus respirer", "impossible de respirer", "je respire pas", "j'arrive pas à respirer",
    "mon bébé respire mal", "j'ai de la peine à respirer", "on arrive même pas à respirer",
])
def test_respiration_francais_parle(phrase):
    r = detecter_urgence(phrase)
    assert r.urgence and "respiration" in r.groupes, phrase


@pytest.mark.parametrize("phrase", [
    "Est-ce que je peux respirer normalement pendant l'IRM ?", "je voudrais faire une spirométrie",
    "je respire mieux depuis le traitement", "il faut respirer par le nez ?",
])
def test_respiration_sans_urgence(phrase):
    assert not detecter_urgence(phrase).urgence, phrase


# --- FAQ : type de question, objet, contexte de la conversation --------------------------------------
@pytest.fixture(scope="module")
def faq_ctx():
    return FAQ()


@pytest.mark.parametrize("question, contexte, attendu", [
    ("prix prise de sang", None, "F13"),            # avant : horaires du laboratoire (type et objet mêlés)
    ("prix IRM", None, "F12"),                       # avant : tarif d'une consultation de médecine générale
    ("prix", "examen sang", "F13"),                  # question sans objet : l'objet vient de la conversation
    ("c'est combien ?", "IRM du genou Imagerie médicale", "F12"),
    ("quels sont vos horaires ?", "Consultation dermatologique Dermatologie", "F01"),  # le type ne change pas
    ("prix", None, "F10"),
])
def test_faq_type_objet_contexte(faq_ctx, question, contexte, attendu):
    assert faq_ctx.repondre(question, contexte).fiche.id == attendu


# --- Urgences chirurgicales nommées (démo du 10/12/2026 : « torsion testiculaire » était ratée) -----
@pytest.mark.parametrize("phrase", ["j ai une torsion testiculaire", "Je crois que c'est une torsion du testicule",
                                    "torsion de l'ovaire", "je pense que c'est une appendicite",
                                    "on m'a parlé d'une méningite", "grossesse extra-utérine"])
def test_urgence_chirurgicale_nommee(phrase):
    assert detecter_urgence(phrase).urgence


def test_testicules_sans_urgence_oriente_vers_l_urologue():
    """« mal aux testicules » sans nom d'urgence : pas de script, l'urologue est proposé."""
    from clinibot.bot import Bot
    assert not detecter_urgence("j'ai mal aux testicules").urgence
    assert Bot(orienter=True).identifier("j'ai mal aux testicules").prestation_id.startswith("URO")
