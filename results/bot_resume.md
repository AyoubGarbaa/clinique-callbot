# Résultats du Bot niveau 1 (étape 5 / WP4)

Exécution « modele_seul » — Bot détaillé : **modèle 4 seul**. Phrases « nouveau RDV » : manuel = 100, gabarit = 181, gabarit+fautes = 181.

## 1. Identification de la prestation (phrases à action « identifier »)

| Jeu | n | top-1 | top-3 | identifiée directement | erreur confiante | clarification | filtre A (spécialité) |
|---|---|---|---|---|---|---|---|
| manuel | 65 | **60.0 %** | 70.8 % | 44.6 % | 6.2 % | 49.2 % | 76.9 % |
| gabarit | 181 | **65.2 %** | 76.2 % | 44.8 % | 2.8 % | 52.5 % | 69.6 % |
| gabarit+fautes | 181 | **47.5 %** | 57.5 % | 33.1 % | 1.1 % | 65.7 % | 53.6 % |

## 2. Symptômes seuls (principe directeur)

15 phrases. Médecine générale proposée : **100.0 %** · orientées vers un spécialiste : **0.0 %** (doit être 0 %).


## 3. Phrases ambiguës (paires confondables)

20 phrases. Le Bot clarifie : **65.0 %** · top-1 parmi les candidats attendus : 55.0 % · au moins un candidat attendu dans le top-3 : 75.0 %.

- « Je voudrais faire un truc pour le cœur, électro ou écho je ne sais plus » : attendu CAR-03|CAR-04, Bot → identifier CAR-04|NEU-03
- « C'est pour une écho, je suis une femme, pour le ventre » : attendu GYN-10|IMG-03|GYN-03, Bot → identifier IMG-04
- « Il me faut un scanner ou une IRM de la tête, je ne sais plus » : attendu IMG-06|IMG-08, Bot → identifier IMG-06|IMG-08
- « Je voudrais une radio du genou » : attendu IMG-02|IMG-09, Bot → identifier IMG-02|IMG-01
- « Il me faut un examen pour le sommeil, je ronfle » : attendu ORL-09|PNE-04, Bot → identifier ORL-09|PNE-04
- « J'ai mal aux articulations, rhumato ou orthopédiste ? » : attendu RHU-01|ORT-01, Bot → identifier ORT-01
- « Pour les lunettes, c'est une consultation ou juste la mesure de la vue ? » : attendu OPH-02|OPH-01, Bot → identifier OPH-02

## 4. Comparaison des variantes (top-1 / erreur confiante)

| Variante | manuel | gabarit | gabarit+fautes |
|---|---|---|---|
| gazetteer exact seul | 90.8 % / 3.1 % | 100.0 % / 0.0 % | 64.6 % / 1.1 % |
| gazetteer + flou, sans pénalité des paires | 98.5 % / 0.0 % | 100.0 % / 0.0 % | 96.1 % / 1.1 % |
| gazetteer + flou + pénalité des paires | 98.5 % / 0.0 % | 100.0 % / 0.0 % | 96.1 % / 0.6 % |
| gazetteer exact + modèle 4 (à la place du flou) | 93.8 % / 3.1 % | 100.0 % / 0.0 % | 72.4 % / 1.1 % |
| flou + modèle 4 en repli | 98.5 % / 0.0 % | 100.0 % / 0.0 % | 96.7 % / 0.6 % |
| flou + modèle 4 en repli et accord | 98.5 % / 0.0 % | 100.0 % / 0.0 % | 96.7 % / 0.6 % |
| modèle 4 seul (ni gazetteer ni flou) | 60.0 % / 6.2 % | 65.2 % / 2.8 % | 47.5 % / 1.1 % |

## 5. Erreurs de top-1 (phrases « identifier », hors fautes simulées)

- [manuel] « n7eb na5ou maw3ed m3a tbib snan » : attendu DEN-01, top-3 = aucun (clarifier, conf. 0.32) ← modèle 4 seul : PED-05 (0.32) ; sous le seuil
- [manuel] « Bonjour, c'est pour un détartrage » : attendu DEN-02, top-3 = aucun (clarifier, conf. 0.25) ← modèle 4 seul : ORT-06 (0.25) ; sous le seuil
- [manuel] « Ma fille doit voir l'orthodontiste pour un appareil dentaire » : attendu DEN-07, top-3 = aucun (clarifier, conf. 0.37) ← modèle 4 seul : DEN-07 (0.37) ; sous le seuil
- [manuel] « Je voudrais un rendez-vous chez la gynéco pour un frottis » : attendu GYN-06, top-3 = GYN-01 (identifier, conf. 0.89) ← modèle 4 seul : GYN-01 (0.89)
- [manuel] « Je suis enceinte de trois mois et je cherche un suivi de grossesse » : attendu GYN-02, top-3 = LAB-06|GYN-02 (clarifier, conf. 0.72) ← modèle 4 seul : LAB-06 (0.72) ; confirmation demandée
- [manuel] « Rendez-vous chez le dermatologue pour de l'acné s'il vous plaît » : attendu DER-03, top-3 = DER-01 (identifier, conf. 0.95) ← modèle 4 seul : DER-01 (0.95)
- [manuel] « Mon ophtalmo m'a demandé un champ visuel » : attendu OPH-05, top-3 = OPH-01|OPH-05|NEU-02 (clarifier, conf. 0.41) ← modèle 4 seul : OPH-01 (0.41) ; confirmation demandée
- [manuel] « Je voudrais un rendez-vous pour la cataracte de ma mère » : attendu OPH-07, top-3 = aucun (clarifier, conf. 0.16) ← modèle 4 seul : MG-01 (0.16) ; sous le seuil
- [manuel] « Mon fils louche un peu, je voudrais voir l'ophtalmologue » : attendu OPH-08, top-3 = OPH-01|OPH-08 (clarifier, conf. 0.67) ← modèle 4 seul : OPH-01 (0.67) ; confirmation demandée
- [manuel] « n7eb nna77i el jebira » : attendu ORT-08, top-3 = aucun (clarifier, conf. 0.34) ← modèle 4 seul : MG-06 (0.34) ; sous le seuil
- [manuel] « Je viens pour le contrôle après mon opération du genou » : attendu ORT-09, top-3 = ORT-10|ORT-09|KIN-01 (clarifier, conf. 0.6) ← modèle 4 seul : ORT-10 (0.60) ; confirmation demandée
- [manuel] « On m'a prescrit une spirométrie » : attendu PNE-02, top-3 = aucun (clarifier, conf. 0.13) ← modèle 4 seul : PNE-02 (0.13) ; sous le seuil
- [manuel] « Rendez-vous chez l'urologue s'il vous plaît, c'est pour la prostate » : attendu URO-01, top-3 = URO-02|END-01 (identifier, conf. 0.83) ← modèle 4 seul : URO-02 (0.83)
- [manuel] « J'ai une ordonnance pour dix séances de kiné pour le dos » : attendu KIN-02, top-3 = aucun (clarifier, conf. 0.32) ← modèle 4 seul : KIN-02 (0.32) ; sous le seuil
- [manuel] « Ma fille a un retard de langage, il faut un bilan d'orthophonie » : attendu PSY-05, top-3 = PSY-06|PSY-05 (clarifier, conf. 0.65) ← modèle 4 seul : PSY-06 (0.65) ; confirmation demandée
- [manuel] « Je voudrais voir un rhumatologue pour mon arthrose » : attendu RHU-03, top-3 = RHU-01|URO-01 (clarifier, conf. 0.7) ← modèle 4 seul : RHU-01 (0.70) ; confirmation demandée
- [manuel] « Il faut enlever mes points de suture » : attendu CHI-05, top-3 = aucun (clarifier, conf. 0.34) ← modèle 4 seul : CHI-05 (0.34) ; sous le seuil
- [manuel] « n7eb maw3ed m3a tbib el 3inin » : attendu OPH-01, top-3 = aucun (clarifier, conf. 0.4) ← modèle 4 seul : PED-05 (0.40) ; sous le seuil
- [manuel] « 3andi maw3ed lazem m3a tbib el galb » : attendu CAR-01, top-3 = aucun (clarifier, conf. 0.14) ← modèle 4 seul : PED-08 (0.14) ; sous le seuil
- [manuel] « allo ? allo ? oui je voulais le pédiatre pour ma fille » : attendu PED-01, top-3 = CHI-02|ORT-04 (clarifier, conf. 0.64) ← modèle 4 seul : CHI-02 (0.64) ; confirmation demandée
- [manuel] « J'ai très peur, je voudrais un rendez-vous vite chez le cardiologue » : attendu CAR-01, top-3 = CAR-02|CAR-04|CAR-01 (clarifier, conf. 0.43) ← modèle 4 seul : CAR-02 (0.43) ; confirmation demandée
- [manuel] « Je suis inquiète pour mon bébé, il faut le pédiatre » : attendu PED-01, top-3 = aucun (clarifier, conf. 0.23) ← modèle 4 seul : PED-01 (0.23) ; sous le seuil
- [manuel] « Je suis fatigué de cette maladie, il me faut le suivi diabète » : attendu END-03, top-3 = END-02|END-03 (clarifier, conf. 0.49) ← modèle 4 seul : END-02 (0.49) ; confirmation demandée
- [manuel] « Ma mère pleure tout le temps à cause de son dos, il faut un orthopédiste » : attendu ORT-04, top-3 = ORT-01 (identifier, conf. 0.91) ← modèle 4 seul : ORT-01 (0.91)
- [manuel] « rani 5ayef barcha, n7eb maw3ed m3a tbib el galb » : attendu CAR-01, top-3 = aucun (clarifier, conf. 0.19) ← modèle 4 seul : CHI-05 (0.19) ; sous le seuil
- [manuel] « C'est dur, on essaie d'avoir un enfant depuis trois ans, il faut la gynéco » : attendu GYN-11, top-3 = aucun (clarifier, conf. 0.19) ← modèle 4 seul : PED-01 (0.19) ; sous le seuil
- [gabarit] « n7eb na5ou rendez-vous tbib 3am » : attendu MG-01, top-3 = PED-05|CHI-05|GYN-02 (clarifier, conf. 0.6) ← modèle 4 seul : PED-05 (0.60) ; confirmation demandée
- [gabarit] « n7eb maw3ed renouveler ordonnance » : attendu MG-05, top-3 = PED-05|MG-05|PED-02 (clarifier, conf. 0.59) ← modèle 4 seul : PED-05 (0.59) ; confirmation demandée
- [gabarit] « J'aurais besoin d'un rendez-vous, bilan de santé » : attendu MG-07, top-3 = MG-01|MG-07 (clarifier, conf. 0.45) ← modèle 4 seul : MG-01 (0.45) ; confirmation demandée
- [gabarit] « n7eb maw3ed pédiatre » : attendu PED-01, top-3 = aucun (clarifier, conf. 0.35) ← modèle 4 seul : PED-05 (0.35) ; sous le seuil
- [gabarit] « n7eb maw3ed asthme enfant » : attendu PED-07, top-3 = PNE-03|PNE-05|PED-07 (clarifier, conf. 0.63) ← modèle 4 seul : PNE-03 (0.63) ; confirmation demandée
- [gabarit] « Bonjour, c'est pour taille enfant s'il vous plaît » : attendu PED-08, top-3 = aucun (clarifier, conf. 0.33) ← modèle 4 seul : PED-01 (0.33) ; sous le seuil
- [gabarit] « J'aurais besoin d'un rendez-vous, nouveau-né » : attendu PED-09, top-3 = aucun (clarifier, conf. 0.28) ← modèle 4 seul : MG-01 (0.28) ; sous le seuil
- [gabarit] « Est-ce que je peux avoir un créneau pour frottis ? » : attendu GYN-06, top-3 = aucun (clarifier, conf. 0.27) ← modèle 4 seul : GYN-06 (0.27) ; sous le seuil
- [gabarit] « Bonjour, c'est pour DIU s'il vous plaît » : attendu GYN-07, top-3 = aucun (clarifier, conf. 0.2) ← modèle 4 seul : CHI-02 (0.20) ; sous le seuil
- [gabarit] « J'aurais besoin d'un rendez-vous, retrait DIU » : attendu GYN-08, top-3 = PED-09|GYN-08 (clarifier, conf. 0.65) ← modèle 4 seul : PED-09 (0.65) ; confirmation demandée
- [gabarit] « n7eb maw3ed écho utérus » : attendu GYN-10, top-3 = aucun (clarifier, conf. 0.3) ← modèle 4 seul : IMG-04 (0.30) ; sous le seuil
- [gabarit] « C'est possible de prendre rendez-vous pour infertilité cette semaine ? » : attendu GYN-11, top-3 = aucun (clarifier, conf. 0.21) ← modèle 4 seul : GYN-12 (0.21) ; sous le seuil
- [gabarit] « n7eb maw3ed consultation cardio » : attendu CAR-01, top-3 = aucun (clarifier, conf. 0.39) ← modèle 4 seul : CAR-01 (0.39) ; sous le seuil
- [gabarit] « J'aurais besoin d'un rendez-vous, ETT » : attendu CAR-04, top-3 = aucun (clarifier, conf. 0.25) ← modèle 4 seul : CHI-02 (0.25) ; sous le seuil
- [gabarit] « C'est possible de prendre rendez-vous pour holter rythmique cette semaine ? » : attendu CAR-05, top-3 = aucun (clarifier, conf. 0.37) ← modèle 4 seul : CAR-05 (0.37) ; sous le seuil
- [gabarit] « Est-ce que je peux avoir un créneau pour vélo cardio ? » : attendu CAR-07, top-3 = CAR-10|CAR-07|CAR-08 (clarifier, conf. 0.47) ← modèle 4 seul : CAR-10 (0.47) ; confirmation demandée
- [gabarit] « Bonjour, c'est pour grains de beauté s'il vous plaît » : attendu DER-02, top-3 = CHI-02|DER-02|OPH-10 (clarifier, conf. 0.59) ← modèle 4 seul : CHI-02 (0.59) ; confirmation demandée
- [gabarit] « J'aurais besoin d'un rendez-vous, acné » : attendu DER-03, top-3 = ORT-01|DER-03|MG-01 (clarifier, conf. 0.48) ← modèle 4 seul : ORT-01 (0.48) ; confirmation demandée
- [gabarit] « n7eb na5ou rendez-vous verrues » : attendu DER-04, top-3 = PED-05|GYN-02|MG-06 (clarifier, conf. 0.42) ← modèle 4 seul : PED-05 (0.42) ; confirmation demandée
- [gabarit] « n7eb na5ou rendez-vous peeling » : attendu DER-08, top-3 = CHI-05|DEN-04|DER-08 (clarifier, conf. 0.43) ← modèle 4 seul : CHI-05 (0.43) ; confirmation demandée
- [gabarit] « J'aurais besoin d'un rendez-vous, gorge » : attendu ORL-01, top-3 = aucun (clarifier, conf. 0.19) ← modèle 4 seul : ORL-01 (0.19) ; sous le seuil
- [gabarit] « n7eb maw3ed sam3 » : attendu ORL-02, top-3 = PED-05|ORL-02|GYN-02 (clarifier, conf. 0.46) ← modèle 4 seul : PED-05 (0.46) ; confirmation demandée
- [gabarit] « C'est possible de prendre rendez-vous pour bouchon oreille cette semaine ? » : attendu ORL-03, top-3 = aucun (clarifier, conf. 0.29) ← modèle 4 seul : ORL-03 (0.29) ; sous le seuil
- [gabarit] « n7eb maw3ed tympan » : attendu ORL-08, top-3 = aucun (clarifier, conf. 0.27) ← modèle 4 seul : ORL-08 (0.27) ; sous le seuil
- [gabarit] « n7eb na5ou rendez-vous mesure vue » : attendu OPH-02, top-3 = PED-05|NEU-03|LAB-06 (clarifier, conf. 0.49) ← modèle 4 seul : PED-05 (0.49) ; confirmation demandée
- [gabarit] « J'aurais besoin d'un rendez-vous, fond d'oeil » : attendu OPH-03, top-3 = aucun (clarifier, conf. 0.26) ← modèle 4 seul : MG-01 (0.26) ; sous le seuil
- [gabarit] « n7eb maw3ed cataracte » : attendu OPH-07, top-3 = aucun (clarifier, conf. 0.27) ← modèle 4 seul : PED-05 (0.27) ; sous le seuil
- [gabarit] « Je voudrais un rendez-vous pour yeux enfant » : attendu OPH-08, top-3 = aucun (clarifier, conf. 0.37) ← modèle 4 seul : PED-01 (0.37) ; sous le seuil
- [gabarit] « J'aurais besoin d'un rendez-vous, dos » : attendu ORT-04, top-3 = aucun (clarifier, conf. 0.16) ← modèle 4 seul : ORT-04 (0.16) ; sous le seuil
- [gabarit] « J'aurais besoin d'un rendez-vous, poignet » : attendu ORT-05, top-3 = aucun (clarifier, conf. 0.36) ← modèle 4 seul : ORT-01 (0.36) ; sous le seuil
- [gabarit] « On m'a conseillé de faire cheville » : attendu ORT-06, top-3 = aucun (clarifier, conf. 0.15) ← modèle 4 seul : DER-04 (0.15) ; sous le seuil
- [gabarit] « J'aurais besoin d'un rendez-vous, piqûre épaule » : attendu ORT-07, top-3 = ORT-03 (identifier, conf. 0.87) ← modèle 4 seul : ORT-03 (0.87)
- [gabarit] « Bonjour, c'est pour enlever plâtre s'il vous plaît » : attendu ORT-08, top-3 = aucun (clarifier, conf. 0.34) ← modèle 4 seul : ORT-08 (0.34) ; sous le seuil
- [gabarit] « C'est possible de prendre rendez-vous pour gastro cette semaine ? » : attendu GAS-01, top-3 = aucun (clarifier, conf. 0.15) ← modèle 4 seul : MG-06 (0.15) ; sous le seuil
- [gabarit] « n7eb maw3ed kebda » : attendu GAS-04, top-3 = aucun (clarifier, conf. 0.29) ← modèle 4 seul : LAB-06 (0.29) ; sous le seuil
- [gabarit] « J'aurais besoin d'un rendez-vous, reflux » : attendu GAS-06, top-3 = aucun (clarifier, conf. 0.15) ← modèle 4 seul : RHU-01 (0.15) ; sous le seuil
- [gabarit] « n7eb na5ou rendez-vous goitre » : attendu END-05, top-3 = aucun (clarifier, conf. 0.39) ← modèle 4 seul : MG-06 (0.39) ; sous le seuil
- [gabarit] « n7eb na5ou rendez-vous pneumo » : attendu PNE-01, top-3 = aucun (clarifier, conf. 0.25) ← modèle 4 seul : DER-10 (0.25) ; sous le seuil
- [gabarit] « Est-ce que je peux avoir un créneau pour EFR ? » : attendu PNE-02, top-3 = aucun (clarifier, conf. 0.35) ← modèle 4 seul : NEU-03 (0.35) ; sous le seuil
- [gabarit] « C'est possible de prendre rendez-vous pour asthme cette semaine ? » : attendu PNE-03, top-3 = PED-07|PNE-03 (identifier, conf. 0.85) ← modèle 4 seul : PED-07 (0.85)
- [gabarit] « Je voudrais un rendez-vous pour écho vessie » : attendu URO-02, top-3 = CHI-02|IMG-04 (clarifier, conf. 0.77) ← modèle 4 seul : CHI-02 (0.77) ; confirmation demandée
- [gabarit] « Bonjour, c'est pour hsat s'il vous plaît » : attendu URO-03, top-3 = aucun (clarifier, conf. 0.24) ← modèle 4 seul : ORT-06 (0.24) ; sous le seuil
- [gabarit] « C'est possible de prendre rendez-vous pour débitmétrie cette semaine ? » : attendu URO-04, top-3 = aucun (clarifier, conf. 0.06) ← modèle 4 seul : PED-09 (0.06) ; sous le seuil
- [gabarit] « n7eb na5ou rendez-vous nettoyage dents » : attendu DEN-02, top-3 = DEN-04|DEN-02 (clarifier, conf. 0.52) ← modèle 4 seul : DEN-04 (0.52) ; confirmation demandée
- [gabarit] « Je voudrais un rendez-vous pour dévitalisation » : attendu DEN-05, top-3 = aucun (clarifier, conf. 0.16) ← modèle 4 seul : ORT-01 (0.16) ; sous le seuil
- [gabarit] « J'aurais besoin d'un rendez-vous, dents blanches » : attendu DEN-06, top-3 = DEN-01|DEN-06 (clarifier, conf. 0.67) ← modèle 4 seul : DEN-01 (0.67) ; confirmation demandée
- [gabarit] « n7eb maw3ed couronne » : attendu DEN-08, top-3 = PED-05 (clarifier, conf. 0.6) ← modèle 4 seul : PED-05 (0.60) ; confirmation demandée
- [gabarit] « Je voudrais un rendez-vous pour implant dentaire » : attendu DEN-09, top-3 = DEN-01|DEN-07|DEN-09 (clarifier, conf. 0.62) ← modèle 4 seul : DEN-01 (0.62) ; confirmation demandée
- [gabarit] « C'est possible de prendre rendez-vous pour pédodontie cette semaine ? » : attendu DEN-11, top-3 = aucun (clarifier, conf. 0.25) ← modèle 4 seul : DEN-11 (0.25) ; sous le seuil
- [gabarit] « Je voudrais un rendez-vous pour kiné genou » : attendu KIN-01, top-3 = ORT-02|KIN-01 (identifier, conf. 0.84) ← modèle 4 seul : ORT-02 (0.84)
- [gabarit] « Est-ce que je peux avoir un créneau pour kiné dos ? » : attendu KIN-02, top-3 = KIN-03|KIN-02 (clarifier, conf. 0.75) ← modèle 4 seul : KIN-03 (0.75) ; confirmation demandée
- [gabarit] « C'est possible de prendre rendez-vous pour périnée cette semaine ? » : attendu KIN-05, top-3 = aucun (clarifier, conf. 0.28) ← modèle 4 seul : MG-06 (0.28) ; sous le seuil
- [gabarit] « On m'a conseillé de faire bilan kiné » : attendu KIN-07, top-3 = LAB-08|KIN-07|CHI-05 (clarifier, conf. 0.48) ← modèle 4 seul : LAB-08 (0.48) ; confirmation demandée
- [gabarit] « Je voudrais un rendez-vous pour bilan rein » : attendu LAB-09, top-3 = aucun (clarifier, conf. 0.34) ← modèle 4 seul : END-08 (0.34) ; sous le seuil
- [gabarit] « J'aurais besoin d'un rendez-vous, hépatite B » : attendu LAB-10, top-3 = GAS-04|LAB-10 (identifier, conf. 0.84) ← modèle 4 seul : GAS-04 (0.84)
- [gabarit] « n7eb maw3ed radio os » : attendu IMG-02, top-3 = IMG-01|IMG-02|DEN-10 (clarifier, conf. 0.67) ← modèle 4 seul : IMG-01 (0.67) ; confirmation demandée
- [gabarit] « Je voudrais un rendez-vous pour écho ventre » : attendu IMG-03, top-3 = GAS-01|IMG-03 (identifier, conf. 0.84) ← modèle 4 seul : GAS-01 (0.84)
- [gabarit] « On m'a conseillé de faire écho mammaire » : attendu IMG-04, top-3 = aucun (clarifier, conf. 0.17) ← modèle 4 seul : OPH-08 (0.17) ; sous le seuil
- [gabarit] « n7eb maw3ed IRM genou » : attendu IMG-09, top-3 = aucun (clarifier, conf. 0.16) ← modèle 4 seul : ORL-10 (0.16) ; sous le seuil
- [gabarit] « J'aurais besoin d'un rendez-vous, ostéodensitométrie » : attendu IMG-11, top-3 = aucun (clarifier, conf. 0.23) ← modèle 4 seul : ORT-01 (0.23) ; sous le seuil
- [gabarit] « C'est possible de prendre rendez-vous pour varices cette semaine ? » : attendu IMG-12, top-3 = aucun (clarifier, conf. 0.13) ← modèle 4 seul : ORT-06 (0.13) ; sous le seuil
- [gabarit] « n7eb maw3ed ostéoporose » : attendu RHU-02, top-3 = aucun (clarifier, conf. 0.39) ← modèle 4 seul : IMG-11 (0.39) ; sous le seuil
- [gabarit] « C'est possible de prendre rendez-vous pour calculs vésicule cette semaine ? » : attendu CHI-03, top-3 = URO-03|CHI-03 (clarifier, conf. 0.8) ← modèle 4 seul : URO-03 (0.80) ; confirmation demandée

Latence moyenne : 48.5 ms par phrase (max 11049 ms).
