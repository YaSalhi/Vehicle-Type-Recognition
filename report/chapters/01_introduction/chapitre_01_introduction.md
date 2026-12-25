# Chapitre 1 — Introduction générale

> Responsable : Membre 3. Rédaction : Membre 2, le 25/12/2026. Statut : brouillon, **à relire par le Membre 3 et par tous**.

## 1.1 Contexte

Les caméras de surveillance routière produisent un flux d'images continu. En tirer automatiquement des informations sur les véhicules qui passent est utile à plusieurs applications :
- le comptage du trafic par catégorie, pour la planification des infrastructures ;
- la tarification différenciée des péages et des parkings ;
- le contrôle d'accès à certaines zones, par exemple interdites aux poids lourds ;
- la sécurité.

La vision par ordinateur appliquée aux véhicules a fait l'objet de nombreux travaux, résumés par plusieurs revues de la littérature [1, 2] (chapitre 2).

Parmi ces tâches, la **reconnaissance du type de véhicule** consiste à attribuer à une image de véhicule une catégorie, par exemple voiture, moto, camion ou minibus. Elle se distingue de deux autres tâches :
- la **détection**, qui localise les véhicules dans une scène ;
- la **reconnaissance fine** de la marque et du modèle.

Ce projet traite de la classification : l'image contient un seul véhicule, déjà recadré.

## 1.2 Problématique

Les méthodes les plus précises aujourd'hui reposent sur des réseaux de neurones profonds. Ces réseaux apprennent leurs propres caractéristiques, mais demandent beaucoup de calcul et beaucoup d'images, et leurs décisions sont difficiles à interpréter. Le projet étudie une alternative plus légère et entièrement maîtrisée :
- des **caractéristiques fixées à l'avance**, les coefficients de la transformée en cosinus discrète (DCT) ;
- un **classifieur classique**, la machine à vecteurs de support (SVM).

La question posée est la suivante : **une représentation de l'image réduite à quelques dizaines de coefficients DCT de basse fréquence suffit-elle à distinguer six types de véhicules, et avec quelle précision par rapport aux réseaux de neurones entraînés sur les mêmes images ?**

Les images utilisées compliquent la tâche. Elles sont petites (100 × 100 pixels) et de faible qualité, et ont été prises par une caméra de surveillance, souvent en faible luminosité [3]. Certaines classes se ressemblent beaucoup, comme le pick-up et la voiture, ou le camion et le minibus.

## 1.3 Objectifs

1. **Choisir et préparer un dataset public** documenté (source, licence, classes), puis le découper en ensembles d'entraînement, de validation et de test sans fuite d'information.
2. **Extraire des caractéristiques DCT** et étudier quels coefficients conserver.
3. **Entraîner et régler un SVM** (noyau, hyperparamètres) par un protocole qui n'utilise jamais l'ensemble de test pour faire des choix.
4. **Évaluer le modèle une seule fois sur le test** et analyser ses erreurs.
5. **Fournir une application** qui classe une image fournie par un utilisateur avec exactement la même chaîne de traitement que celle de l'entraînement. Une extension facultative traite la vidéo et la webcam.
6. **Rendre le travail reproductible** : code testé, expériences journalisées, décisions consignées.

## 1.4 Contributions

- Une chaîne complète **prétraitement → DCT → standardisation → SVM**, enregistrée sous la forme d'un pipeline unique. L'évaluation et l'application utilisent ce même fichier.
- Une **analyse des coefficients DCT** (compaction de l'énergie, pouvoir discriminant par classe) qui justifie la sélection de 64 coefficients basse fréquence dans l'ordre zigzag (chapitre 4).
- Un **réglage des hyperparamètres par validation croisée**, avec la règle « un écart-type » pour préférer un modèle simple (chapitre 6).
- Une **précision de 93,1 % sur l'ensemble de test** (IC 95 % : 91,0 – 94,7 %), du même ordre que le réseau convolutif léger proposé par les auteurs du dataset (92,9 %) [3]. Elle reste en dessous de leur réseau VGG16 affiné (99,2 %).
- Une **mesure de robustesse** sur des images de test perturbées : le modèle résiste au flou, à la compression et au bruit, mais il est très sensible au cadrage et à l'orientation du véhicule.
- Un **indicateur d'hésitation** fondé sur l'écart entre les deux meilleurs scores du SVM. Sur la validation, les images signalées sont mal classées environ cinq fois plus souvent que les autres.
- Une **application Streamlit** (image, photo webcam, vidéo sur une zone fixe), couverte par 214 tests automatiques, dont un test par critère d'acceptation du projet.

## 1.5 Organisation du travail

Le projet a été réalisé par trois personnes :
- **Membre 1** (MOUNIB Yahya) : données ;
- **Membre 2** (SALHI Yassine) : DCT, SVM et évaluation ;
- **Membre 3** (BENMAZZANE Nissrine) : application et intégration.

Les interfaces entre les modules ont été fixées dans un contrat d'intégration avant le développement. Le travail a été suivi sur un dépôt Git commun, avec une branche par membre et des fusions par demandes de fusion relues. Chaque choix structurant est consigné dans un journal des décisions.

## 1.6 Organisation du rapport

- Le **chapitre 2** présente l'état de l'art : tâches de reconnaissance des véhicules, caractéristiques classiques, DCT, SVM, apprentissage profond et datasets publics.
- Le **chapitre 3** décrit le dataset retenu, son exploration, son nettoyage, son découpage et le prétraitement des images.
- Le **chapitre 4** expose la méthode : la DCT, l'analyse qui a guidé le choix des coefficients, le SVM et le protocole expérimental.
- Le **chapitre 5** présente l'implémentation : architecture logicielle, modules, application et tests.
- Le **chapitre 6** rapporte les expériences et les résultats, puis les compare aux travaux des auteurs du dataset.
- Le **chapitre 7** conclut et propose des perspectives.

## Références du chapitre

[1] Z. Sun, G. Bebis, R. Miller, « On-Road Vehicle Detection: A Review », *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 28, n° 5, p. 694-711, 2006. doi:10.1109/TPAMI.2006.104.

[2] S. Sivaraman, M. M. Trivedi, « Looking at Vehicles on the Road: A Survey of Vision-Based Vehicle Detection, Tracking, and Behavior Analysis », *IEEE Transactions on Intelligent Transportation Systems*, vol. 14, n° 4, p. 1773-1795, 2013. doi:10.1109/TITS.2013.2266661.

[3] S. Tas, O. Sari, Y. Dalveren, S. Pazar, A. Kara, M. Derawi, « Deep Learning-Based Vehicle Classification for Low Quality Images », *Sensors*, vol. 22, n° 13, art. 4740, 2022. doi:10.3390/s22134740.
