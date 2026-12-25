# Reconnaissance du type de véhicule par transformée en cosinus discrète et machine à vecteurs de support {.unnumbered}

**Projet de Vision par ordinateur — Master MAICS, semestre 3**

MOUNIB Yahya, SALHI Yassine, BENMAZZANE Nissrine — Décembre 2026

Établissement : à compléter (établissement) · Encadrant : à compléter

# Résumé {.unnumbered}

Ce projet étudie la reconnaissance du type d'un véhicule (moto, voiture, poids lourd articulé, minibus, pick-up, camion) à partir d'une image, par une approche classique : des caractéristiques fréquentielles fixes et un classifieur à marge maximale. Nous utilisons le dataset public de Tas et al. (2022), qui comprend 4 800 petites images de faible qualité issues d'une caméra de surveillance. Après retrait de 5 doublons, il est découpé en ensembles d'entraînement, de validation et de test (70 / 15 / 15 %, stratifié).

Chaque image est convertie en niveaux de gris de 64 × 64 pixels. Nous en calculons la transformée en cosinus discrète (DCT) globale et gardons les 64 premiers coefficients dans l'ordre zigzag. L'analyse montre que l'information qui distingue les classes se concentre dans les basses fréquences. Les coefficients sont standardisés, puis classés par une machine à vecteurs de support (SVM) à noyau gaussien. Ses hyperparamètres sont choisis par validation croisée sur l'entraînement avec la règle « un écart-type ».

Évalué une seule fois sur 720 images de test, le modèle atteint 93,1 % de précision (intervalle de confiance à 95 % : 91,0 – 94,7 %). C'est un niveau comparable au réseau convolutif léger des auteurs du dataset (92,9 %), mais inférieur à leur réseau VGG16 affiné (99,2 %). Le modèle occupe 1,3 Mo et classe une image en 0,5 ms environ. Les erreurs portent surtout sur les paires camion / minibus et pick-up / voiture.

Le système est livré avec une application web qui classe une image, une photo de webcam ou une vidéo sur une zone fixe, et qui signale les prédictions hésitantes. Il est couvert par 214 tests automatiques. Sa principale limite est que toutes les images viennent d'une seule caméra. Sur des images de test perturbées, le modèle résiste au flou, à la compression et au bruit, mais il est très sensible au cadrage et à l'orientation : un véhicule vu dans l'autre sens n'est reconnu qu'à 30 %.

**Mots-clés :** reconnaissance de véhicules, transformée en cosinus discrète, machine à vecteurs de support, classification d'images, vision par ordinateur.

# Abstract {.unnumbered}

This project studies vehicle type recognition from a single image (motorcycle, car, articulated truck, minibus, pickup, truck) with a classical approach: fixed frequency-domain features and a maximum-margin classifier. We use the public dataset of Tas et al. (2022), which contains 4,800 small, low-quality images from a surveillance camera. After removing 5 duplicates, it is split into training, validation and test sets (70/15/15 %, stratified).

Each image is converted to a 64 × 64 grayscale image. We compute its global discrete cosine transform (DCT) and keep the first 64 coefficients in zigzag order. Our analysis shows that the information separating the classes is concentrated in the low frequencies. The coefficients are standardized and classified by a support vector machine (SVM) with a Gaussian kernel. Its hyperparameters are chosen by cross-validation on the training set with the one-standard-error rule.

Evaluated once on 720 test images, the model reaches 93.1 % accuracy (95 % confidence interval: 91.0–94.7 %). This is comparable to the lightweight convolutional network of the dataset authors (92.9 %), but below their fine-tuned VGG16 (99.2 %). The model takes 1.3 MB and classifies an image in about 0.5 ms. Most errors involve the truck/minibus and pickup/car pairs.

The system comes with a web application that classifies an image, a webcam photo or a video within a fixed region, and flags uncertain predictions. It is covered by 214 automated tests. Its main limitation is that all images come from a single camera. On perturbed test images, the model is robust to blur, compression and noise, but very sensitive to framing and orientation: a vehicle facing the other way is recognized only 30 % of the time.

**Keywords:** vehicle recognition, discrete cosine transform, support vector machine, image classification, computer vision.


# Chapitre 1 — Introduction générale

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


# Chapitre 2 — État de l'art

## 2.1 Introduction

Ce chapitre situe le projet par rapport aux travaux existants, en six sections :
- **2.2** : les tâches de vision par ordinateur liées aux véhicules ;
- **2.3** : les caractéristiques conçues à la main ;
- **2.4** : la DCT comme outil de description d'image ;
- **2.5** : les SVM ;
- **2.6** : l'apprentissage profond ;
- **2.7** : les datasets publics.

La section 2.8 compare les familles de méthodes et justifie le positionnement du projet.

## 2.2 Reconnaissance des véhicules : de quoi parle-t-on ?

Les revues de Sun, Bebis et Miller [1] puis de Sivaraman et Trivedi [2] organisent la vision appliquée aux véhicules en plusieurs tâches successives :
- la **détection**, qui trouve où se trouvent les véhicules dans une image ;
- le **suivi**, qui relie les détections d'une image à la suivante ;
- l'**analyse du comportement** ;
- la **classification**, qui dit de quel véhicule il s'agit.

La classification elle-même se décline à deux niveaux de finesse :
- le **type** (voiture, camion, bus, deux-roues…) ; c'est l'objet de ce projet ;
- la **marque et le modèle**, comme dans les travaux de Petrović et Cootes [4]. Cette reconnaissance fine exige des images nettes, souvent prises de face.

Une chaîne complète de surveillance enchaîne donc une détection et une classification. Nos images contiennent déjà un seul véhicule recadré : le projet ne traite que la seconde étape. Cette distinction est importante pour interpréter l'application (chapitre 5). Celle-ci classe une zone choisie par l'utilisateur mais ne détecte pas les véhicules dans une scène.

## 2.3 Caractéristiques conçues à la main

Avant l'apprentissage profond, la classification d'images reposait sur deux étapes séparées : extraire un vecteur de caractéristiques, puis le donner à un classifieur. Plusieurs familles de descripteurs ont dominé :

- **Gradients orientés.** Les histogrammes de gradients orientés (HOG) de Dalal et Triggs [5] décrivent la forme locale par la distribution des orientations de contours, dans de petites cellules. Associés à un SVM linéaire, ils sont devenus une référence pour la détection de piétons puis de véhicules [2]. Petrović et Cootes [4] montrent aussi que des représentations fondées sur les gradients, extraites de l'avant du véhicule, suffisent à reconnaître la marque et le modèle.
- **Points d'intérêt.** SIFT [6] détecte des points caractéristiques et décrit leur voisinage de façon invariante à l'échelle et à la rotation. Il convient bien à la mise en correspondance, mais il est moins adapté à de petites images de faible qualité, où peu de points stables existent.
- **Texture.** Les motifs binaires locaux (LBP) [7] codent chaque pixel par la comparaison avec ses voisins. Leur histogramme est un descripteur de texture simple, robuste aux variations de luminosité.
- **Représentations globales.** Plutôt que de décrire des détails locaux, on peut projeter toute l'image sur une base de fonctions et garder les composantes principales. C'est le principe des « eigenfaces » [8], qui utilisent une analyse en composantes principales, et des méthodes fondées sur la DCT (section 2.4).
- **Classifieurs en cascade.** Pour la détection rapide, Viola et Jones [9] combinent des caractéristiques de Haar très simples et une cascade de classifieurs renforcés (*boosting*). La méthode a été largement reprise pour les véhicules [1].

Ces méthodes ont un avantage commun : elles sont **légères, rapides et interprétables**. Leur limite est que les caractéristiques sont fixées à l'avance : si elles ne capturent pas ce qui distingue les classes, le classifieur ne peut pas le rattraper.

## 2.4 La DCT comme descripteur d'image

La transformée en cosinus discrète a été introduite par Ahmed, Natarajan et Rao [10]. Elle décompose un signal en une somme de cosinus de fréquences croissantes. Pour les images naturelles, elle **concentre l'essentiel de l'énergie dans quelques coefficients de basse fréquence**. C'est pour cette raison qu'elle est au cœur de la compression JPEG [11] : JPEG applique la DCT à des blocs de 8 × 8 pixels, parcourt les coefficients dans un ordre zigzag (des basses vers les hautes fréquences) et quantifie fortement les hautes fréquences.

Cette propriété de compaction en fait aussi un **outil de réduction de dimension** pour la reconnaissance. Hafed et Levine [12] l'utilisent pour la reconnaissance de visages. Ils gardent un petit nombre de coefficients DCT de basse fréquence de l'image entière, après une normalisation géométrique et lumineuse, et comparent cette approche aux eigenfaces (transformée de Karhunen-Loève). La DCT y apparaît comme une alternative crédible, dont la base de projection est fixe au lieu d'être apprise. Les avantages mis en avant sont les suivants :
- **base fixe** : aucune estimation sur les données n'est nécessaire, contrairement à l'analyse en composantes principales ;
- **calcul rapide**, par des algorithmes du type FFT ;
- **interprétation fréquentielle** : les basses fréquences décrivent la silhouette et la répartition de la luminosité, les hautes fréquences les détails fins et le bruit.

Deux variantes coexistent :
- la **DCT globale**, appliquée à toute l'image ;
- la **DCT par blocs**, comme dans JPEG, qui garde une information de position mais multiplie le nombre de coefficients.

Le chapitre 4 compare ces deux variantes sur nos images.

Nous n'avons pas trouvé de travail publié qui classe les **types de véhicules** avec des caractéristiques DCT et un SVM. Les travaux sur les véhicules utilisent surtout les gradients (HOG), les textures (LBP) ou, plus récemment, des réseaux de neurones. La DCT y apparaît surtout comme étape de prétraitement. Ce constat repose sur une recherche bibliographique limitée et ne prétend pas être exhaustif. Il fait de notre étude un essai de transposition, aux véhicules, d'une approche éprouvée pour les visages.

## 2.5 Les machines à vecteurs de support

Le SVM, formulé par Cortes et Vapnik [13], sépare deux classes par l'hyperplan qui maximise la marge, c'est-à-dire la distance aux exemples les plus proches. Ces exemples sont les vecteurs de support. Deux extensions le rendent adapté à des problèmes réels :
- la **marge souple** tolère des erreurs d'apprentissage, avec un coût réglé par le paramètre *C* ;
- l'**astuce du noyau** remplace le produit scalaire par une fonction noyau, comme le noyau gaussien (RBF), ce qui produit des frontières non linéaires sans calculer explicitement de nouvelles caractéristiques.

Plusieurs raisons ont fait du SVM le classifieur de référence des années 2000 en vision, notamment avec HOG [5] :
- il fonctionne bien avec des **vecteurs de dimension moyenne** et des **jeux de données de taille modeste** ;
- il a peu d'hyperparamètres ;
- son entraînement aboutit à une solution unique (problème convexe).

Hsu, Chang et Lin [14] donnent la démarche pratique que nous suivons :
1. standardiser les caractéristiques ;
2. essayer d'abord le noyau RBF ;
3. régler *C* et γ par validation croisée sur une grille logarithmique.

Pour plusieurs classes, la bibliothèque LIBSVM [15], utilisée par scikit-learn [16], combine des classifieurs « un contre un ».

## 2.6 Apprentissage profond

Depuis le succès d'AlexNet sur ImageNet [17], les réseaux de neurones convolutifs (CNN) dominent la classification d'images. Ils apprennent eux-mêmes une hiérarchie de caractéristiques, des contours aux parties d'objets. Des architectures plus profondes, comme VGG [18], ont encore amélioré les résultats. L'**apprentissage par transfert** permet d'adapter un réseau pré-entraîné sur ImageNet à un nouveau problème avec peu d'images, en réentraînant seulement ses dernières couches.

Pour les véhicules :
- **Type de véhicule** : Dong et al. [19] proposent un CNN semi-supervisé pour classer le type de véhicule sur le dataset BIT-Vehicle, qu'ils publient à cette occasion.
- **Détection et classification ensemble** : des détecteurs en une passe comme YOLO [20] localisent et classent les véhicules en même temps dans une scène, en temps réel.
- **Notre dataset** : les auteurs, Tas et al. [3], comparent un CNN léger qu'ils conçoivent (environ 17 000 paramètres) à un réseau VGG16 pré-entraîné dont ils réentraînent le dernier bloc. Leur CNN léger atteint 92,9 % de précision sur le test, et VGG16 affiné 99,2 % [3, section 3.3].

Ces réseaux sont plus précis, mais ils ont aussi des contreparties :
- ils demandent plus de données et de calcul, souvent un processeur graphique (GPU) pour l'entraînement ;
- leur réglage comporte beaucoup de choix (architecture, augmentation de données, taux d'apprentissage) ;
- leurs décisions sont difficiles à expliquer.

Pour un projet dont l'objectif est d'étudier une chaîne de traitement maîtrisée de bout en bout, ces contreparties justifient de partir d'une approche classique.

## 2.7 Datasets publics

Le tableau 2.1 résume les datasets examinés lors du choix des données. La comparaison détaillée, avec les licences, se trouve dans `docs/dataset_selection.md` ; le chapitre 3 justifie le choix du dataset retenu.

**Tableau 2.1 — Datasets publics de véhicules**

| Dataset | Images | Classes | Tâche | Remarque |
|---|---:|---|---|---|
| Tas et al., 2022 (Zenodo 6634554) [3] | 4 800 | 6 types | Type de véhicule | Images recadrées de 100 × 100 pixels, une caméra de surveillance, classes équilibrées, CC-BY 4.0 : **retenu** |
| BIT-Vehicle [19] | 9 850 | 6 types | Type de véhicule | Images 1 600 × 1 200 ou 1 920 × 1 080, vues de face, 60 % de berlines |
| MIO-TCD [21] | 648 959 (partie classification) | 11 classes | Type de véhicule, localisation | Caméras de trafic, volume très important, inclut piétons et fond |
| Stanford Cars [22] | 16 185 | 196 modèles | Marque et modèle | Photos du web, voitures uniquement |
| CompCars [23] | 208 826 | 1 716 modèles | Marque et modèle | Web et surveillance, accès sur accord |

Les deux derniers datasets relèvent de la reconnaissance fine et ne conviennent pas à notre problème. BIT-Vehicle et MIO-TCD pourraient servir à tester la robustesse du modèle sur d'autres caméras (chapitre 7).

## 2.8 Comparaison critique et positionnement

**Tableau 2.2 — Comparaison des familles de méthodes pour la classification du type de véhicule**

| Critère | Caractéristiques à la main + SVM (HOG, LBP, DCT…) | CNN léger entraîné de zéro | CNN pré-entraîné affiné (VGG16…) |
|---|---|---|---|
| Précision attendue | Bonne si les caractéristiques sont adaptées | Bonne | Très bonne |
| Données nécessaires | Quelques milliers d'images | Quelques milliers à dizaines de milliers | Peu, grâce au transfert |
| Calcul d'entraînement | Faible (processeur ordinaire, quelques secondes à minutes) | Moyen (GPU conseillé) | Élevé (GPU) |
| Taille du modèle | Faible | Faible | Élevée (millions de paramètres) |
| Interprétabilité | Bonne : on sait ce que représente chaque caractéristique | Faible | Faible |
| Points faibles | Plafond fixé par les caractéristiques ; sensibilité au cadrage et au point de vue | Réglage de l'architecture | Coût, dépendance au pré-entraînement |

Le projet se place dans la première colonne, pour trois raisons :
1. L'objectif pédagogique est d'étudier une chaîne de traitement dont chaque étape est comprise et mesurée.
2. La DCT a des propriétés connues (compaction, base fixe, rapidité) qui en font un bon candidat pour de petites images de faible qualité, où les descripteurs locaux comme SIFT trouvent peu de points stables.
3. Les résultats publiés par les auteurs du dataset [3] fournissent deux références sur les mêmes images : un CNN léger et un réseau affiné. Ils permettent de situer honnêtement notre approche (chapitre 6).

La question à laquelle les chapitres suivants répondent est donc : **jusqu'où une description purement fréquentielle et globale de l'image, sans apprentissage des caractéristiques, permet-elle d'aller ?**


# Chapitre 3 — Dataset et prétraitement

## 3.1 Introduction

La qualité d'un système de classification dépend d'abord des données qui servent à l'entraîner et à l'évaluer. Ce chapitre décrit le jeu de données retenu, l'analyse exploratoire menée pour en vérifier la qualité, le nettoyage effectué, le découpage en ensembles d'entraînement, de validation et de test, puis le prétraitement appliqué aux images avant l'extraction des caractéristiques DCT (chapitre 4).

Le projet porte sur la *reconnaissance du type* d'un véhicule : chaque image contient un seul véhicule déjà recadré, et le système doit lui attribuer une classe. Il ne s'agit pas de détecter des véhicules dans une scène.

## 3.2 Choix du dataset

### 3.2.1 Source

Nous utilisons le jeu de données *A Dataset Containing Tiny and Low Quality Images for Vehicle Classification*, publié sur Zenodo le 11 juin 2022 par Tas, Sari, Dalveren, Pazar, Kara et Derawi [24] et associé à l'article [3]. Ses principales caractéristiques sont résumées dans le tableau 3.1.

**Tableau 3.1 — Caractéristiques du dataset retenu**

| Caractéristique | Valeur |
|---|---|
| Référence | Zenodo, enregistrement 6634554, doi:10.5281/zenodo.6634554 |
| Licence | CC-BY 4.0 (usage libre, citation obligatoire) |
| Fichier | `Dataset (Vehicles).rar`, 28 978 626 octets, MD5 `a823506109b7e0fcd063551bfea18a59` |
| Nombre d'images | 4 800 |
| Classes | `bike`, `car`, `juggernaut`, `minibus`, `pickup`, `truck` |
| Images par classe | 800 |
| Format | JPEG, RGB, 100 × 100 pixels |
| Annotation | Étiquette de classe seule, donnée par le dossier (pas de boîte englobante) |
| Origine des images | Véhicules recadrés à la main dans les vidéos d'une caméra de surveillance filmant une place à Konya (Turquie) [3] |

Les auteurs ont publié en 2023 un second enregistrement (Zenodo 8282760) aux noms de fichiers identiques, mais dont les images diffèrent et qui contient 62 doublons exacts. Il n'est pas utilisé : notre découpage ne lui correspond pas. Nous avons vérifié que la copie utilisée dans le projet est identique, octet par octet, à l'archive officielle de l'enregistrement 6634554 (4 800 images sur 4 800).

### 3.2.2 Justification

Ce dataset a été retenu pour quatre raisons :

- **Adéquation avec la tâche** : une image correspond à un véhicule recadré et à une classe, ce qui correspond exactement à la classification d'images visée.
- **Équilibre** : 800 images par classe, ce qui évite de rééchantillonner ou de pondérer les classes.
- **Taille réduite des images** : à 100 × 100 pixels, les images se prêtent à une extraction de caractéristiques DCT et à un classifieur SVM, sans réseau profond.
- **Licence ouverte et accès simple** : archive de 29 Mo téléchargeable sans compte, sous licence CC-BY 4.0.

Sa principale faiblesse est sa faible variété : toutes les images proviennent d'une seule caméra fixe, donc d'un même point de vue et d'un même arrière-plan (voir section 3.7).

### 3.2.3 Classes

Les six classes d'origine sont conservées (tableau 3.2). Chaque classe reçoit un indice entier fixe, enregistré dans `data/metadata/class_mapping.json` et utilisé par tous les modules du projet.

**Tableau 3.2 — Classes et indices**

| Indice | Classe | Description |
|---|---|---|
| 0 | `bike` | Deux-roues motorisés (scooters, motos), quelques trois-roues |
| 1 | `car` | Voitures particulières et petits ludospaces |
| 2 | `juggernaut` | Poids lourds articulés (tracteur et semi-remorque, citernes, bennes) |
| 3 | `minibus` | Minibus et grands fourgons |
| 4 | `pickup` | Pick-up |
| 5 | `truck` | Camions porteurs légers (plateau, benne ou caisse) |

## 3.3 Analyse exploratoire

L'analyse exploratoire (notebook 01) vise à vérifier le format des images, la répartition des classes, la présence d'images défectueuses ou dupliquées, et l'homogénéité de l'éclairage.

### 3.3.1 Répartition des classes et format

Les 4 800 images se répartissent exactement en 800 images par classe, soit 16,67 % chacune (figure 3.1). Le dataset est donc parfaitement équilibré. Toutes les images ont le même format : 100 × 100 pixels, mode RGB, JPEG.

![](../figures/class_distribution.png)

**Figure 3.1 — Nombre d'images par classe dans le dataset brut.**

Cet équilibre a une conséquence pour l'évaluation : l'*accuracy* globale est une mesure pertinente, car elle n'est pas dominée par une classe majoritaire. Elle sera complétée par la matrice de confusion et le score F1 par classe (chapitre 6).

### 3.3.2 Exemples visuels

La figure 3.2 présente huit images tirées au hasard dans chaque classe. Toutes les vues sont prises en plongée, sous le même angle, sur le même fond de chaussée. Les images sont petites et peu nettes (flou, artefacts de compression), ce qui correspond à l'objectif annoncé par les auteurs : des images de faible qualité.

![](../figures/samples_per_class.png)

**Figure 3.2 — Huit exemples tirés au hasard par classe (graine 42).**

L'inspection visuelle n'a révélé aucune erreur d'étiquetage flagrante, mais quelques cas ambigus : un véhicule à trois roues rangé dans `bike`, de petits camions de `truck` proches des pick-up, et des utilitaires de `car` proches des minibus. Ces ressemblances entre classes laissent prévoir des confusions entre `truck` et `pickup` d'une part, entre `car` et `minibus` d'autre part.

### 3.3.3 Luminosité

Pour chaque image, nous avons calculé le niveau de gris moyen (de 0 à 255). Le tableau 3.3 et la figure 3.3 en donnent la distribution par classe.

**Tableau 3.3 — Niveau de gris moyen par image, par classe**

| Classe | Moyenne | Écart-type | Minimum | Médiane | Maximum |
|---|---|---|---|---|---|
| `bike` | 143,7 | 12,9 | 103,4 | 144,3 | 173,6 |
| `car` | 136,9 | 14,6 | 93,7 | 137,5 | 176,5 |
| `juggernaut` | 132,2 | 13,4 | 94,9 | 131,8 | 171,5 |
| `minibus` | 141,4 | 14,4 | 92,8 | 144,2 | 176,4 |
| `pickup` | 131,5 | 15,4 | 87,7 | 131,1 | 177,9 |
| `truck` | 135,3 | 13,8 | 96,0 | 134,8 | 183,2 |

![](../figures/brightness_per_class.png)

**Figure 3.3 — Distribution du niveau de gris moyen par image, par classe.**

Les moyennes par classe restent proches (de 131,5 pour `pickup` à 143,7 pour `bike`), alors que la dispersion à l'intérieur de chaque classe est forte (écart-type de 13 à 15 niveaux, valeurs de 88 à 183). La luminosité varie donc surtout selon les conditions de prise de vue (heure, météo) et ne permet pas, à elle seule, de distinguer les classes. Le classifieur devra s'appuyer sur la forme des véhicules plutôt que sur leur luminosité.

## 3.4 Nettoyage

Le nettoyage est réalisé par la fonction `clean_dataset` (module `src/data/data_cleaner.py`) **avant** le découpage, afin qu'une même image ne puisse pas se retrouver à la fois en entraînement et en test. Il comporte trois contrôles.

**Images corrompues.** Chaque fichier est ouvert et décodé entièrement. Aucune image corrompue n'a été trouvée.

**Doublons exacts.** Deux fichiers dont le contenu est identique ont la même empreinte MD5. Nous avons trouvé 5 doublons exacts, tous dans la classe `truck` (tableau 3.4). Pour chaque paire, la première image est conservée et la seconde retirée. Aucun contenu n'apparaît dans deux classes différentes : il n'y a donc pas d'étiquette contradictoire.

**Tableau 3.4 — Doublons exacts retirés**

| Image conservée | Image retirée |
|---|---|
| `truck/truck1.jpg` | `truck/truck653.jpg` |
| `truck/truck112.jpg` | `truck/truck654.jpg` |
| `truck/truck642.jpg` | `truck/truck665.jpg` |
| `truck/truck643.jpg` | `truck/truck666.jpg` |
| `truck/truck644.jpg` | `truck/truck669.jpg` |

**Quasi-doublons.** Les images étant extraites de vidéos, deux images successives d'un même véhicule peuvent être presque identiques sans être des doublons exacts. Nous avons recherché ces cas avec un hachage perceptuel (*average hash* : image réduite à 8 × 8 pixels en niveaux de gris, puis seuillée à sa moyenne). Cette méthode a signalé 149 candidats. La comparaison des pixels montre qu'il s'agit presque toujours de faux positifs : sur des images sombres et floues, un hachage de 64 bits est trop grossier et associe des images différentes. Une seule paire est réellement très proche, `car/car59.jpg` et `car/car60.jpg`. Elle a été conservée, ces images n'étant pas identiques.

**Bilan.** Sur les 4 800 images, 4 795 sont conservées : 800 par classe, sauf `truck` qui en compte 795.

## 3.5 Découpage en ensembles d'entraînement, de validation et de test

Les 4 795 images sont réparties en trois ensembles :

- **entraînement (70 %)** : apprentissage du SVM ;
- **validation (15 %)** : choix des paramètres (coefficients DCT retenus, noyau et hyperparamètres du SVM) ;
- **test (15 %)** : évaluation finale, utilisée une seule fois.

Le découpage est **stratifié** : chaque classe est répartie dans les mêmes proportions dans les trois ensembles. Il est réalisé avec `train_test_split` de scikit-learn et une graine fixe (42), puis enregistré dans `data/metadata/dataset_split.csv` (une ligne par image : chemin relatif, classe, ensemble). Tous les membres de l'équipe utilisent ainsi exactement les mêmes ensembles, et les résultats sont reproductibles.

**Tableau 3.5 — Effectifs par classe et par ensemble**

| Classe | Entraînement | Validation | Test | Total |
|---|---|---|---|---|
| `bike` | 560 | 120 | 120 | 800 |
| `car` | 560 | 120 | 120 | 800 |
| `juggernaut` | 560 | 120 | 120 | 800 |
| `minibus` | 560 | 120 | 120 | 800 |
| `pickup` | 560 | 120 | 120 | 800 |
| `truck` | 555 | 120 | 120 | 795 |
| **Total** | **3 355** | **720** | **720** | **4 795** |

![](../figures/split_distribution.png)

**Figure 3.4 — Répartition des images de chaque classe entre entraînement, validation et test.**

Les proportions sont respectées à 0,2 point près : 70,0 / 15,0 / 15,0 % pour chaque classe, 69,8 / 15,1 / 15,1 % pour `truck`, dont l'ensemble d'entraînement compte 5 images de moins à cause des doublons retirés. Nous avons vérifié qu'aucun doublon exact n'est présent dans deux ensembles différents.

## 3.6 Prétraitement des images

### 3.6.1 Étapes

Chaque image est transformée par la fonction `preprocess_image` (module `src/preprocessing/image_preprocessor.py`) en trois étapes :

1. **Conversion en niveaux de gris** avec la bibliothèque Pillow (`convert("L")`), qui applique la formule de luminance de la recommandation ITU-R 601-2 :
   *Y = 0,299 R + 0,587 G + 0,114 B*.
2. **Redimensionnement** de 100 × 100 à 64 × 64 pixels par interpolation bilinéaire.
3. **Normalisation** des valeurs de pixels de [0, 255] vers [0, 1], en nombres flottants sur 32 bits (`float32`).

Chaque image devient ainsi un tableau de forme (64, 64, 1). Pour l'ensemble d'entraînement, on obtient un tableau de forme (3 355, 64, 64, 1) ; pour la validation et le test, (720, 64, 64, 1). Les étiquettes sont les indices du tableau 3.2.

![](../figures/before_after_preprocessing.png)

**Figure 3.5 — Une image d'entraînement par classe, avant (100 × 100, RGB) et après prétraitement (64 × 64, niveaux de gris, [0, 1]).**

**Principe du redimensionnement.** Réduire une image revient à remplacer chaque petit groupe de pixels voisins par une moyenne, dans laquelle les pixels les plus proches comptent le plus. Le rapport entre les deux tailles est de 100 / 64 = 1,5625. Le centre du nouveau pixel numéro *i* se situe donc à la position (*i* + 0,5) × 1,5625 dans l'image d'origine. Chaque pixel d'origine reçoit un poids qui diminue avec sa distance *d* à ce centre :

*poids = 1 − d / 1,5625* (et 0 si *d* dépasse 1,5625).

Les poids sont ensuite divisés par leur somme, pour que leur total soit égal à 1. Le tableau 3.6 donne l'exemple du nouveau pixel numéro 10, dont le centre se situe à la position 10,5 × 1,5625 ≈ 16,41. Le pixel 15 y pèse plus que le pixel 17, car il est plus proche de ce centre.

**Tableau 3.6 — Calcul des poids pour le nouveau pixel numéro 10, sur un axe**

| Pixel d'origine | Position du centre | Distance *d* | Poids brut | Poids final |
|---|---:|---:|---:|---:|
| 15 | 15,5 | 0,91 | 0,42 | 25 % |
| 16 | 16,5 | 0,09 | 0,94 | 57 % |
| 17 | 17,5 | 1,09 | 0,30 | 18 % |

L'image ayant deux dimensions, le calcul se fait en deux étapes successives : la première réduit la largeur (100 × 100 vers 64 × 100, en largeur × hauteur), la seconde part de ce résultat et réduit la hauteur (64 × 100 vers 64 × 64). Le tableau 3.7 illustre ce calcul sur un groupe de 3 × 3 pixels, avec les poids du tableau 3.6 dans les deux directions.

**Tableau 3.7 — Exemple de calcul d'un nouveau pixel à partir de 3 × 3 pixels (valeurs fictives)**

| Ligne | Gauche (25 %) | Centre (57 %) | Droite (18 %) | Étape 1 : moyenne horizontale |
|---|---:|---:|---:|---:|
| Haut (25 %) | 100 | 120 | 200 | 129,4 |
| Milieu (57 %) | 110 | 130 | 210 | 139,4 |
| Bas (18 %) | 90 | 100 | 180 | 111,9 |

Étape 2, moyenne verticale : 0,25 × 129,4 + 0,57 × 139,4 + 0,18 × 111,9 ≈ **132**.

Les neuf pixels sont ainsi remplacés par un seul, de valeur 132. La forme générale du véhicule est conservée, mais les différences entre pixels voisins, c'est-à-dire les détails les plus fins, sont atténuées.

### 3.6.2 Justification des choix

**Niveaux de gris.** La DCT est appliquée à une seule composante d'intensité. Le passage en niveaux de gris divise par trois le volume de données et concentre l'information sur la forme et les contours du véhicule. En contrepartie, l'information de couleur est perdue ; elle est peu pertinente ici, la couleur d'un véhicule ne dépendant pas de son type.

**Taille 64 × 64.** La réduction de 100 × 100 à 64 × 64 supprime environ 59 % des pixels (4 096 au lieu de 10 000), ce qui réduit la mémoire nécessaire et le coût du calcul de la DCT, tout en conservant la silhouette du véhicule (figure 3.5). Le coût d'entraînement du SVM dépend, lui, du nombre de coefficients DCT retenus et non directement de la taille de l'image. Le côté de 64 pixels est en outre un multiple de 8, ce qui permet un découpage exact en blocs de 8 × 8 si cette option est retenue pour la DCT (chapitre 4). La taille reste un paramètre (`IMG_SIZE`) et peut être modifiée si les expériences le justifient.

**Interpolation bilinéaire.** Elle évite l'effet d'escalier de l'interpolation au plus proche voisin, qui ajouterait des hautes fréquences artificielles et perturberait les coefficients DCT.

**Normalisation dans [0, 1].** La division par 255 exprime les pixels dans une plage standard, indépendante du codage sur 8 bits, sans modifier leurs valeurs relatives. Elle ne corrige pas les différences d'éclairage entre images. La DCT étant linéaire, cette division multiplie tous les coefficients par un même facteur et ne rééquilibre pas leurs amplitudes. Or le SVM est sensible à ces écarts d'amplitude ; leur traitement par standardisation des coefficients DCT relève de la méthodologie (chapitre 4).

### 3.6.3 Effet sur la distribution des pixels

Sur un échantillon de 200 images d'entraînement, les niveaux de gris bruts couvrent tout l'intervalle [0, 255], avec une moyenne de 138,9. Après prétraitement, les valeurs sont comprises entre 0,043 et 0,953, avec une moyenne de 0,545 (figure 3.6). La forme de la distribution est conservée ; l'interpolation bilinéaire, qui moyenne des pixels voisins, élimine seulement les valeurs extrêmes isolées.

![](../figures/pixel_histograms.png)

**Figure 3.6 — Distribution des valeurs de pixels avant (niveaux de gris, [0, 255]) et après prétraitement ([0, 1]), sur 200 images d'entraînement.**

### 3.6.4 Cohérence entre entraînement et utilisation

Le même prétraitement doit être appliqué aux images d'entraînement et aux images soumises à l'application finale ; sinon, le modèle reçoit des entrées différentes de celles qu'il a apprises. Pour le garantir, tous les modules appellent la même fonction `preprocess_image`, et les paramètres sont fixés dans le contrat d'intégration de l'équipe (`docs/integration_contract.md`). Un point demande une attention particulière : la bibliothèque OpenCV, utilisée pour lire les images d'une caméra ou d'une vidéo, fournit les canaux dans l'ordre BGR. L'image doit être convertie en RGB avant le prétraitement, faute de quoi la conversion en niveaux de gris donne des valeurs différentes.

### 3.6.5 Données préparées

Pour éviter de relire et retraiter les 4 795 images à chaque expérience, les tableaux prétraités sont enregistrés une fois pour toutes dans `data/processed/` (un fichier `arrays.npz` par ensemble, contenant les images, les étiquettes, les chemins d'origine et les noms des classes). Ils sont produits par la commande `python scripts/prepare_dataset.py --export` et relus par la fonction `load_processed`, en 0,4 s contre environ 4 s pour un retraitement complet. Le script vérifie aussi que toutes les images du découpage existent, qu'aucun doublon exact n'est présent dans le découpage et que les classes correspondent à `class_mapping.json`. Un test automatique contrôle que les tableaux enregistrés sont identiques à ceux obtenus en retraitant les images.

## 3.7 Limites

- **Une seule caméra.** Toutes les images proviennent du même point de vue et du même arrière-plan. Les performances mesurées sur l'ensemble de test, issu de la même caméra, risquent d'être optimistes par rapport à des images d'une autre caméra ou d'un autre lieu.
- **Pas d'identifiant de séquence.** Les images sont extraites de vidéos, mais rien n'indique quelles images montrent le même véhicule. Le découpage aléatoire peut donc placer deux vues proches d'un même véhicule dans deux ensembles différents. Les doublons exacts ont été retirés et le hachage perceptuel n'a trouvé qu'une paire très proche, mais ce contrôle n'est pas exhaustif. Cette paire (`car59` en entraînement, `car60` en validation) touche l'ensemble de validation, pas celui de test.
- **Classes visuellement proches.** Les ressemblances `truck` / `pickup` et `car` / `minibus` relevées à la section 3.3.2 sont des sources probables d'erreur.
- **Faible résolution.** À 100 × 100 pixels, puis 64 × 64 après prétraitement, les détails fins (roues, vitrages) sont peu visibles.
- **Perte de la couleur.** Le passage en niveaux de gris supprime une information qui pourrait, dans certains cas, aider à séparer des classes.

## 3.8 Conclusion

Le dataset retenu compte 4 800 images de véhicules réparties en six classes équilibrées. Après nettoyage (aucune image corrompue, 5 doublons exacts retirés), 4 795 images sont conservées et réparties de manière stratifiée et reproductible entre entraînement (3 355), validation (720) et test (720). Chaque image est convertie en niveaux de gris, redimensionnée à 64 × 64 pixels et normalisée dans [0, 1]. Ces tableaux constituent l'entrée de l'extraction de caractéristiques par DCT présentée au chapitre 4.


# Chapitre 4 — Méthodologie

## 4.1 Introduction

Le chapitre 3 a produit, pour chaque image, un tableau de 64 × 64 pixels en niveaux de gris, à valeurs dans [0, 1]. Ce chapitre décrit comment ces images sont transformées en classes de véhicules. La méthode suit une chaîne classique en vision par ordinateur : on extrait d'abord des caractéristiques de l'image, puis on les donne à un classifieur.

- **Caractéristiques** : coefficients de la transformée en cosinus discrète (DCT), qui décrit l'image comme une somme de motifs de fréquences croissantes. On ne garde que les coefficients de basse fréquence.
- **Classifieur** : machine à vecteurs de support (SVM), précédée d'une standardisation des coefficients.

Le tableau 4.1 résume la chaîne. Les sections 4.2 et 4.3 présentent la DCT et l'analyse qui a guidé le choix des coefficients ; la section 4.4 présente le SVM ; la section 4.5 décrit le pipeline qui relie ces étapes, et la section 4.6 le protocole expérimental suivi pour régler et évaluer le système. Les résultats chiffrés complets des expériences sont présentés au chapitre 6.

**Tableau 4.1 — Chaîne de traitement, pour une image**

| Étape | Entrée | Sortie | Module |
|---|---|---|---|
| Prétraitement (chapitre 3) | Image JPEG, 100 × 100, RGB | Tableau 64 × 64 × 1, `float32`, [0, 1] | `src/preprocessing/image_preprocessor.py` |
| DCT globale | Tableau 64 × 64 | 4 096 coefficients | `src/features/dct_extractor.py` |
| Sélection zigzag | 4 096 coefficients | 64 coefficients de basse fréquence | `src/features/dct_extractor.py` |
| Standardisation | Vecteur de 64 valeurs | Vecteur de 64 valeurs centrées réduites | `StandardScaler` (scikit-learn) |
| SVM à noyau RBF | Vecteur de 64 valeurs | Indice de classe (0 à 5) | `SVC` (scikit-learn) |

## 4.2 La transformée en cosinus discrète

### 4.2.1 Définition

La DCT a été proposée par Ahmed, Natarajan et Rao [10]. Nous utilisons sa forme la plus courante, la DCT de type II, en version orthonormée. Pour une image *f* de taille *M* × *N* (ici 64 × 64), le coefficient de fréquence (*u*, *v*) vaut :

$$
C(u, v) = \alpha_M(u)\,\alpha_N(v) \sum_{x=0}^{M-1} \sum_{y=0}^{N-1} f(x, y)\,
\cos\!\left[\frac{\pi (2x+1) u}{2M}\right] \cos\!\left[\frac{\pi (2y+1) v}{2N}\right]
$$

avec $\alpha_M(0) = \sqrt{1/M}$ et $\alpha_M(u) = \sqrt{2/M}$ pour $u \geq 1$ (de même pour $\alpha_N$). On obtient autant de coefficients que de pixels : 4 096 pour une image 64 × 64.

Plusieurs propriétés justifient son emploi :

- **Coefficients réels.** Contrairement à la transformée de Fourier, la DCT ne produit pas de nombres complexes : chaque coefficient est directement une caractéristique numérique.
- **Séparabilité.** La DCT 2D se calcule comme une DCT 1D sur les lignes, puis une DCT 1D sur les colonnes, avec des algorithmes rapides dérivés de la FFT. L'extraction pour les 3 355 images d'entraînement prend environ 0,2 s.
- **Orthonormalité.** La transformée conserve l'énergie (somme des carrés des valeurs) et elle est inversible : on peut reconstruire l'image à partir de ses coefficients, ce qui permet de visualiser l'information conservée (section 4.3.2).
- **Interprétation fréquentielle.** Le coefficient *C*(0, 0), appelé coefficient DC, est proportionnel à la moyenne de l'image : avec la normalisation orthonormée, il vaut 64 fois la moyenne des pixels, soit environ 34 en moyenne sur nos images. Les coefficients de faibles indices (*u*, *v*) décrivent les variations lentes (forme générale, grandes zones claires ou sombres) ; les indices élevés décrivent les variations rapides (contours fins, texture, bruit, artefacts de compression).

Dans le code, la DCT est calculée par `scipy.fft.dctn` avec l'option `norm="ortho"`.

### 4.2.2 Intérêt pour la classification

Pour des images naturelles, dont les pixels voisins sont fortement corrélés, la DCT concentre l'essentiel de l'énergie dans un petit nombre de coefficients de basse fréquence : c'est la propriété de **compaction de l'énergie**, qui la rend proche de la transformée de Karhunen-Loève optimale [25]. C'est pour cette raison qu'elle est à la base de la compression JPEG [11] : on y conserve les basses fréquences et on quantifie fortement les hautes.

Pour la classification, cette propriété permet de résumer une image de 4 096 pixels par quelques dizaines de nombres qui décrivent sa structure globale. On réduit ainsi la dimension des données avant le SVM, ce qui accélère l'apprentissage et limite le surapprentissage, tout en écartant une partie du bruit, porté surtout par les hautes fréquences. Dans notre cas, la silhouette du véhicule (longueur, hauteur, présence d'une cabine ou d'une remorque) est une information de basse fréquence : c'est elle qui distingue les classes, plus que les détails fins, peu visibles à cette résolution (chapitre 3, section 3.7).

### 4.2.3 Ordre zigzag

Pour garder « les *n* coefficients de plus basse fréquence », il faut ordonner les coefficients. Nous reprenons l'ordre zigzag de JPEG [11] : on parcourt la matrice des coefficients diagonale par diagonale, à *u* + *v* croissant, en alternant le sens de parcours. Les dix premiers coefficients sont ainsi :

(0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0)

où le premier indice est la ligne et le second la colonne. Garder les *n* premiers coefficients dans cet ordre revient à garder un triangle de basses fréquences dans le coin supérieur gauche de la matrice, en traitant de façon équilibrée les fréquences horizontales et verticales. Avec *n* = 64, on conserve les diagonales *u* + *v* ≤ 9 complètes (55 coefficients) et 9 coefficients de la diagonale suivante.

### 4.2.4 DCT globale et DCT par blocs

Deux façons d'appliquer la DCT ont été comparées (figure 4.1) :

- **DCT globale** : une seule DCT sur l'image 64 × 64 entière, dont on garde les *n* premiers coefficients zigzag. Le vecteur de caractéristiques a *n* composantes. Chaque coefficient décrit un motif qui s'étend sur toute l'image.
- **DCT par blocs** : l'image est découpée en 64 blocs de 8 × 8 pixels, comme dans JPEG. On calcule la DCT de chaque bloc, on garde ses *n* premiers coefficients zigzag, et on concatène les blocs ligne par ligne. Le vecteur a 64 × *n* composantes. Cette variante décrit le contenu local de chaque zone de l'image ; avec *n* = 1, elle se réduit à une vignette 8 × 8 de l'image (la moyenne de chaque bloc).

![](../figures/dct_exemple.png)

**Figure 4.1 — Une image d'entraînement (classe `car`), sa DCT globale et sa DCT par blocs 8 × 8 (logarithme de la valeur absolue des coefficients).**

Dans les deux cas, les grandes valeurs se trouvent en haut à gauche, c'est-à-dire aux basses fréquences ; pour la DCT par blocs, cette structure se répète dans chaque bloc.

L'extraction est implémentée dans la classe `DCTExtractor`, qui suit l'interface des transformateurs de scikit-learn (méthodes `fit` et `transform`). Elle mémorise la taille des images vues à l'entraînement et refuse une image de taille différente, ce qui empêche d'appliquer le modèle à une image mal prétraitée.

## 4.3 Analyse des coefficients DCT

Avant toute expérience de classification, nous avons étudié les coefficients DCT des 3 355 images d'**entraînement** (notebook 03). Les ensembles de validation et de test n'ont pas été utilisés à cette étape, afin que le choix des coefficients ne dépende pas des images d'évaluation.

### 4.3.1 Compaction de l'énergie

Le coefficient DC porte à lui seul 91,7 % de l'énergie totale de l'image en DCT globale, et 96,9 % en DCT par blocs. Or il ne code que la luminosité moyenne, dont le chapitre 3 a montré qu'elle varie surtout avec les conditions de prise de vue et distingue mal les classes. Le critère habituel, « part de l'énergie totale conservée », n'est donc pas adapté : un seul coefficient suffit à dépasser 90 %. Nous mesurons plutôt la part de l'énergie **hors DC**, qui correspond aux variations autour de la moyenne, donc à la forme du véhicule (tableau 4.2 et figure 4.2).

**Tableau 4.2 — Nombre de coefficients nécessaires pour conserver une part de l'énergie hors DC (moyenne sur l'ensemble d'entraînement)**

| Part de l'énergie hors DC | DCT globale : *n* | DCT par blocs 8 × 8 : *n* par bloc (dimension) |
|---|---|---|
| 90 % | 538 | 24 (1 536) |
| 95 % | 1 104 | 34 (2 176) |
| 99 % | 2 564 | 50 (3 200) |

![](../figures/dct_compaction_energie.png)

**Figure 4.2 — Part de l'énergie hors DC conservée selon le nombre de coefficients, pour la DCT globale (échelle logarithmique) et la DCT par blocs 8 × 8.**

La compaction est réelle mais progressive : en DCT globale, 64 coefficients conservent 70,4 % de l'énergie hors DC, 256 en conservent 83,8 % et 1 024 en conservent 94,5 %. En DCT par blocs, 10 coefficients par bloc (640 au total) en conservent 74,4 %. Si l'on raisonnait uniquement sur l'énergie, il faudrait plusieurs centaines de coefficients.

### 4.3.2 Reconstructions

La figure 4.3 montre des images reconstruites par DCT inverse à partir des seuls coefficients conservés, les autres étant mis à zéro.

![](../figures/dct_reconstructions.png)

**Figure 4.3 — Une image d'entraînement par classe, reconstruite à partir des 16, 64, 256 et 1 024 premiers coefficients de la DCT globale, et de 1, 3 et 10 coefficients par bloc 8 × 8.**

Avec 64 coefficients globaux, l'image est floue mais la silhouette du véhicule reste reconnaissable ; avec 256, la forme et les grands détails sont restitués. En DCT par blocs, 10 coefficients par bloc donnent une image proche de l'originale, avec un effet de blocs visible.

### 4.3.3 Pouvoir discriminant des coefficients

Conserver de l'énergie n'est pas le but : il faut conserver ce qui **distingue les classes**. Pour le mesurer, nous avons calculé pour chaque coefficient *j* le rapport de Fisher [26], qui compare la dispersion des moyennes de classe à la dispersion à l'intérieur des classes :

$$
F_j = \frac{\sum_{k} n_k \left(\mu_{k,j} - \mu_j\right)^2}{\sum_{k} \sum_{i \in k} \left(x_{i,j} - \mu_{k,j}\right)^2}
$$

où $x_{i,j}$ est la valeur du coefficient *j* pour l'image *i*, $\mu_{k,j}$ sa moyenne dans la classe *k* (qui compte $n_k$ images) et $\mu_j$ sa moyenne générale. Un rapport élevé signifie que le coefficient prend des valeurs différentes selon la classe et voisines à l'intérieur d'une classe. Le calcul porte sur les 256 coefficients globaux du carré 16 × 16 de plus basse fréquence, ordonnés en zigzag et regroupés par tranches (tableau 4.3). Jusqu'au rang 119, cet ordre coïncide avec le parcours zigzag de toute la matrice ; au-delà, la dernière tranche du tableau en diffère légèrement.

**Tableau 4.3 — Rapport de Fisher moyen par tranche de coefficients zigzag (DCT globale, ensemble d'entraînement)**

| Coefficients (rang zigzag) | Rapport de Fisher moyen |
|---|---|
| 0 (DC) | 0,088 |
| 1 à 15 | 0,274 |
| 16 à 63 | 0,098 |
| 64 à 127 | 0,028 |
| 128 à 255 | 0,007 |

Le pouvoir discriminant est maximal pour les coefficients 1 à 15, encore notable de 16 à 63, puis s'effondre : par rapport à la tranche 16 à 63, il est divisé par 3,5 de 64 à 127, et par 14 de 128 à 255. Le coefficient DC est peu discriminant (0,088), ce qui confirme l'analyse de la luminosité du chapitre 3. **L'information utile au classement est donc concentrée dans les quelque 64 premiers coefficients**, alors que l'énergie, elle, est répartie sur plusieurs centaines. Au-delà, on ajoute surtout des détails propres à chaque image et du bruit, qui risquent de gêner le classifieur.

La figure 4.4 compare les spectres moyens des six classes.

![](../figures/dct_spectres_par_classe.png)

**Figure 4.4 — En haut : moyenne par classe du logarithme de |C(u, v)| pour les 16 × 16 coefficients globaux de plus basse fréquence. En bas : écart de chaque classe à la moyenne générale (rouge : plus élevé, bleu : plus faible).**

Les classes `bike` et `juggernaut` ont les spectres les plus distincts : les deux-roues sont petits et étroits, les poids lourds articulés longs et massifs. Les spectres de `car`, `pickup` et `truck` sont proches, ce qui laisse prévoir des confusions entre ces classes, en accord avec l'inspection visuelle du chapitre 3.

### 4.3.4 Conséquences pour la méthode

Cette analyse a conduit à trois choix :

1. **Garder un petit nombre de coefficients de basse fréquence**, de l'ordre de quelques dizaines, plutôt que de viser une part d'énergie élevée. Les valeurs de *n* comparées ensuite avec le SVM vont de 16 à 512 en DCT globale, et de 1 à 10 coefficients par bloc en DCT par blocs.
2. **Conserver le coefficient DC.** Il est peu discriminant seul, mais il permet au classifieur de tenir compte de la luminosité globale pour interpréter les autres coefficients. Après standardisation (section 4.4.4), il ne pèse pas plus qu'un autre coefficient.
3. **Standardiser les coefficients.** Leurs ordres de grandeur sont très différents : sur l'ensemble d'entraînement, la valeur absolue moyenne est d'environ 34 pour le DC, 1,3 pour les rangs 1 à 15, 0,5 pour les rangs 16 à 63 et 0,01 pour les plus hautes fréquences. Sans standardisation, les distances calculées par le SVM seraient dominées par les tout premiers coefficients.

## 4.4 Classification par SVM

### 4.4.1 Principe

La machine à vecteurs de support [13] est un classifieur binaire qui sépare deux classes par l'hyperplan de **marge maximale**, c'est-à-dire l'hyperplan le plus éloigné des exemples les plus proches de chaque classe. Pour des données qui ne sont pas parfaitement séparables, la formulation à marge souple autorise des erreurs, pénalisées par un paramètre *C*. Avec des étiquettes $y_i \in \{-1, +1\}$, l'apprentissage résout :

$$
\min_{w,\,b,\,\xi}\; \frac{1}{2}\lVert w \rVert^2 + C \sum_{i=1}^{m} \xi_i
\quad \text{sous les contraintes} \quad
y_i\left(w^\top \phi(x_i) + b\right) \geq 1 - \xi_i,\;\; \xi_i \geq 0
$$

où $\phi$ envoie les caractéristiques dans un espace de plus grande dimension. Le premier terme élargit la marge, le second pénalise les exemples mal placés.

- Un **petit *C*** tolère davantage d'erreurs d'entraînement et donne une frontière plus régulière.
- Un **grand *C*** cherche à classer correctement tous les exemples d'entraînement, au risque de surapprendre.

La résolution de ce problème sous sa forme duale donne une fonction de décision qui ne dépend que de produits scalaires entre exemples :

$$
f(x) = \sum_{i=1}^{m} \alpha_i\, y_i\, K(x_i, x) + b
$$

Seuls les exemples pour lesquels $\alpha_i > 0$, appelés **vecteurs de support**, interviennent. La fonction $K(x, x') = \phi(x)^\top \phi(x')$ est le **noyau** : elle permet d'obtenir une frontière non linéaire sans jamais calculer $\phi$ explicitement.

### 4.4.2 Noyaux

Trois noyaux ont été comparés :

- **linéaire** : $K(x, x') = x^\top x'$ ; la frontière est un hyperplan dans l'espace des coefficients DCT ;
- **polynomial** : $K(x, x') = (\gamma\, x^\top x' + r)^d$, avec le degré par défaut de scikit-learn, *d* = 3 ;
- **gaussien (RBF)** : $K(x, x') = \exp\left(-\gamma \lVert x - x' \rVert^2\right)$.

Le noyau RBF mesure la ressemblance de deux images par la distance entre leurs vecteurs de coefficients. Le paramètre γ fixe la portée de cette ressemblance :

- **γ grand** : seules les images très proches se ressemblent ; la frontière suit de près les exemples d'entraînement (risque de surapprentissage).
- **γ petit** : la frontière devient très lisse, presque linéaire.

Les paramètres *C* et γ interagissent et doivent être réglés ensemble, par une recherche sur grille avec validation croisée, comme le recommandent les auteurs de LIBSVM [14].

Lors des premiers essais (chapitre 6), le noyau RBF a obtenu 84,9 à 85,8 % de précision sur l'ensemble de validation, contre 74,4 à 76,0 % pour le noyau linéaire et 73,1 à 78,2 % pour le noyau polynomial, avec les mêmes 256 coefficients. Les classes ne sont donc pas linéairement séparables dans l'espace des coefficients DCT, et seul le noyau RBF a été conservé pour la suite.

### 4.4.3 Passage à six classes

Le SVM est un classifieur binaire. L'implémentation utilisée, `SVC` de scikit-learn [16], qui repose sur LIBSVM [15], traite le cas multiclasse par la stratégie **un contre un** : elle entraîne un SVM pour chaque paire de classes, soit 6 × 5 / 2 = 15 classifieurs, et attribue à une image la classe qui recueille le plus de votes. Pour l'application, les votes et les valeurs des 15 fonctions de décision sont regroupés en un score par classe (forme « un contre tous » de `decision_function`). Ces scores ordonnent les classes mais ne sont pas des probabilités : le modèle n'est pas calibré, et l'application ne doit pas les présenter comme des pourcentages de confiance.

### 4.4.4 Standardisation

Chaque coefficient est centré et réduit :

$$
z_j = \frac{x_j - \mu_j}{\sigma_j}
$$

où $\mu_j$ et $\sigma_j$ sont la moyenne et l'écart-type du coefficient *j* **sur les images d'entraînement uniquement**. Ces deux valeurs sont apprises une fois, puis appliquées telles quelles aux images de validation, de test et de l'application.

Le noyau RBF repose sur une distance euclidienne, à laquelle chaque coefficient contribue en proportion de sa dispersion. Parmi les 64 coefficients retenus, l'écart-type va de 3,7 pour le DC à environ 1,3 pour les rangs 1 à 15 et 0,6 pour les rangs 16 à 63. Sans standardisation, la distance serait dominée par le DC et les tout premiers coefficients, et les rangs 16 à 63, qui portent encore une information discriminante (tableau 4.3), compteraient peu. Lors des premiers essais, la standardisation a apporté 1,7 point de précision sur l'ensemble de validation (85,8 % contre 84,2 %).

## 4.5 Pipeline

Les trois étapes apprises (extraction DCT, standardisation, SVM) sont réunies dans un objet `Pipeline` de scikit-learn, construit par la fonction `build_pipeline` (module `src/models/svm_classifier.py`) :

```
DCTExtractor  →  StandardScaler  →  SVC
   "dct"            "scaler"        "svm"
```

Ce choix a trois avantages :

- **Pas de fuite d'information.** Lors de la validation croisée, le pipeline entier est réentraîné sur chaque sous-ensemble d'apprentissage : la moyenne et l'écart-type de la standardisation ne sont jamais calculés sur les images servant à l'évaluation.
- **Un seul objet à enregistrer.** Le modèle final est un fichier unique (`models/trained/dct_svm_pipeline.joblib`) qui contient toutes les étapes apprises. L'application le charge et l'appelle sur une image prétraitée, sans réimplémenter la DCT ni la standardisation (`docs/integration_contract.md`).
- **Réglage uniforme.** Les paramètres de toutes les étapes se règlent de la même manière (par exemple `dct__n_coeffs` ou `svm__C`), ce qui permet de chercher conjointement la sélection DCT et les hyperparamètres du SVM.

La configuration retenue à l'issue du protocole décrit à la section 4.6 est donnée dans le tableau 4.4.

**Tableau 4.4 — Configuration retenue (proposée, décisions D004 et D005)**

| Paramètre | Valeur |
|---|---|
| DCT | Globale, type II orthonormée, sur l'image 64 × 64 |
| Coefficients conservés | 64 premiers dans l'ordre zigzag, DC compris |
| Dimension du vecteur de caractéristiques | 64 |
| Standardisation | Oui (`StandardScaler`, apprise sur l'entraînement) |
| Noyau | RBF |
| *C* | 3 |
| γ | 0,02 |
| Multiclasse | Un contre un (15 classifieurs binaires) |
| Données d'apprentissage | Ensemble d'entraînement (3 355 images) |

## 4.6 Protocole expérimental

### 4.6.1 Rôle des trois ensembles

Le protocole repose sur une séparation stricte des rôles des ensembles définis au chapitre 3 :

- **entraînement (3 355 images)** : analyse des coefficients DCT, apprentissage des modèles et validation croisée ;
- **validation (720 images)** : comparaison des premières configurations, puis confirmation de la configuration retenue ;
- **test (720 images)** : évaluation finale, **réalisée une seule fois**, après que tous les choix ont été arrêtés.

Une configuration choisie parce qu'elle obtient le meilleur score sur un ensemble donne, sur ce même ensemble, une estimation optimiste de ses performances. Réserver le test à une seule mesure garantit que la précision annoncée au chapitre 6 n'est pas biaisée par nos choix.

### 4.6.2 Étapes

Le réglage s'est déroulé en quatre étapes, chacune s'appuyant sur la précédente.

**1. Analyse des coefficients** (notebook 03, ensemble d'entraînement). Elle est décrite à la section 4.3 et a fixé les valeurs de *n* à comparer.

**2. Premiers essais** (notebook 04, partie 1). Chaque configuration est entraînée sur l'ensemble d'entraînement et évaluée sur la validation. Vingt et une configurations ont été essayées :

- une configuration de référence (DCT globale, 256 coefficients, RBF, *C* = 10) ;
- la même configuration avec et sans standardisation ;
- les trois noyaux, avec deux valeurs de *C* chacun ;
- la sélection DCT : globale avec *n* ∈ {16, 32, 48, 64, 128, 256, 512}, par blocs avec *n* ∈ {1, 2, 3, 6, 10}.

Ces essais ont montré que le nombre de coefficients est le paramètre le plus influent, et que la DCT globale fait mieux que la DCT par blocs. Ils avaient toutefois une limite : avec le réglage par défaut `gamma="scale"`, γ vaut 1/*n* après standardisation, si bien que changer *n* change aussi γ.

**3. Recherche conjointe des hyperparamètres** (notebook 04, partie 2). Pour séparer ces deux effets, *n*, *C* et γ ont été cherchés ensemble sur une grille de 200 configurations :

- DCT globale, *n* ∈ {32, 48, 64, 80, 96, 128} ;
- *C* ∈ {1, 3, 10, 30, 100} ;
- γ ∈ {0,002 ; 0,005 ; 0,01 ; 0,02 ; 0,05}, valeurs fixes indépendantes de *n* ;
- pour comparaison, DCT par blocs avec 1 ou 2 coefficients par bloc, avec les mêmes *C* et γ.

Chaque configuration est évaluée par **validation croisée stratifiée à 5 plis sur l'ensemble d'entraînement seul** (`StratifiedKFold`, mélange avec la graine 42). L'ensemble d'entraînement est partagé en 5 parties de même composition par classe ; le pipeline est entraîné 5 fois sur 4 parties et évalué sur la partie restante. Le score d'une configuration est la moyenne des 5 précisions, accompagnée de son erreur standard (écart-type divisé par √5). L'ensemble de validation n'intervient pas dans cette étape.

**4. Choix et confirmation.** Plutôt que de prendre simplement la configuration au meilleur score moyen, nous appliquons la **règle « un écart-type »** [27] : parmi les configurations dont le score est à moins d'une erreur standard de la meilleure, on retient la plus simple. Une configuration est jugée plus simple si elle utilise moins de coefficients, puis, à égalité, si elle a un *C* plus petit (marge plus souple), puis un γ plus petit (frontière plus lisse). Les écarts inférieurs à l'erreur standard ne sont pas significatifs, et à performances équivalentes, un modèle plus simple généralise en général mieux.

La meilleure configuration en validation croisée (*n* = 80, *C* = 10, γ = 0,01) obtient 89,75 % ± 0,61. Dix-sept configurations sont à moins d'une erreur standard de ce score ; la plus simple est **DCT globale, 64 coefficients, *C* = 3, γ = 0,02**, avec 89,60 %. Cette configuration a ensuite été entraînée sur tout l'ensemble d'entraînement et évaluée sur la validation, qui n'avait servi à aucun choix dans cette étape : elle y obtient 92,6 %, contre 89,9 % pour la meilleure configuration en validation croisée. Le détail de ces résultats est présenté au chapitre 6.

**Évaluation finale.** Le modèle retenu, entraîné sur l'ensemble d'entraînement, est appliqué une seule fois à l'ensemble de test (notebook 05).

### 4.6.3 Métriques

Les six classes étant équilibrées (chapitre 3), la **précision globale** (proportion d'images bien classées, *accuracy*) est la métrique principale. Elle est accompagnée de son **intervalle de confiance à 95 %**, calculé par la méthode de Wilson [28], car une précision mesurée sur 720 images reste incertaine d'environ ± 2 points. Pour *k* images bien classées sur *N*, avec $\hat{p} = k/N$ et *z* = 1,96 :

$$
\frac{\hat{p} + \frac{z^2}{2N} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{N} + \frac{z^2}{4N^2}}}{1 + \frac{z^2}{N}}
$$

Elle est complétée par :

- la **précision**, le **rappel** et le **score F1 de chaque classe**, ainsi que leurs moyennes non pondérées (« macro ») ;
- la **précision équilibrée** (moyenne des rappels par classe), qui diffère peu de la précision globale ici puisque les classes sont équilibrées ;
- la **matrice de confusion**, dont les lignes sont les vraies classes et les colonnes les classes prédites, pour identifier les paires de classes confondues ;
- le **temps de prédiction** par image, pour vérifier que le système convient à une utilisation interactive.

Ces métriques sont calculées par les modules `src/evaluation/metrics.py` et `src/evaluation/confusion_matrix.py`.

### 4.6.4 Reproductibilité

Toutes les sources d'aléa sont fixées :

- le découpage des données est enregistré dans `data/metadata/dataset_split.csv` ;
- la validation croisée utilise la graine 42 ;
- l'apprentissage du SVM est déterministe.

Chaque essai est ajouté au journal `results/logs/experiments.jsonl` (configuration, scores, temps), et les tableaux de résultats sont enregistrés dans `results/metrics/`. Le modèle final est accompagné d'une fiche (`dct_svm_pipeline.json`) qui donne sa configuration, ses classes, les versions des bibliothèques et ses résultats. Des tests automatiques vérifient :

- l'extraction DCT : dimensions, ordre zigzag, découpage en blocs ;
- le pipeline et la recherche d'hyperparamètres ;
- les métriques ;
- le module de prédiction de l'application, qui retrouve, à partir des fichiers image bruts, les prédictions de l'évaluation finale.

Enfin, le notebook 06 réentraîne la configuration retenue et vérifie que l'on retrouve à l'identique le modèle enregistré, les métriques, la matrice de confusion et les prédictions publiés.

## 4.7 Limites de la méthode

- **Sensibilité à la position.** La DCT globale décrit l'image entière : un même véhicule décalé ou à une autre échelle dans l'image donne des coefficients différents. La méthode fonctionne ici parce que les véhicules sont recadrés et vus sous le même angle (chapitre 3) ; elle serait moins robuste sur des images prises sous d'autres points de vue. Le chapitre 6 (section 6.5.4) le mesure : un décalage de 10 % de la largeur fait perdre 23 points de précision, et un véhicule retourné horizontalement n'est plus reconnu qu'à 30 %.
- **Information limitée.** Garder 64 coefficients de basse fréquence élimine volontairement les détails fins, comme les roues, les vitrages ou les inscriptions, qui pourraient aider à séparer des classes proches comme `pickup` et `truck`. L'image est en outre en niveaux de gris (chapitre 3).
- **Grille discrète.** *C* et γ n'ont été cherchés que sur 5 valeurs chacun ; un réglage plus fin pourrait gagner quelques dixièmes de point, du même ordre que l'incertitude des mesures.
- **Choix sur l'ensemble de validation lors des premiers essais.** L'étape 2 a sélectionné la meilleure configuration parmi 21 essais (18 configurations distinctes, la référence ayant été répétée) sur le même ensemble de validation, ce qui rend son score légèrement optimiste. C'est pour cette raison que le choix final repose sur la validation croisée et que l'estimation finale vient du test.
- **Un seul découpage.** Toutes les mesures reposent sur un seul découpage aléatoire des données, issues d'une seule caméra. Elles ne disent pas comment le modèle se comporterait sur des images d'une autre source.
- **Pas de probabilités.** Le SVM fournit une classe et des scores, mais pas de probabilité calibrée. Obtenir une probabilité demanderait une étape de calibration supplémentaire.

## 4.8 Conclusion

La méthode retenue représente chaque image prétraitée par les 64 premiers coefficients, dans l'ordre zigzag, de sa DCT globale. Elle standardise ces coefficients, puis les classe avec un SVM à noyau RBF (*C* = 3, γ = 0,02). Le choix des coefficients repose sur une analyse menée sur l'ensemble d'entraînement : l'information qui distingue les classes se concentre dans les basses fréquences, bien plus que l'énergie de l'image. Les hyperparamètres ont été choisis par validation croisée sur l'ensemble d'entraînement et par la règle « un écart-type », puis confirmés sur la validation. L'ensemble de test est resté réservé à une évaluation unique. Le chapitre 6 présente les résultats de ces expériences et cette évaluation finale.


# Chapitre 5 — Implémentation

## 5.1 Introduction

Les chapitres 3 et 4 ont décrit la préparation des données et la méthode. Ce chapitre présente leur mise en œuvre logicielle :
- l'environnement de développement (5.2) ;
- l'architecture et les modules (5.3) ;
- la sauvegarde du modèle et le module de prédiction (5.4) ;
- l'application (5.5) et l'indicateur d'hésitation (5.6) ;
- l'extension vidéo et webcam (5.7) ;
- les tests (5.8).

Un principe guide toute l'implémentation : **l'entraînement et l'utilisation partagent exactement le même code** de prétraitement et d'extraction des caractéristiques. Sans ce principe, une image donnerait des coefficients DCT différents à l'entraînement et à l'utilisation, et le modèle se tromperait sans que rien ne le signale.

## 5.2 Environnement

**Tableau 5.1 — Environnement de développement et d'exécution**

| Élément | Choix |
|---|---|
| Langage | Python 3.14 (3.12 au minimum, imposé par les versions de NumPy, SciPy et scikit-learn) |
| Calcul et apprentissage | NumPy 2.5, SciPy 1.18 (DCT : `scipy.fft.dctn`), scikit-learn 1.10 (`StandardScaler`, `SVC`, `Pipeline`, validation croisée), pandas 3.1 |
| Images et vidéo | Pillow 13 (lecture, redimensionnement bilinéaire), OpenCV 5.1 (vidéo et webcam) |
| Application | Streamlit 1.69 |
| Tests | pytest 9.2 ; `streamlit.testing` pour exécuter l'application sans navigateur |
| Expériences | Notebooks Jupyter 01 à 06, exécutés de bout en bout |
| Gestion de versions | Git et GitHub, une branche par membre, fusion par demandes de fusion relues |

Les versions exactes sont figées dans `requirements.txt`. Tout l'entraînement tourne sur un processeur ordinaire : un entraînement du modèle final prend quelques secondes.

## 5.3 Architecture et modules

Le code est organisé en paquets Python sous `src/`, un par étape de la chaîne (tableau 5.2). Les notebooks, les scripts et l'application n'implémentent rien eux-mêmes : ils appellent ces paquets. Chaque étape n'est donc écrite qu'une fois.

**Tableau 5.2 — Modules du projet**

| Paquet | Contenu | Responsable |
|---|---|---|
| `src/data/` | Liste des images, détection des fichiers corrompus et des doublons, découpage stratifié, correspondance classe ↔ indice, export des tableaux prétraités | Membre 1 |
| `src/preprocessing/` | `preprocess_image` : niveaux de gris, 64 × 64 bilinéaire, valeurs dans [0, 1] | Membre 1 |
| `src/features/` | `DCTExtractor` : DCT 2D globale ou par blocs, sélection zigzag ; transformateur compatible scikit-learn | Membre 2 |
| `src/models/` | Construction du pipeline, entraînement, journal des expériences, sauvegarde, `VehiclePredictor` | Membre 2 |
| `src/evaluation/` | Métriques, intervalle de Wilson, matrices de confusion, règle d'un écart-type | Membre 2 |
| `src/application/` | Interface image, traitement vidéo et webcam (sans dépendance à Streamlit) | Membre 3 |
| `src/utils/` | Chemins du projet, configuration de l'application, journalisation | Membre 3 |
| `app.py` | Interface Streamlit | Membre 3 |
| `scripts/` | Commandes en ligne : préparation, entraînement, évaluation, prédiction, application, webcam | Tous |

Les formats échangés entre modules ont été fixés **avant** le développement dans un contrat d'intégration (`docs/integration_contract.md`). Par exemple, le prétraitement produit un tableau `float32` de forme (64, 64, 1) en niveaux de gris dans [0, 1], et les étiquettes sont les indices de `class_mapping.json`. Les trois membres ont ainsi pu travailler en parallèle.

La logique de l'application est séparée de l'interface graphique. `src/application/` ne dépend pas de Streamlit et se teste comme n'importe quelle fonction Python. `app.py` ne fait que disposer les éléments à l'écran.

## 5.4 Sauvegarde du modèle et prédiction

Le modèle final est un objet `Pipeline` de scikit-learn qui enchaîne trois étapes nommées :
- `dct` : un `DCTExtractor` (DCT globale, 64 coefficients zigzag) ;
- `scaler` : un `StandardScaler` ;
- `svm` : un `SVC` (noyau RBF, *C* = 3, γ = 0,02).

Il est enregistré en un seul fichier (`models/trained/dct_svm_pipeline.joblib`, 1,3 Mo) avec une fiche JSON qui décrit :
- la configuration et les classes ;
- les versions des bibliothèques ;
- les résultats et les décisions qui ont conduit à ce choix.

Comme la moyenne et l'écart-type de la standardisation sont stockés dans le pipeline, il est impossible de les oublier ou de les recalculer par erreur sur d'autres données.

L'application n'utilise pas ce fichier directement. Elle passe par la classe `VehiclePredictor` (`src/models/model_predictor.py`), qui :
1. accepte un chemin, une image PIL ou un tableau NumPy (au format RGB, ou BGR pour OpenCV) ;
2. applique `preprocess_image`, la fonction utilisée pour préparer les données d'entraînement ;
3. appelle le pipeline et renvoie un objet `Prediction` (classe prédite, indice, scores des six classes).

Les scores sont les sorties de `decision_function` du SVM. **Ce ne sont pas des probabilités** : l'application ne les affiche jamais en pourcentage.

Un test vérifie le critère d'intégration du projet sur 12 images de test. Depuis le fichier brut, l'entrée 64 × 64 construite par l'application est **identique au bit près** à celle de l'entraînement, et le vecteur DCT aussi. Un autre test vérifie que le module redonne exactement les prédictions de l'évaluation finale sur 60 images (10 par classe) ; le notebook `06_final_results.ipynb` fait la même vérification sur les 720 images de test.

## 5.5 Application

L'application est écrite avec Streamlit, une bibliothèque qui produit une interface web à partir d'un script Python (décision D008). Elle se lance avec `python scripts/run_application.py` et comporte trois onglets :
- **Image** : l'utilisateur téléverse une image, prend une photo avec sa webcam (`st.camera_input`) ou choisit un exemple du jeu de test. Deux curseurs permettent de recadrer une zone d'intérêt.
- **Vidéo** : extension facultative (section 5.7).
- **À propos** : description de la chaîne et de ses limites (classification et non détection, une seule caméra à l'entraînement, scores qui ne sont pas des probabilités).

La barre latérale rappelle la configuration du modèle et sa précision sur le test.

Pour une image, l'application affiche :
- la classe prédite ;
- la vraie classe, s'il s'agit d'un exemple du test ;
- l'image 64 × 64 effectivement vue par le modèle ;
- le classement des six scores ;
- un avertissement en cas d'hésitation (section 5.6).

La figure 5.1 reproduit ces étapes avec les fonctions de l'application.

![](../figures/application_chaine_image.png)

**Figure 5.1 — Chaîne de l'onglet Image, appliquée à une image de pick-up du test.** L'image est recadrée sur la zone choisie, puis passe par le prétraitement commun (niveaux de gris, 64 × 64). Le SVM donne le score le plus élevé à `pickup`, puis à `car`, la classe avec laquelle il le confond le plus souvent.

L'entrée de l'utilisateur est contrôlée avant toute prédiction :
- extension autorisée (JPEG, PNG, BMP, WebP) ;
- taille du fichier limitée à 10 Mo ;
- image lisible, d'au moins 8 × 8 pixels et sans nombre de pixels démesuré ;
- orientation EXIF des photos de téléphone appliquée ;
- modes de couleur convertis (RGBA, palette, CMJN…).

En cas de problème, un message explique la cause au lieu d'une erreur Python. La zone d'intérêt est découpée dans l'image d'origine **avant** le prétraitement, ce qui conserve le maximum de détails.

Le modèle est chargé une seule fois par session, grâce au cache de Streamlit, puis réutilisé. Une prédiction prend environ 0,5 ms pour la DCT et le SVM, et quelques millisecondes en comptant la lecture et le prétraitement de l'image. L'application est donc instantanée pour l'utilisateur.

## 5.6 Indicateur d'hésitation

Le SVM ne fournit pas de probabilité. Nous avons néanmoins voulu signaler à l'utilisateur les prédictions peu sûres.

Pour six classes, scikit-learn entraîne 15 SVM binaires, un par paire de classes. La classe prédite est celle qui gagne le plus de duels (vote « un contre un »). Le score « un contre tous » renvoyé pour chaque classe vaut son nombre de duels gagnés, corrigé d'une petite quantité (au plus ±1/3) qui reflète la confiance des SVM binaires.

L'écart entre les deux meilleurs scores mesure donc d'abord la différence de votes entre les deux premières classes :
- un écart d'au moins 1 signifie que la première classe a gagné au moins un duel de plus que la deuxième ;
- un écart inférieur à 1 signifie que les deux classes sont presque à égalité.

**L'application signale une hésitation quand cet écart est inférieur à 1.** Ce seuil a été choisi sur l'ensemble de validation (figure 5.2). Le test n'a servi qu'à vérifier, après coup, que l'indicateur se comporte de la même façon (tableau 5.3).

![](../figures/application_hesitation.png)

**Figure 5.2 — Taux d'erreur selon l'écart entre les deux meilleurs scores (validation).** En rouge, les images signalées. La tranche 1 – 1,5 regroupe la plupart des images : la classe gagnante y remporte généralement ses 5 duels et la deuxième 4. Le taux d'erreur de la dernière tranche (19 images, dont 2 erreurs) repose sur trop peu d'images pour être interprété.

**Tableau 5.3 — Comportement de l'indicateur d'hésitation (écart < 1)**

| Ensemble | Images signalées | Erreurs parmi les images signalées | Erreurs parmi les autres | Erreurs repérées |
|---|---:|---:|---:|---:|
| Validation (choix du seuil) | 48 sur 720 (6,7 %) | 14 sur 48 (29,2 %) | 39 sur 672 (5,8 %) | 14 sur 53 |
| Test (vérification) | 39 sur 720 (5,4 %) | 9 sur 39 (23,1 %) | 41 sur 681 (6,0 %) | 9 sur 50 |

Une image signalée a environ cinq fois plus de risques d'être mal classée qu'une autre (quatre fois sur le test). L'indicateur reste toutefois **partiel** : il ne repère qu'environ un quart des erreurs. Les autres sont commises avec une nette majorité de votes : le modèle se trompe alors avec assurance, par exemple sur des silhouettes réellement ambiguës (chapitre 6, section 6.4.4).

Dans 4 cas sur 720, la classe qui a le meilleur score « un contre tous » n'est pas celle du vote, car la correction de confiance peut inverser deux classes à égalité de votes. Ces 4 cas ont tous un écart inférieur à 1, donc ils sont toujours signalés. L'application affiche toujours la classe du vote, c'est-à-dire la prédiction du SVM.

## 5.7 Extension vidéo et webcam

Le cahier des charges proposait, en extension facultative, la classification sur une vidéo ou un flux de webcam à partir d'une zone d'intérêt. Le modèle a appris sur des images qui contiennent un seul véhicule recadré. Sans détecteur, il n'est donc fiable que sur une zone fixe où passent les véhicules. Nous avons retenu cette solution (décision D009, tableau 5.4) plutôt qu'une détection automatique, qui aurait demandé un second modèle (par exemple YOLO) et sortait du périmètre.

**Tableau 5.4 — Traitement d'une vidéo**

| Étape | Choix | Raison |
|---|---|---|
| Zone d'intérêt | Fixe, choisie par l'utilisateur sur la première trame | Pas de détection : le véhicule doit passer dans la zone |
| Échantillonnage | Une trame sur 5 (réglable), au plus 300 trames | Des trames successives sont presque identiques ; limite le temps de calcul |
| Classification | Zone recadrée, convertie de BGR (OpenCV) en RGB, puis `VehiclePredictor` | Même chaîne que pour une image |
| Lissage | Vote majoritaire sur les 5 dernières prédictions ; en cas d'égalité, la plus récente l'emporte | Évite que l'étiquette change à chaque trame |
| Résultat | Classe majoritaire, part des trames qui la donnent, frise trame par trame, vidéo annotée téléchargeable | — |

La conversion BGR → RGB est indispensable. OpenCV fournit les canaux dans l'ordre bleu-vert-rouge, et la conversion en niveaux de gris pondère différemment le rouge et le bleu : sans cette conversion, l'entrée du modèle serait différente (chapitre 3, section 3.6.4).

Aucune vraie vidéo de trafic issue de la caméra du dataset n'était disponible. Nous avons donc écrit une fonction qui fabrique une **vidéo de démonstration** : des images du test défilent au même endroit d'un fond gris, 1,5 seconde chacune. Elle sert à la fois à la démonstration dans l'application et aux tests automatiques. La figure 5.3 montre que la chaîne vidéo classe correctement chaque segment malgré la compression vidéo (mp4v). Le vote glissant introduit un retard de deux trames analysées à chaque changement de véhicule : c'est le prix de la stabilité de l'étiquette.

![](../figures/application_video_demo.png)

**Figure 5.3 — Classe prédite au fil de la vidéo de démonstration.** En bleu, la prédiction de chaque trame analysée ; en rouge, après le vote sur les 5 dernières prédictions, décalée légèrement vers le haut pour rester visible.

Pour la webcam, le script `scripts/run_webcam.py` ouvre une fenêtre OpenCV. L'utilisateur dessine la zone d'intérêt à la souris, et l'étiquette lissée s'affiche en direct sur l'image. Les touches permettent de redessiner la zone ou d'enregistrer une capture. Dans l'application web, la webcam sert à prendre une photo, classée comme une image téléversée.

Cette extension a des limites claires :
- elle ne fonctionne que si un seul véhicule occupe la zone ;
- les performances sur des vidéos d'une autre caméra n'ont pas été mesurées ;
- le script webcam n'a pas été essayé avec une vraie caméra, seule sa logique de traitement est testée.

## 5.8 Tests

Le projet compte **214 tests automatiques**, tous réussis, exécutés par `python -m pytest` en une minute environ (tableau 5.5). Les tests qui ont besoin des images brutes ou du modèle final sont ignorés, et non en échec, quand ces fichiers sont absents.

**Tableau 5.5 — Tests automatiques**

| Niveau | Fichiers | Tests | Exemples de vérifications |
|---|---|---:|---|
| Unitaire, données | `test_data_loader.py`, `test_preprocessing.py` | 57 | Doublons retirés, split sans recouvrement et reproductible, prétraitement identique à PIL |
| Unitaire, méthode | `test_dct_extractor.py`, `test_svm_classifier.py`, `test_evaluation.py`, `test_model_comparator.py` | 62 | DCT inversible et conservant l'énergie, ordre zigzag de JPEG, pipeline dans l'ordre du contrat, intervalle de Wilson |
| Module de prédiction et commandes | `test_model_predictor.py`, `test_scripts_model.py`, `test_utils.py` | 41 | Prédictions identiques à l'évaluation finale, la configuration retenue redonne le modèle final |
| Application | `test_application.py` | 34 | Refus des entrées invalides, ROI appliquée avant le prétraitement, vidéo synthétique, webcam simulée, application lancée sans navigateur |
| Système | `test_systeme.py`, `test_robustesse.py` | 20 | Un test par critère d'acceptation, par les commandes qu'un utilisateur lance réellement ; outils de la mesure de robustesse |

Les tests système vérifient les six critères d'acceptation du cahier des charges :
1. une image fournie donne une classe ;
2. la chaîne de prédiction réutilise exactement le prétraitement et la DCT de l'entraînement ;
3. les résultats viennent d'un ensemble de test isolé ;
4. les expériences sont traçables ;
5. les instructions de reproduction existent et fonctionnent ;
6. l'application annonce ses limites.

Le compte rendu détaillé, avec ce qui n'a pas été testé, se trouve dans `docs/rapport_tests.md`. Le notebook `06_final_results.ipynb` complète ces tests : il réentraîne la configuration retenue et retrouve exactement le modèle et les résultats publiés.

## 5.9 Conclusion

L'implémentation relie les étapes des chapitres 3 et 4 en une chaîne unique et testée. Le même pipeline enregistré sert à l'évaluation et à l'application, et un test garantit que l'application construit exactement les mêmes entrées que l'entraînement. L'application permet de classer une image, une photo ou une vidéo sur une zone fixe. Elle indique quand le modèle hésite et rappelle ses limites. Le chapitre 6 présente les résultats obtenus avec ce système.


# Chapitre 6 — Expérimentations et résultats

## 6.1 Introduction

Ce chapitre présente les résultats des expériences menées selon le protocole du chapitre 4 (section 4.6), dans l'ordre où elles ont été réalisées :

- les **premiers essais**, évalués sur l'ensemble de validation (section 6.2) ;
- la **recherche des hyperparamètres** par validation croisée sur l'ensemble d'entraînement (section 6.3) ;
- l'**évaluation finale** du modèle retenu sur l'ensemble de test (section 6.4).

Les résultats sont ensuite discutés (section 6.5) et leurs limites précisées (section 6.6).

Toutes les expériences utilisent les ensembles définis au chapitre 3 : 3 355 images d'entraînement, 720 de validation et 720 de test, avec 120 images par classe en validation et en test. Sur 720 images, une image représente 0,14 point de précision. Les calculs ont été réalisés en Python avec scikit-learn 1.10 et NumPy 2.5 ; les temps indiqués dépendent de la machine et ne sont que des ordres de grandeur.

## 6.2 Premiers essais

Chaque configuration est entraînée sur l'ensemble d'entraînement et évaluée sur l'ensemble de validation (notebook 04, partie 1). Sauf mention contraire, le SVM utilise le réglage par défaut de scikit-learn pour γ (`gamma="scale"`), qui vaut 1/*n* après standardisation, *n* étant le nombre de caractéristiques.

### 6.2.1 Configuration de référence et standardisation

La configuration de référence utilise la DCT globale avec 256 coefficients, la standardisation et un SVM RBF avec *C* = 10. Elle atteint **85,8 %** sur la validation (tableau 6.1). Sans standardisation, la précision tombe à 84,2 %, et la précision d'entraînement chute de 100 % à 86,7 %. Sans standardisation, les coefficients de forte amplitude écrasent les autres dans le calcul des distances (chapitre 4, section 4.4.4), et le modèle exploite moins bien l'information disponible. La standardisation est donc conservée.

**Tableau 6.1 — Effet de la standardisation (DCT globale, 256 coefficients, RBF, *C* = 10)**

| Standardisation | Précision entraînement | Précision validation | F1 macro validation | Vecteurs de support |
|---|---|---|---|---|
| Oui | 100 % | **85,8 %** | 0,858 | 2 747 |
| Non | 86,7 % | 84,2 % | 0,840 | 1 891 |

### 6.2.2 Choix du noyau

Le tableau 6.2 compare les trois noyaux, avec les mêmes 256 coefficients et deux valeurs de *C*.

**Tableau 6.2 — Comparaison des noyaux (DCT globale, 256 coefficients, standardisation)**

| Noyau | *C* | Précision entraînement | Précision validation | F1 macro validation |
|---|---|---|---|---|
| Linéaire | 1 | 95,9 % | 76,0 % | 0,755 |
| Linéaire | 10 | 97,5 % | 74,4 % | 0,740 |
| Polynomial (degré 3) | 1 | 93,0 % | 73,1 % | 0,734 |
| Polynomial (degré 3) | 10 | 99,7 % | 78,2 % | 0,781 |
| RBF | 1 | 97,0 % | 84,9 % | 0,849 |
| RBF | 10 | 100 % | **85,8 %** | 0,858 |

Le noyau RBF dépasse les deux autres d'au moins 7 points. Le noyau linéaire atteint 96 à 97 % sur l'entraînement mais seulement 74 à 76 % sur la validation : un hyperplan dans l'espace des 256 coefficients ne sépare pas correctement les classes et surapprend. Le noyau polynomial fait à peine mieux. Seul le noyau RBF a été conservé pour la suite.

### 6.2.3 Sélection des coefficients DCT

Le tableau 6.3 et la figure 6.1 font varier le nombre de coefficients, pour la DCT globale et pour la DCT par blocs 8 × 8, avec un SVM RBF et *C* = 10.

**Tableau 6.3 — Précision selon la sélection DCT (RBF, *C* = 10, `gamma="scale"`)**

| Méthode | *n* | Dimension | Précision entraînement | Précision validation | Vecteurs de support |
|---|---|---|---|---|---|
| Globale | 16 | 16 | 96,3 % | 85,6 % | 1 768 |
| Globale | 32 | 32 | 99,4 % | 88,9 % | 1 769 |
| Globale | 48 | 48 | 99,8 % | 90,8 % | 1 898 |
| Globale | **64** | **64** | 99,9 % | **92,2 %** | 1 978 |
| Globale | 128 | 128 | 100 % | 89,9 % | 2 367 |
| Globale | 256 | 256 | 100 % | 85,8 % | 2 747 |
| Globale | 512 | 512 | 100 % | 82,2 % | 3 015 |
| Blocs 8 × 8 | 1 par bloc | 64 | 99,7 % | 89,3 % | 1 939 |
| Blocs 8 × 8 | 2 par bloc | 128 | 100 % | 89,3 % | 2 240 |
| Blocs 8 × 8 | 3 par bloc | 192 | 100 % | 88,8 % | 2 335 |
| Blocs 8 × 8 | 6 par bloc | 384 | 100 % | 87,4 % | 2 690 |
| Blocs 8 × 8 | 10 par bloc | 640 | 100 % | 84,3 % | 2 887 |

![](../figures/svm_selection_dct.png)

**Figure 6.1 — Précision d'entraînement (tirets) et de validation (traits pleins) selon le nombre de caractéristiques, pour la DCT globale et la DCT par blocs 8 × 8 (SVM RBF, *C* = 10).**

Le nombre de coefficients est le paramètre le plus influent : en DCT globale, la précision de validation varie de 10 points selon *n*. Elle monte de 85,6 % avec 16 coefficients à **92,2 % avec 64**, puis redescend régulièrement jusqu'à 82,2 % avec 512. Au-delà de 64 coefficients, la précision d'entraînement reste à 100 % alors que celle de validation baisse, et le nombre de vecteurs de support augmente (de 1 978 à 3 015, soit 90 % des images d'entraînement pour 512 coefficients) : le modèle apprend des détails propres aux images d'entraînement. Ce comportement confirme l'analyse du chapitre 4 (section 4.3.3) : l'information discriminante se trouve dans les quelque 64 premiers coefficients, et les suivants ajoutent surtout du bruit.

La DCT par blocs atteint au mieux 89,3 %, avec 1 ou 2 coefficients par bloc, et se dégrade elle aussi quand on ajoute des coefficients.

### 6.2.4 Bilan des premiers essais

La meilleure configuration de cette étape est la DCT globale avec 64 coefficients, RBF et *C* = 10 : **92,2 %** sur la validation (F1 macro 0,922). Deux réserves empêchent toutefois de la retenir telle quelle :

- **γ dépend de *n*.** Avec `gamma="scale"`, γ vaut 1/*n* : 0,016 pour 64 coefficients, 0,004 pour 256. La baisse observée au-delà de 64 coefficients peut donc venir en partie d'un γ trop petit, et non du nombre de coefficients lui-même.
- **Sélection sur la validation.** Le meilleur des 21 essais (18 configurations distinctes) a été choisi d'après son score sur la validation, ce qui rend ce score optimiste.

La recherche suivante règle donc *n*, *C* et γ conjointement, par validation croisée sur l'ensemble d'entraînement.

## 6.3 Recherche des hyperparamètres

La grille comporte 200 configurations (chapitre 4, section 4.6.2) :

- DCT globale avec *n* ∈ {32, 48, 64, 80, 96, 128} ;
- DCT par blocs avec 1 ou 2 coefficients par bloc ;
- *C* ∈ {1, 3, 10, 30, 100} ;
- γ ∈ {0,002 ; 0,005 ; 0,01 ; 0,02 ; 0,05}.

Chaque configuration est évaluée par validation croisée stratifiée à 5 plis sur l'ensemble d'entraînement (notebook 04, partie 2). Les 1 000 entraînements ont pris environ 8 minutes.

### 6.3.1 Meilleur réglage pour chaque sélection DCT

Le tableau 6.4 donne, pour chaque sélection de coefficients, le couple (*C*, γ) qui obtient la meilleure précision moyenne en validation croisée.

**Tableau 6.4 — Meilleure précision en validation croisée pour chaque sélection DCT (5 plis sur l'entraînement)**

| Méthode | *n* | *C* | γ | Précision CV (moyenne) | Écart-type entre plis | Précision entraînement |
|---|---|---|---|---|---|---|
| Globale | 32 | 3 | 0,05 | 88,3 % | 1,6 | 99,1 % |
| Globale | 48 | 10 | 0,02 | 88,5 % | 1,2 | 99,7 % |
| Globale | 64 | 3 | 0,02 | 89,6 % | 1,1 | 99,5 % |
| Globale | 80 | 10 | 0,01 | **89,7 %** | 1,4 | 99,9 % |
| Globale | 96 | 10 | 0,01 | 89,4 % | 1,7 | 100 % |
| Globale | 128 | 10 ¹ | 0,01 | 89,2 % | 1,3 | 100 % |
| Blocs 8 × 8 | 1 par bloc | 10 | 0,02 | 86,4 % | 1,3 | 99,9 % |
| Blocs 8 × 8 | 2 par bloc | 30 | 0,01 | 86,5 % | 1,2 | 100 % |

¹ À égalité exacte avec *C* = 30 et *C* = 100 (même précision et même écart-type) : on indique le plus petit *C*, le plus régulier.

![](../figures/svm_grid_search.png)

**Figure 6.2 — À gauche : précision en validation croisée (moyenne ± écart-type sur les 5 plis) du meilleur couple (*C*, γ) pour chaque *n*, comparée aux précisions de validation des premiers essais (*C* = 10, `gamma="scale"`). À droite : précision en validation croisée selon *C* et γ pour *n* = 80.**

Quatre constats ressortent de cette recherche.

- **Un plateau large entre 64 et 128 coefficients.** Une fois *C* et γ réglés pour chaque *n*, la précision varie de moins de 0,6 point entre 64 et 128 coefficients (89,2 à 89,7 %). Cet écart est plus petit que l'erreur standard de la validation croisée, d'environ 0,6 point : il n'est pas significatif. En dessous de 64 coefficients, en revanche, la précision baisse nettement (88,5 % pour 48, 88,3 % pour 32).
- **La DCT globale reste meilleure que la DCT par blocs**, de plus de 3 points (89,7 % contre 86,5 %).
- **γ compte plus que *C*.** Pour *n* = 80, la précision va de 79,6 % à 89,7 % selon le couple (*C*, γ) (figure 6.2, à droite). Avec γ = 0,05, elle reste entre 82 et 84 % quelle que soit la valeur de *C*. Le meilleur γ diminue quand *n* augmente : 0,05 pour 32 coefficients, 0,02 pour 48 et 64, 0,01 de 80 à 128. Une fois γ bien choisi, *C* peut varier de 3 à 100 sans effet notable ; seul *C* = 1 est nettement moins bon.
- **Le pic à 64 coefficients des premiers essais venait en partie de γ.** Avec `gamma="scale"`, γ valait 0,016 pour 64 coefficients, près de l'optimum, mais devenait trop petit pour 128 coefficients et plus. Une fois γ réglé, l'avantage de 64 coefficients sur 128 disparaît presque (89,6 % contre 89,2 %).

### 6.3.2 Choix par la règle « un écart-type » et confirmation

La meilleure configuration en validation croisée est la DCT globale avec **80 coefficients, *C* = 10 et γ = 0,01**, avec 89,75 % ± 0,61 (erreur standard). Dix-sept configurations obtiennent un score supérieur à 89,14 %, c'est-à-dire à moins d'une erreur standard de la meilleure. La règle « un écart-type » retient la plus simple d'entre elles : **DCT globale, 64 coefficients, *C* = 3, γ = 0,02**, avec 89,60 %. C'est la seule valeur de *n* inférieure à 80 dans cet ensemble, et *C* = 3 est la plus petite valeur de *C* parmi les configurations à 64 coefficients.

Les deux configurations ont ensuite été entraînées sur tout l'ensemble d'entraînement et évaluées sur la validation, qui n'avait servi à aucun choix dans cette étape (tableau 6.5).

**Tableau 6.5 — Confirmation sur l'ensemble de validation**

| Configuration | Précision CV (entraînement) | Précision validation | F1 macro validation | Vecteurs de support |
|---|---|---|---|---|
| Meilleure en CV : *n* = 80, *C* = 10, γ = 0,01 | 89,75 % | 89,9 % | 0,899 | 1 957 |
| **Retenue : *n* = 64, *C* = 3, γ = 0,02** | 89,60 % | **92,6 %** | 0,926 | 2 128 |

La configuration retenue est aussi la meilleure des deux sur la validation, avec 2,8 points d'avance, soit 20 images. Cet écart n'est cependant pas confirmé par la validation croisée, où les deux configurations sont équivalentes. Avec 720 images, la précision mesurée sur la validation a une incertitude d'environ ± 2 points, et un écart de cette taille peut venir du hasard. Il ne prouve donc pas que la configuration retenue est meilleure, mais il confirme qu'elle n'est pas moins bonne. La configuration retenue (tableau 4.4 du chapitre 4) a ensuite été figée avant l'évaluation finale.

## 6.4 Évaluation finale sur l'ensemble de test

Le pipeline retenu a été entraîné sur l'ensemble d'entraînement, en 1,2 s, puis appliqué **une seule fois** à l'ensemble de test (notebook 05). Aucun paramètre n'a été modifié après cette évaluation.

### 6.4.1 Résultats globaux

**Tableau 6.6 — Résultats du modèle retenu sur les trois ensembles**

| Ensemble | Images | Bien classées | Précision | IC 95 % (Wilson) | F1 macro | Précision macro | Rappel macro |
|---|---|---|---|---|---|---|---|
| Entraînement | 3 355 | 3 338 | 99,5 % | 99,2 – 99,7 % | 0,995 | 0,995 | 0,995 |
| Validation | 720 | 667 | 92,6 % | 90,5 – 94,3 % | 0,926 | 0,926 | 0,926 |
| **Test** | **720** | **670** | **93,1 %** | **91,0 – 94,7 %** | **0,931** | 0,932 | 0,931 |

**Le modèle classe correctement 670 des 720 images de test, soit 93,1 %**, avec un intervalle de confiance à 95 % de 91,0 à 94,7 %. Un classement au hasard donnerait 16,7 %. Les classes étant équilibrées, la précision équilibrée (moyenne des rappels par classe) est identique à la précision globale, et le rappel macro aussi.

Trois observations permettent de juger la fiabilité de ce résultat :

- **Validation et test concordent.** La précision de test (93,1 %) est très proche de celle de validation (92,6 %), et les deux intervalles de confiance se recouvrent largement. Le choix de la configuration n'a donc pas sur-ajusté l'ensemble de validation.
- **Le test dépasse la validation croisée.** La validation croisée annonçait 89,6 %, un peu en dessous de l'intervalle de confiance du test (91,0 à 94,7 %). Cette estimation était donc prudente. Une raison probable est qu'en validation croisée, chaque modèle n'était entraîné que sur 4/5 de l'ensemble d'entraînement (2 684 images, contre 3 355 pour le modèle final) ; un modèle entraîné sur plus de données est en général un peu meilleur.
- **La précision d'entraînement n'est pas une mesure de performance.** Les 99,5 % sur l'entraînement montrent que le modèle a presque mémorisé ses données d'apprentissage. L'écart de 6,4 points avec le test, et la proportion de vecteurs de support (2 128 sur 3 355, soit 63 % des images d'entraînement), indiquent une frontière de décision complexe. Elle généralise néanmoins correctement aux images de même origine.

### 6.4.2 Résultats par classe

**Tableau 6.7 — Précision, rappel et F1 par classe sur l'ensemble de test (120 images par classe)**

| Classe | Précision | Rappel | F1 | F1 en validation |
|---|---|---|---|---|
| `bike` | 0,991 | 0,950 | **0,970** | 0,963 |
| `juggernaut` | 0,983 | 0,950 | **0,966** | 0,950 |
| `car` | 0,958 | 0,942 | 0,950 | 0,933 |
| `minibus` | 0,911 | 0,933 | 0,922 | 0,938 |
| `truck` | 0,892 | 0,892 | 0,892 | 0,880 |
| `pickup` | 0,859 | 0,917 | **0,887** | 0,892 |

La précision d'une classe est la proportion de prédictions justes parmi les images prédites dans cette classe ; son rappel est la proportion de ses images correctement reconnues.

- **Classes les mieux reconnues** : `bike` et `juggernaut`, avec un F1 proche de 0,97. Ce sont les deux classes dont la silhouette est la plus caractéristique : un deux-roues étroit, un poids lourd articulé très long. Leurs spectres DCT moyens étaient d'ailleurs les plus distincts (chapitre 4, figure 4.4). Leur précision est très élevée (0,99 et 0,98) : le modèle ne prédit presque jamais ces classes à tort.
- **Classes intermédiaires** : `car` (0,950) et `minibus` (0,922).
- **Classes les plus difficiles** : `pickup` (0,887) et `truck` (0,892). `pickup` a la précision la plus faible (0,859) : c'est la classe vers laquelle vont le plus d'erreurs (18 images d'autres classes prédites `pickup`). `truck` est la classe dont les images sont le plus souvent mal classées (13 erreurs).

Le classement des classes est presque le même en validation et en test, à deux inversions près : `car` et `minibus`, `pickup` et `truck`. Les différences de F1 entre les deux ensembles ne dépassent pas 0,017, soit 2 images sur 120 environ.

### 6.4.3 Matrices de confusion

![](../figures/matrices_confusion_val_test.png)

**Figure 6.3 — Matrices de confusion du modèle retenu sur l'ensemble de validation (à gauche) et sur l'ensemble de test (à droite). Lignes : vraie classe ; colonnes : classe prédite ; entre parenthèses, proportion de la vraie classe.**

Les 50 erreurs de test se concentrent sur quelques paires de classes (tableau 6.8) : les cinq premières paires regroupent 42 erreurs, soit 84 %. La classe `truck` intervient dans plus de la moitié des erreurs (26 sur 50), avec `minibus`, `juggernaut` et `pickup`.

**Tableau 6.8 — Paires de classes confondues sur l'ensemble de test (erreurs dans les deux sens)**

| Paire | Erreurs | Détail |
|---|---|---|
| `truck` / `minibus` | 12 | 8 `truck` → `minibus`, 4 `minibus` → `truck` |
| `car` / `pickup` | 10 | 7 `car` → `pickup`, 3 `pickup` → `car` |
| `juggernaut` / `truck` | 7 | 5 `juggernaut` → `truck`, 2 `truck` → `juggernaut` |
| `pickup` / `truck` | 7 | 4 `pickup` → `truck`, 3 `truck` → `pickup` |
| `bike` / `pickup` | 6 | 5 `bike` → `pickup`, 1 `pickup` → `bike` |
| `minibus` / `pickup` | 4 | 2 dans chaque sens |
| Autres (`car` / `minibus`, `bike` / `minibus`, `juggernaut` / `pickup`) | 4 | 2, 1 et 1 |
| **Total** | **50** | |

L'exploration du dataset (chapitre 3, section 3.3.2) laissait prévoir des confusions entre `truck` et `pickup`, qui se retrouvent ici, et entre `car` et `minibus`, qui restent rares (2 erreurs). Elle n'avait pas anticipé les deux autres paires importantes : `truck` / `minibus` (camions à caisse fermée proches des fourgons) et `juggernaut` / `truck` (porteurs et poids lourds articulés). À l'inverse, certaines confusions sont absentes du test : aucune voiture n'y est prise pour un poids lourd, et aucun deux-roues pour une voiture.

D'un ensemble à l'autre, les paires confondues sont les mêmes, mais leur ordre change. En validation, les confusions les plus fréquentes étaient `pickup` → `car` (7) et `truck` → `juggernaut` (7) ; en test, ce sont `truck` → `minibus` (8) et `car` → `pickup` (7). Avec 1 à 8 erreurs par case, ces variations s'expliquent par le hasard de l'échantillonnage. Il ne faut donc pas sur-interpréter l'ordre exact des confusions.

### 6.4.4 Analyse des erreurs

La figure 6.4 montre 18 des 50 images de test mal classées, tirées au hasard.

![](../figures/exemples_erreurs_test.png)

**Figure 6.4 — Dix-huit images de test mal classées (tirage aléatoire, graine 42), après prétraitement, avec leur vraie classe et la classe prédite.**

L'examen de ces images suggère plusieurs causes d'erreur :

- **Silhouettes réellement ambiguës.** Plusieurs camions `truck` à caisse fermée claire ont la forme d'un fourgon et sont prédits `minibus`. Inversement, un minibus surélevé est prédit `truck`. Certains poids lourds `juggernaut` dont la remorque est peu visible ressemblent à des porteurs et sont prédits `truck`.
- **Cas limites de l'étiquetage.** Un véhicule à trois roues muni d'une benne, rangé dans `bike`, est prédit `pickup`. Ce type de véhicule avait déjà été signalé comme ambigu au chapitre 3.
- **Orientation.** Plusieurs véhicules mal classés sont vus en diagonale, par exemple des voitures prédites `pickup` ou un pick-up prédit `minibus`. La DCT globale décrit la répartition de l'intensité dans toute l'image : un véhicule orienté différemment produit des coefficients différents, ce qui rapproche des classes autrement distinctes (chapitre 4, section 4.7).
- **Perte des détails.** Les éléments qui distinguent un pick-up d'une voiture ou d'un petit camion, comme la benne ouverte, la séparation cabine-caisse ou le nombre d'essieux, sont des détails fins que les 64 coefficients de basse fréquence ne conservent qu'en partie.

Cette analyse reste qualitative : elle porte sur 18 exemples et n'a pas été quantifiée sur les 50 erreurs.

### 6.4.5 Temps de calcul et taille du modèle

La prédiction prend environ **0,54 ms par image** (DCT, standardisation et SVM, sans la lecture ni le prétraitement de l'image), soit près de 1 800 images par seconde. Le modèle enregistré occupe 1,3 Mo (`models/trained/dct_svm_pipeline.joblib`). Ces valeurs sont compatibles avec une application interactive et avec le traitement d'une vidéo image par image. Le module de prédiction de l'application, appliqué aux fichiers image bruts, redonne exactement les prédictions obtenues dans le notebook d'évaluation.

## 6.5 Discussion

### 6.5.1 Ce qui a le plus compté

Parmi tous les choix testés, **la sélection des coefficients DCT** est celui qui a le plus d'effet. Passer de 256 à 64 coefficients a fait gagner plus de 6 points lors des premiers essais (85,8 % à 92,2 %), alors que le choix du noyau RBF plutôt que polynomial en apportait environ 7, et la standardisation 1,7. Une fois γ correctement réglé, l'effet du nombre de coefficients s'atténue entre 64 et 128, mais garder peu de coefficients reste utile : à précision égale, le modèle est plus simple et plus rapide. Ce résultat valide la démarche du chapitre 4 : choisir les coefficients d'après leur pouvoir discriminant plutôt que d'après l'énergie conservée. 64 coefficients conservent seulement 70 % de l'énergie hors DC, mais l'essentiel de l'information qui distingue les classes.

Le réglage conjoint de γ et du nombre de coefficients a aussi évité une conclusion erronée. Les premiers essais semblaient montrer un optimum marqué à 64 coefficients ; la recherche sur grille montre qu'il s'agissait en partie d'un effet de γ, et que les performances sont en réalité stables entre 64 et 128 coefficients.

### 6.5.2 Comparaison avec les travaux des auteurs du dataset

Les auteurs du dataset [3] ont entraîné des réseaux de neurones sur les mêmes 4 800 images. Ils rapportent une précision de test de **92,9 %** avec le réseau de neurones convolutif léger qu'ils proposent (9 couches, environ 17 000 paramètres), et de **99,2 %** avec un réseau VGG16 pré-entraîné dont le dernier bloc de convolution est réentraîné (21 couches, environ 15,3 millions de paramètres) [3, section 3.3]. Ils ne donnent que la précision : ni score F1, ni résultats par classe, ni matrice de confusion.

Ces chiffres ne sont pas directement comparables aux nôtres :

- **Découpage** : ils utilisent 80 % des images pour l'entraînement (3 840), 10 % pour la validation et 10 % pour le test (480 images chacun) [3, section 3.2]. L'article ne précise pas si ce découpage est stratifié. Le nôtre est 70 / 15 / 15, stratifié.
- **Doublons** : nous avons retiré 5 doublons exacts ; l'article n'en parle pas.
- **Images** : ils utilisent les images à 100 × 100 pixels, sans préciser le traitement de la couleur ; les nôtres sont en niveaux de gris à 64 × 64 pixels.
- **Incertitude** : sur 480 images de test, une précision de 92,9 % est connue à environ ± 2,3 points ; la nôtre, sur 720 images, à environ ± 2 points.

Ils donnent néanmoins un ordre de grandeur. Notre approche DCT + SVM, avec 64 caractéristiques et un modèle de 1,3 Mo, atteint une précision du même niveau que leur CNN léger : 93,1 % contre 92,9 %, un écart bien inférieur à l'incertitude des deux mesures. Elle reste en revanche nettement en dessous du réseau VGG16 affiné. Celui-ci apprend des caractéristiques bien plus riches, au prix d'un modèle environ 900 fois plus grand que leur CNN léger et d'un entraînement plus long.

### 6.5.3 Surapprentissage

Le modèle atteint 99,5 % sur l'ensemble d'entraînement, contre 93,1 % sur le test, et utilise 63 % des images d'entraînement comme vecteurs de support. Ces deux indices montrent que la frontière de décision est complexe. La règle « un écart-type » a limité ce phénomène en préférant moins de coefficients et un *C* plus petit. La validation croisée montre toutefois qu'il n'existe pas, dans la grille explorée, de configuration nettement plus régulière qui serait aussi précise : à *C* = 1, la précision baisse.

### 6.5.4 Robustesse à des perturbations des images

Toutes les images viennent d'une seule caméra : les 93,1 % ne disent rien du comportement du modèle sur d'autres prises de vue. Faute d'un second dataset aux classes compatibles, nous avons mesuré sa sensibilité à des perturbations contrôlées. Chaque perturbation est appliquée aux 720 images de test brutes, avant le prétraitement commun, puis le modèle final, inchangé, les classe (`scripts/evaluate_robustness.py`, résultats dans `results/metrics/robustesse_test.csv`). Ces mesures ne servent à aucun choix : le modèle évalué reste celui de la section 6.4.

**Tableau 6.9 — Précision du modèle final sur les images de test perturbées (720 images, IC 95 % de Wilson)**

| Famille | Perturbation | Précision | IC 95 % |
|---|---|---:|---|
| — | Aucune (référence) | **93,1 %** | 91,0 – 94,7 % |
| Géométrie | Symétrie horizontale (véhicule tourné dans l'autre sens) | **30,0 %** | 26,8 – 33,4 % |
| Géométrie | Décalage horizontal de 5 % / 10 % / 20 % de la largeur | 86,8 % / 70,4 % / 41,5 % | — |
| Géométrie | Recadrage plus serré (zoom × 1,2) / plus large (× 0,8) | 74,7 % / 76,0 % | — |
| Géométrie | Rotation de 5° / 15° (coins remplis par la couleur du bord) | 90,4 % / 62,9 % | — |
| Éclairage | Luminosité × 0,6 / × 1,4 | 78,8 % / 87,6 % | — |
| Éclairage | Contraste × 0,6 | 86,2 % | 83,5 – 88,6 % |
| Qualité | Flou gaussien de rayon 1 / 2 pixels | 93,3 % / 93,1 % | — |
| Qualité | Compression JPEG, qualité 20 | 93,1 % | 91,0 – 94,7 % |
| Qualité | Bruit gaussien, écart-type 15 niveaux de gris | 93,2 % | 91,1 – 94,8 % |

![](../figures/robustesse_test.png)

**Figure 6.5 — Précision du modèle final sur les images de test perturbées.** La ligne pointillée marque la précision sans perturbation.

Trois enseignements se dégagent :

- **Le modèle est insensible à la qualité de l'image.** Le flou, une forte compression JPEG et le bruit ne changent rien. C'est la conséquence directe de la méthode : ces dégradations touchent surtout les hautes fréquences, que les 64 coefficients retenus ignorent (chapitre 4, section 4.2.2).
- **Il est très sensible à la géométrie.** Un décalage de 10 % de la largeur fait perdre 23 points, un recadrage différent environ 18 points, une rotation de 15° 30 points. La DCT globale décrit la répartition de l'intensité dans toute l'image : déplacer le véhicule change tous les coefficients (chapitre 4, section 4.7). Le résultat le plus frappant est celui de la **symétrie horizontale** : un véhicule tourné dans l'autre sens n'est plus reconnu qu'à 30 %, à peine plus que le hasard (16,7 %). Comme la caméra du dataset voit tous les véhicules sous le même angle, le modèle a appris leur orientation autant que leur forme.
- **Il est moyennement sensible à l'éclairage.** Une image plus sombre (luminosité × 0,6) fait perdre 14 points. La standardisation porte sur les coefficients, et non sur l'image : elle ne compense pas un changement global de luminosité, qui modifie le coefficient DC et l'amplitude de tous les autres.

Ces mesures confirment la limite principale du travail et la précisent. Le modèle convient à une caméra fixe, avec un cadrage semblable à celui de l'entraînement. Il ne convient pas à des photos prises librement. Deux améliorations simples en découlent (chapitre 7) : enrichir l'entraînement d'images retournées, décalées et assombries (augmentation de données), et normaliser la luminosité de l'image avant la DCT.

## 6.6 Limites des résultats

- **Une seule caméra.** Toutes les images, y compris celles du test, proviennent de la même caméra, avec le même angle et le même fond. Les 93,1 % mesurés valent pour des images de cette origine. Rien ne garantit ce niveau de précision avec une autre caméra, un autre point de vue ou d'autres conditions d'éclairage ; une baisse importante est probable. La section 6.5.4 montre qu'un véhicule vu dans l'autre sens n'est reconnu qu'à 30 %, et qu'un décalage de 10 % du cadrage coûte 23 points.
- **Vues proches d'un même véhicule.** Les images sont extraites de vidéos, sans identifiant de séquence. Des vues proches d'un même véhicule peuvent se trouver à la fois dans l'ensemble d'entraînement et dans celui de test, ce qui peut rendre le résultat légèrement optimiste (chapitre 3, section 3.7).
- **Incertitude statistique.** Avec 720 images de test, la précision est connue à environ ± 2 points (intervalle de 91,0 à 94,7 %). Les différences de quelques images entre classes ou entre paires de confusions ne sont pas significatives.
- **Un seul découpage.** Les résultats reposent sur un seul découpage aléatoire des données. Un autre découpage donnerait des chiffres un peu différents, de l'ordre de l'écart-type observé entre les plis de la validation croisée (1,1 à 1,7 point).
- **Test utilisé une seule fois pour l'évaluation.** Le test a servi à évaluer la configuration retenue, et à elle seule ; la mesure de robustesse (section 6.5.4) le réutilise sur ce même modèle, sans qu'aucun choix n'en découle. Toute modification ultérieure du modèle devrait être choisie par validation croisée ou sur l'ensemble de validation, et non d'après les résultats présentés ici.

## 6.7 Conclusion

Les expériences ont conduit à une configuration simple : DCT globale de l'image 64 × 64, 64 premiers coefficients zigzag, standardisation et SVM à noyau RBF avec *C* = 3 et γ = 0,02. Évaluée une seule fois sur 720 images de test qui n'avaient servi à aucun choix, elle classe correctement **93,1 %** des images (intervalle de confiance à 95 % : 91,0 à 94,7 %), avec un F1 macro de 0,931.

`bike` et `juggernaut` sont presque toujours reconnues. Les erreurs se concentrent sur des classes visuellement proches : `truck`, `minibus`, `pickup` et `car`. Le nombre de coefficients DCT est le paramètre le plus influent, et l'information utile se trouve bien dans les basses fréquences. Le modèle est léger et rapide, ce qui permet son intégration dans l'application décrite au chapitre 5. Il résiste au flou, à la compression et au bruit, mais il est très sensible au cadrage et à l'orientation du véhicule (section 6.5.4) : ses performances restent à confirmer sur des images d'autres sources.


# Chapitre 7 — Conclusion et perspectives

## 7.1 Bilan

Ce projet visait à reconnaître le type d'un véhicule à partir d'une image, avec des caractéristiques DCT et un classifieur SVM. La question posée dans l'introduction était la suivante : quelques dizaines de coefficients DCT de basse fréquence suffisent-ils à distinguer six types de véhicules, et avec quelle précision par rapport aux réseaux de neurones ?

La réponse est **oui, avec une précision du même ordre qu'un petit réseau convolutif, mais nettement inférieure à celle d'un grand réseau pré-entraîné**. Le système final s'appuie sur le dataset de Tas et al. (4 795 images après retrait des doublons, six classes équilibrées). Il fonctionne en quatre étapes :
1. il convertit chaque image en niveaux de gris de 64 × 64 pixels ;
2. il en calcule la DCT globale et garde les 64 premiers coefficients dans l'ordre zigzag ;
3. il standardise ces coefficients ;
4. il les classe avec un SVM à noyau RBF (*C* = 3, γ = 0,02).

Sur 720 images de test qui n'avaient servi à aucun choix, il atteint **93,1 %** de précision (intervalle de confiance à 95 % : 91,0 à 94,7 %), avec un F1 macro de 0,931. Sur le même dataset, les auteurs rapportent 92,9 % pour leur réseau convolutif léger et 99,2 % pour un VGG16 affiné [3]. Les découpages diffèrent, et la comparaison n'indique donc qu'un ordre de grandeur.

Les points saillants des expériences sont les suivants :
- **L'information utile est dans les basses fréquences**, mais il ne faut pas en garder trop. Avec 64 coefficients, la précision de validation est de 92 % ; avec 256, elle descend à 86 %. Une partie de cet écart venait toutefois du réglage de γ : une fois γ réglé pour chaque nombre de coefficients, les résultats sont stables entre 64 et 128 coefficients (89,2 à 89,7 % en validation croisée). Le nombre de coefficients reste le paramètre qui a le plus compté.
- **La standardisation aide, sans être décisive** : sans elle, les coefficients de grande amplitude dominent le noyau RBF, et la précision de validation passe de 85,8 % à 84,2 % dans la configuration de référence.
- **Les erreurs se concentrent sur des classes proches** : `truck` / `minibus` et `pickup` / `car`. Les motos et les poids lourds articulés sont presque toujours reconnus.
- **Le modèle est léger et rapide** : 1,3 Mo et environ 0,5 ms par image, sans processeur graphique.

Au-delà du score, le projet livre une chaîne logicielle complète et vérifiable :
- un pipeline unique, partagé par l'évaluation et l'application ;
- une application qui classe une image, une photo ou une vidéo sur une zone fixe, et signale les prédictions hésitantes ;
- 214 tests automatiques, dont un par critère d'acceptation ;
- un journal des expériences et un journal des décisions ;
- un notebook qui reproduit exactement le modèle et les résultats publiés.

## 7.2 Limites

Ces limites sont détaillées aux chapitres 3, 4 et 6. Les plus importantes sont les suivantes :

- **Une seule caméra.** Toutes les images viennent d'une caméra de surveillance fixe, avec le même angle et le même fond. Les 93,1 % valent pour des images de cette origine ; sur une autre caméra, une baisse importante est probable. C'est la limite principale du travail.
- **Une description globale de l'image.** La DCT globale dépend de la position, de l'échelle et de l'orientation du véhicule. La méthode suppose des véhicules recadrés et vus sous le même angle. Sur les images de test perturbées (chapitre 6, section 6.5.4), un décalage de 10 % du cadrage coûte 23 points, et un véhicule vu dans l'autre sens n'est reconnu qu'à 30 %. À l'inverse, le flou, la compression et le bruit n'ont aucun effet.
- **Des détails perdus.** Les 64 coefficients de basse fréquence et le passage en niveaux de gris éliminent des indices utiles pour séparer les classes proches, comme la benne d'un pick-up, le nombre d'essieux ou la couleur.
- **Classification, pas détection.** Le système ne localise pas les véhicules. Dans une vidéo, l'utilisateur doit indiquer une zone fixe où passe un seul véhicule.
- **Évaluation sur un seul découpage**, avec un risque de vues proches d'un même véhicule de part et d'autre du découpage, faute d'identifiant de séquence dans le dataset.
- **Pas de probabilités calibrées.** L'indicateur d'hésitation est utile, mais il ne repère qu'environ un quart des erreurs.

## 7.3 Perspectives

Les pistes ci-dessous sont classées de la plus simple à la plus ambitieuse.

1. **Mesurer la robustesse sur d'autres caméras.** C'est la priorité : les perturbations simulées du chapitre 6 indiquent une forte sensibilité au cadrage et à l'orientation, qu'il faut confirmer sur de vraies images. Les classes communes avec BIT-Vehicle ou MIO-TCD (voiture, bus ou minibus, pick-up, camion) permettraient de tester le modèle sans le réentraîner, et donc de chiffrer la baisse de précision hors de la caméra d'origine.
2. **Augmenter les données d'entraînement** : symétrie horizontale, petites translations, changements d'échelle, variations de luminosité. La mesure de robustesse du chapitre 6 en fait la piste la plus prometteuse : ajouter les images retournées devrait à elle seule corriger la chute à 30 % sur les véhicules vus dans l'autre sens. Une normalisation de la luminosité de l'image avant la DCT réduirait aussi la perte de 14 points observée sur les images assombries.
3. **Enrichir les caractéristiques.** Plusieurs pistes sont possibles :
   - ajouter quelques coefficients DCT par blocs pour garder une information de position ;
   - combiner la DCT avec des descripteurs de forme (HOG) ou de texture (LBP) ;
   - réintroduire la couleur, par exemple la DCT de chaque canal.

   Chaque ajout devrait être évalué par validation croisée, comme dans ce travail.
4. **Calibrer les scores** (méthode de Platt ou régression isotonique sur la validation) pour afficher une vraie probabilité et améliorer la détection des prédictions incertaines.
5. **Ajouter un détecteur** de véhicules en amont, par exemple un détecteur pré-entraîné comme YOLO. L'application vidéo pourrait alors classer chaque véhicule détecté, sans zone fixe. Le classifieur DCT + SVM resterait inchangé : seule l'étape qui fournit les recadrages changerait.
6. **Comparer avec un réseau convolutif entraîné sur notre découpage**, pour une comparaison directe sur les mêmes images de test, au lieu de s'appuyer sur les chiffres publiés.

## 7.4 Conclusion générale

Une approche classique, fondée sur une transformée connue depuis cinquante ans et sur un classifieur bien établi, reconnaît six types de véhicules sur des images petites et de faible qualité avec une précision supérieure à 90 %. Le modèle est très léger et chaque étape s'explique. Le projet montre aussi qu'un bon résultat ne suffit pas : il faut un protocole qui protège l'ensemble de test, un code partagé entre l'entraînement et l'utilisation, et une présentation honnête des limites. La prochaine étape logique est de confronter le modèle à des images d'autres caméras.


# Bibliographie {.unnumbered}

[1] Z. Sun, G. Bebis, R. Miller, « On-Road Vehicle Detection: A Review », *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 28, n° 5, p. 694-711, 2006. doi:10.1109/TPAMI.2006.104.

[2] S. Sivaraman, M. M. Trivedi, « Looking at Vehicles on the Road: A Survey of Vision-Based Vehicle Detection, Tracking, and Behavior Analysis », *IEEE Transactions on Intelligent Transportation Systems*, vol. 14, n° 4, p. 1773-1795, 2013. doi:10.1109/TITS.2013.2266661.

[3] S. Tas, O. Sari, Y. Dalveren, S. Pazar, A. Kara, M. Derawi, « Deep Learning-Based Vehicle Classification for Low Quality Images », *Sensors*, vol. 22, n° 13, art. 4740, 2022. doi:10.3390/s22134740.

[4] V. S. Petrović, T. F. Cootes, « Analysis of Features for Rigid Structure Vehicle Type Recognition », *British Machine Vision Conference (BMVC)*, p. 61.1-61.10, 2004. doi:10.5244/C.18.61.

[5] N. Dalal, B. Triggs, « Histograms of Oriented Gradients for Human Detection », *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, vol. 1, p. 886-893, 2005. doi:10.1109/CVPR.2005.177.

[6] D. G. Lowe, « Distinctive Image Features from Scale-Invariant Keypoints », *International Journal of Computer Vision*, vol. 60, n° 2, p. 91-110, 2004. doi:10.1023/B:VISI.0000029664.99615.94.

[7] T. Ojala, M. Pietikäinen, T. Mäenpää, « Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns », *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 24, n° 7, p. 971-987, 2002. doi:10.1109/TPAMI.2002.1017623.

[8] M. Turk, A. Pentland, « Eigenfaces for Recognition », *Journal of Cognitive Neuroscience*, vol. 3, n° 1, p. 71-86, 1991. doi:10.1162/jocn.1991.3.1.71.

[9] P. Viola, M. Jones, « Rapid Object Detection Using a Boosted Cascade of Simple Features », *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, vol. 1, p. 511-518, 2001. doi:10.1109/CVPR.2001.990517.

[10] N. Ahmed, T. Natarajan, K. R. Rao, « Discrete Cosine Transform », *IEEE Transactions on Computers*, vol. C-23, n° 1, p. 90-93, 1974. doi:10.1109/T-C.1974.223784.

[11] G. K. Wallace, « The JPEG Still Picture Compression Standard », *IEEE Transactions on Consumer Electronics*, vol. 38, n° 1, p. xviii-xxxiv, 1992. doi:10.1109/30.125072.

[12] Z. M. Hafed, M. D. Levine, « Face Recognition Using the Discrete Cosine Transform », *International Journal of Computer Vision*, vol. 43, n° 3, p. 167-188, 2001. doi:10.1023/A:1011183429707.

[13] C. Cortes, V. Vapnik, « Support-Vector Networks », *Machine Learning*, vol. 20, n° 3, p. 273-297, 1995. doi:10.1007/BF00994018.

[14] C.-W. Hsu, C.-C. Chang, C.-J. Lin, *A Practical Guide to Support Vector Classification*, rapport technique, Department of Computer Science, National Taiwan University, 2003 (révisé en 2016).

[15] C.-C. Chang, C.-J. Lin, « LIBSVM: A Library for Support Vector Machines », *ACM Transactions on Intelligent Systems and Technology*, vol. 2, n° 3, art. 27, 2011. doi:10.1145/1961189.1961199.

[16] F. Pedregosa et al., « Scikit-learn: Machine Learning in Python », *Journal of Machine Learning Research*, vol. 12, p. 2825-2830, 2011.

[17] A. Krizhevsky, I. Sutskever, G. E. Hinton, « ImageNet Classification with Deep Convolutional Neural Networks », *Advances in Neural Information Processing Systems (NIPS)*, vol. 25, p. 1097-1105, 2012.

[18] K. Simonyan, A. Zisserman, « Very Deep Convolutional Networks for Large-Scale Image Recognition », *International Conference on Learning Representations (ICLR)*, 2015. arXiv:1409.1556.

[19] Z. Dong, Y. Wu, M. Pei, Y. Jia, « Vehicle Type Classification Using a Semisupervised Convolutional Neural Network », *IEEE Transactions on Intelligent Transportation Systems*, vol. 16, n° 4, p. 2247-2256, 2015. doi:10.1109/TITS.2015.2402438.

[20] J. Redmon, S. Divvala, R. Girshick, A. Farhadi, « You Only Look Once: Unified, Real-Time Object Detection », *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, p. 779-788, 2016. doi:10.1109/CVPR.2016.91.

[21] Z. Luo et al., « MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization », *IEEE Transactions on Image Processing*, vol. 27, n° 10, p. 5129-5141, 2018. doi:10.1109/TIP.2018.2848705.

[22] J. Krause, M. Stark, J. Deng, L. Fei-Fei, « 3D Object Representations for Fine-Grained Categorization », *IEEE International Conference on Computer Vision Workshops (ICCVW)*, p. 554-561, 2013. doi:10.1109/ICCVW.2013.77.

[23] L. Yang, P. Luo, C. C. Loy, X. Tang, « A Large-Scale Car Dataset for Fine-Grained Categorization and Verification », *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2015. https://openaccess.thecvf.com/content_cvpr_2015/html/Yang_A_Large-Scale_Car_2015_CVPR_paper.html

[24] S. Tas, O. Sari, Y. Dalveren, S. Pazar, A. Kara, M. Derawi, *A Dataset Containing Tiny and Low Quality Images for Vehicle Classification*, Zenodo, 2022. doi:10.5281/zenodo.6634554.

[25] K. R. Rao, P. Yip, *Discrete Cosine Transform: Algorithms, Advantages, Applications*, Academic Press, 1990.

[26] R. A. Fisher, « The Use of Multiple Measurements in Taxonomic Problems », *Annals of Eugenics*, vol. 7, n° 2, p. 179-188, 1936. doi:10.1111/j.1469-1809.1936.tb02137.x.

[27] T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, 2ᵉ éd., Springer, 2009, section 7.10.

[28] E. B. Wilson, « Probable Inference, the Law of Succession, and Statistical Inference », *Journal of the American Statistical Association*, vol. 22, n° 158, p. 209-212, 1927. doi:10.1080/01621459.1927.10502953.
