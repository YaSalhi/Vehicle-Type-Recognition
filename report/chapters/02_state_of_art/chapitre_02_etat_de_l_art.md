# Chapitre 2 — État de l'art

> Responsable : tous, coordination Membre 3. Rédaction : Membre 2, le 25/12/2026. Statut : brouillon, **à relire par tous**.
> Les références ont été vérifiées sur les articles ou sur leurs notices (éditeur, archive de la conférence). Les chiffres de datasets viennent de `docs/dataset_selection.md`.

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
- la **marque et le modèle**, comme dans les travaux de Petrović et Cootes [3]. Cette reconnaissance fine exige des images nettes, souvent prises de face.

Une chaîne complète de surveillance enchaîne donc une détection et une classification. Nos images contiennent déjà un seul véhicule recadré : le projet ne traite que la seconde étape. Cette distinction est importante pour interpréter l'application (chapitre 5). Celle-ci classe une zone choisie par l'utilisateur mais ne détecte pas les véhicules dans une scène.

## 2.3 Caractéristiques conçues à la main

Avant l'apprentissage profond, la classification d'images reposait sur deux étapes séparées : extraire un vecteur de caractéristiques, puis le donner à un classifieur. Plusieurs familles de descripteurs ont dominé :

- **Gradients orientés.** Les histogrammes de gradients orientés (HOG) de Dalal et Triggs [4] décrivent la forme locale par la distribution des orientations de contours, dans de petites cellules. Associés à un SVM linéaire, ils sont devenus une référence pour la détection de piétons puis de véhicules [2]. Petrović et Cootes [3] montrent aussi que des représentations fondées sur les gradients, extraites de l'avant du véhicule, suffisent à reconnaître la marque et le modèle.
- **Points d'intérêt.** SIFT [5] détecte des points caractéristiques et décrit leur voisinage de façon invariante à l'échelle et à la rotation. Il convient bien à la mise en correspondance, mais il est moins adapté à de petites images de faible qualité, où peu de points stables existent.
- **Texture.** Les motifs binaires locaux (LBP) [6] codent chaque pixel par la comparaison avec ses voisins. Leur histogramme est un descripteur de texture simple, robuste aux variations de luminosité.
- **Représentations globales.** Plutôt que de décrire des détails locaux, on peut projeter toute l'image sur une base de fonctions et garder les composantes principales. C'est le principe des « eigenfaces » [7], qui utilisent une analyse en composantes principales, et des méthodes fondées sur la DCT (section 2.4).
- **Classifieurs en cascade.** Pour la détection rapide, Viola et Jones [8] combinent des caractéristiques de Haar très simples et une cascade de classifieurs renforcés (*boosting*). La méthode a été largement reprise pour les véhicules [1].

Ces méthodes ont un avantage commun : elles sont **légères, rapides et interprétables**. Leur limite est que les caractéristiques sont fixées à l'avance : si elles ne capturent pas ce qui distingue les classes, le classifieur ne peut pas le rattraper.

## 2.4 La DCT comme descripteur d'image

La transformée en cosinus discrète a été introduite par Ahmed, Natarajan et Rao [9]. Elle décompose un signal en une somme de cosinus de fréquences croissantes. Pour les images naturelles, elle **concentre l'essentiel de l'énergie dans quelques coefficients de basse fréquence**. C'est pour cette raison qu'elle est au cœur de la compression JPEG [10] : JPEG applique la DCT à des blocs de 8 × 8 pixels, parcourt les coefficients dans un ordre zigzag (des basses vers les hautes fréquences) et quantifie fortement les hautes fréquences.

Cette propriété de compaction en fait aussi un **outil de réduction de dimension** pour la reconnaissance. Hafed et Levine [11] l'utilisent pour la reconnaissance de visages. Ils gardent un petit nombre de coefficients DCT de basse fréquence de l'image entière, après une normalisation géométrique et lumineuse, et comparent cette approche aux eigenfaces (transformée de Karhunen-Loève). La DCT y apparaît comme une alternative crédible, dont la base de projection est fixe au lieu d'être apprise. Les avantages mis en avant sont les suivants :
- **base fixe** : aucune estimation sur les données n'est nécessaire, contrairement à l'analyse en composantes principales ;
- **calcul rapide**, par des algorithmes du type FFT ;
- **interprétation fréquentielle** : les basses fréquences décrivent la silhouette et la répartition de la luminosité, les hautes fréquences les détails fins et le bruit.

Deux variantes coexistent :
- la **DCT globale**, appliquée à toute l'image ;
- la **DCT par blocs**, comme dans JPEG, qui garde une information de position mais multiplie le nombre de coefficients.

Le chapitre 4 compare ces deux variantes sur nos images.

Nous n'avons pas trouvé de travail publié qui classe les **types de véhicules** avec des caractéristiques DCT et un SVM. Les travaux sur les véhicules utilisent surtout les gradients (HOG), les textures (LBP) ou, plus récemment, des réseaux de neurones. La DCT y apparaît surtout comme étape de prétraitement. Ce constat repose sur une recherche bibliographique limitée et ne prétend pas être exhaustif. Il fait de notre étude un essai de transposition, aux véhicules, d'une approche éprouvée pour les visages.

## 2.5 Les machines à vecteurs de support

Le SVM, formulé par Cortes et Vapnik [12], sépare deux classes par l'hyperplan qui maximise la marge, c'est-à-dire la distance aux exemples les plus proches. Ces exemples sont les vecteurs de support. Deux extensions le rendent adapté à des problèmes réels :
- la **marge souple** tolère des erreurs d'apprentissage, avec un coût réglé par le paramètre *C* ;
- l'**astuce du noyau** remplace le produit scalaire par une fonction noyau, comme le noyau gaussien (RBF), ce qui produit des frontières non linéaires sans calculer explicitement de nouvelles caractéristiques.

Plusieurs raisons ont fait du SVM le classifieur de référence des années 2000 en vision, notamment avec HOG [4] :
- il fonctionne bien avec des **vecteurs de dimension moyenne** et des **jeux de données de taille modeste** ;
- il a peu d'hyperparamètres ;
- son entraînement aboutit à une solution unique (problème convexe).

Hsu, Chang et Lin [13] donnent la démarche pratique que nous suivons :
1. standardiser les caractéristiques ;
2. essayer d'abord le noyau RBF ;
3. régler *C* et γ par validation croisée sur une grille logarithmique.

Pour plusieurs classes, la bibliothèque LIBSVM [14], utilisée par scikit-learn [15], combine des classifieurs « un contre un ».

## 2.6 Apprentissage profond

Depuis le succès d'AlexNet sur ImageNet [16], les réseaux de neurones convolutifs (CNN) dominent la classification d'images. Ils apprennent eux-mêmes une hiérarchie de caractéristiques, des contours aux parties d'objets. Des architectures plus profondes, comme VGG [17], ont encore amélioré les résultats. L'**apprentissage par transfert** permet d'adapter un réseau pré-entraîné sur ImageNet à un nouveau problème avec peu d'images, en réentraînant seulement ses dernières couches.

Pour les véhicules :
- **Type de véhicule** : Dong et al. [18] proposent un CNN semi-supervisé pour classer le type de véhicule sur le dataset BIT-Vehicle, qu'ils publient à cette occasion.
- **Détection et classification ensemble** : des détecteurs en une passe comme YOLO [19] localisent et classent les véhicules en même temps dans une scène, en temps réel.
- **Notre dataset** : les auteurs, Tas et al. [20], comparent un CNN léger qu'ils conçoivent (environ 17 000 paramètres) à un réseau VGG16 pré-entraîné dont ils réentraînent le dernier bloc. Leur CNN léger atteint 92,9 % de précision sur le test, et VGG16 affiné 99,2 % [20, section 3.3].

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
| Tas et al., 2022 (Zenodo 6634554) [20] | 4 800 | 6 types | Type de véhicule | Images recadrées de 100 × 100 pixels, une caméra de surveillance, classes équilibrées, CC-BY 4.0 : **retenu** |
| BIT-Vehicle [18] | 9 850 | 6 types | Type de véhicule | Images 1 600 × 1 200 ou 1 920 × 1 080, vues de face, 60 % de berlines |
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
3. Les résultats publiés par les auteurs du dataset [20] fournissent deux références sur les mêmes images : un CNN léger et un réseau affiné. Ils permettent de situer honnêtement notre approche (chapitre 6).

La question à laquelle les chapitres suivants répondent est donc : **jusqu'où une description purement fréquentielle et globale de l'image, sans apprentissage des caractéristiques, permet-elle d'aller ?**

## Références du chapitre

[1] Z. Sun, G. Bebis, R. Miller, « On-Road Vehicle Detection: A Review », *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 28, n° 5, p. 694-711, 2006. doi:10.1109/TPAMI.2006.104.

[2] S. Sivaraman, M. M. Trivedi, « Looking at Vehicles on the Road: A Survey of Vision-Based Vehicle Detection, Tracking, and Behavior Analysis », *IEEE Transactions on Intelligent Transportation Systems*, vol. 14, n° 4, p. 1773-1795, 2013. doi:10.1109/TITS.2013.2266661.

[3] V. S. Petrović, T. F. Cootes, « Analysis of Features for Rigid Structure Vehicle Type Recognition », *British Machine Vision Conference (BMVC)*, p. 61.1-61.10, 2004. doi:10.5244/C.18.61.

[4] N. Dalal, B. Triggs, « Histograms of Oriented Gradients for Human Detection », *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, vol. 1, p. 886-893, 2005. doi:10.1109/CVPR.2005.177.

[5] D. G. Lowe, « Distinctive Image Features from Scale-Invariant Keypoints », *International Journal of Computer Vision*, vol. 60, n° 2, p. 91-110, 2004. doi:10.1023/B:VISI.0000029664.99615.94.

[6] T. Ojala, M. Pietikäinen, T. Mäenpää, « Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns », *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 24, n° 7, p. 971-987, 2002. doi:10.1109/TPAMI.2002.1017623.

[7] M. Turk, A. Pentland, « Eigenfaces for Recognition », *Journal of Cognitive Neuroscience*, vol. 3, n° 1, p. 71-86, 1991. doi:10.1162/jocn.1991.3.1.71.

[8] P. Viola, M. Jones, « Rapid Object Detection Using a Boosted Cascade of Simple Features », *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, vol. 1, p. 511-518, 2001. doi:10.1109/CVPR.2001.990517.

[9] N. Ahmed, T. Natarajan, K. R. Rao, « Discrete Cosine Transform », *IEEE Transactions on Computers*, vol. C-23, n° 1, p. 90-93, 1974. doi:10.1109/T-C.1974.223784.

[10] G. K. Wallace, « The JPEG Still Picture Compression Standard », *IEEE Transactions on Consumer Electronics*, vol. 38, n° 1, p. xviii-xxxiv, 1992. doi:10.1109/30.125072.

[11] Z. M. Hafed, M. D. Levine, « Face Recognition Using the Discrete Cosine Transform », *International Journal of Computer Vision*, vol. 43, n° 3, p. 167-188, 2001. doi:10.1023/A:1011183429707.

[12] C. Cortes, V. Vapnik, « Support-Vector Networks », *Machine Learning*, vol. 20, n° 3, p. 273-297, 1995. doi:10.1007/BF00994018.

[13] C.-W. Hsu, C.-C. Chang, C.-J. Lin, *A Practical Guide to Support Vector Classification*, rapport technique, Department of Computer Science, National Taiwan University, 2003 (révisé en 2016).

[14] C.-C. Chang, C.-J. Lin, « LIBSVM: A Library for Support Vector Machines », *ACM Transactions on Intelligent Systems and Technology*, vol. 2, n° 3, art. 27, 2011. doi:10.1145/1961189.1961199.

[15] F. Pedregosa et al., « Scikit-learn: Machine Learning in Python », *Journal of Machine Learning Research*, vol. 12, p. 2825-2830, 2011.

[16] A. Krizhevsky, I. Sutskever, G. E. Hinton, « ImageNet Classification with Deep Convolutional Neural Networks », *Advances in Neural Information Processing Systems (NIPS)*, vol. 25, p. 1097-1105, 2012.

[17] K. Simonyan, A. Zisserman, « Very Deep Convolutional Networks for Large-Scale Image Recognition », *International Conference on Learning Representations (ICLR)*, 2015. arXiv:1409.1556.

[18] Z. Dong, Y. Wu, M. Pei, Y. Jia, « Vehicle Type Classification Using a Semisupervised Convolutional Neural Network », *IEEE Transactions on Intelligent Transportation Systems*, vol. 16, n° 4, p. 2247-2256, 2015. doi:10.1109/TITS.2015.2402438.

[19] J. Redmon, S. Divvala, R. Girshick, A. Farhadi, « You Only Look Once: Unified, Real-Time Object Detection », *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, p. 779-788, 2016. doi:10.1109/CVPR.2016.91.

[20] S. Tas, O. Sari, Y. Dalveren, S. Pazar, A. Kara, M. Derawi, « Deep Learning-Based Vehicle Classification for Low Quality Images », *Sensors*, vol. 22, n° 13, art. 4740, 2022. doi:10.3390/s22134740.

[21] Z. Luo et al., « MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization », *IEEE Transactions on Image Processing*, vol. 27, n° 10, p. 5129-5141, 2018. doi:10.1109/TIP.2018.2848705.

[22] J. Krause, M. Stark, J. Deng, L. Fei-Fei, « 3D Object Representations for Fine-Grained Categorization », *IEEE International Conference on Computer Vision Workshops (ICCVW)*, p. 554-561, 2013. doi:10.1109/ICCVW.2013.77.

[23] L. Yang, P. Luo, C. C. Loy, X. Tang, « A Large-Scale Car Dataset for Fine-Grained Categorization and Verification », *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2015. https://openaccess.thecvf.com/content_cvpr_2015/html/Yang_A_Large-Scale_Car_2015_CVPR_paper.html
