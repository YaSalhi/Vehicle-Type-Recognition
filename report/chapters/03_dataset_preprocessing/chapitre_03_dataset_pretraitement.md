# Chapitre 3 — Dataset et prétraitement

> Rédaction : Membre 1. Relecture : Membre 2.
> Sources des chiffres : `notebooks/01_dataset_exploration.ipynb`, `notebooks/02_data_preprocessing.ipynb`, `data/metadata/dataset_info.json`, `data/metadata/dataset_split.csv`.
> Statut : relu par le Membre 2. Dataset, classes, prétraitement et format des données préparées validés par l'équipe (décisions D001, D002, D003 et D006).

## 3.1 Introduction

La qualité d'un système de classification dépend d'abord des données qui servent à l'entraîner et à l'évaluer. Ce chapitre décrit le jeu de données retenu, l'analyse exploratoire menée pour en vérifier la qualité, le nettoyage effectué, le découpage en ensembles d'entraînement, de validation et de test, puis le prétraitement appliqué aux images avant l'extraction des caractéristiques DCT (chapitre 4).

Le projet porte sur la *reconnaissance du type* d'un véhicule : chaque image contient un seul véhicule déjà recadré, et le système doit lui attribuer une classe. Il ne s'agit pas de détecter des véhicules dans une scène.

## 3.2 Choix du dataset

### 3.2.1 Source

Nous utilisons le jeu de données *A Dataset Containing Tiny and Low Quality Images for Vehicle Classification*, publié sur Zenodo le 11 juin 2022 par Tas, Sari, Dalveren, Pazar, Kara et Derawi [1] et associé à l'article [2]. Ses principales caractéristiques sont résumées dans le tableau 3.1.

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
| Origine des images | Véhicules recadrés à la main dans les vidéos d'une caméra de surveillance filmant une place à Konya (Turquie) [2] |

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

![Figure 3.1 — Nombre d'images par classe](../../figures/class_distribution.png)

**Figure 3.1 — Nombre d'images par classe dans le dataset brut.**

Cet équilibre a une conséquence pour l'évaluation : l'*accuracy* globale est une mesure pertinente, car elle n'est pas dominée par une classe majoritaire. Elle sera complétée par la matrice de confusion et le score F1 par classe (chapitre 6).

### 3.3.2 Exemples visuels

La figure 3.2 présente huit images tirées au hasard dans chaque classe. Toutes les vues sont prises en plongée, sous le même angle, sur le même fond de chaussée. Les images sont petites et peu nettes (flou, artefacts de compression), ce qui correspond à l'objectif annoncé par les auteurs : des images de faible qualité.

![Figure 3.2 — Exemples d'images par classe](../../figures/samples_per_class.png)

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

![Figure 3.3 — Luminosité moyenne par classe](../../figures/brightness_per_class.png)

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

![Figure 3.4 — Répartition par ensemble](../../figures/split_distribution.png)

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

![Figure 3.5 — Avant et après prétraitement](../../figures/before_after_preprocessing.png)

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

![Figure 3.6 — Histogrammes des pixels](../../figures/pixel_histograms.png)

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

## Références du chapitre

[1] S. Tas, O. Sari, Y. Dalveren, S. Pazar, A. Kara, M. Derawi, *A Dataset Containing Tiny and Low Quality Images for Vehicle Classification*, Zenodo, 2022. doi:10.5281/zenodo.6634554.

[2] S. Tas, O. Sari, Y. Dalveren, S. Pazar, A. Kara, M. Derawi, « Deep Learning-Based Vehicle Classification for Low Quality Images », *Sensors*, vol. 22, n° 13, art. 4740, 2022. doi:10.3390/s22134740.
