# Fiche de sélection du dataset

Rédigé par le Membre 1 et validé par les trois membres (décisions D001 et D002 de `decision_log.md`).

## Dataset principal

- **Nom :** *A Dataset Containing Tiny and Low Quality Images for Vehicle Classification*
- **URL officielle :** https://zenodo.org/records/6634554 (DOI [10.5281/zenodo.6634554](https://doi.org/10.5281/zenodo.6634554))
- **Fichier :** `Dataset (Vehicles).rar`, 28 978 626 octets, MD5 `a823506109b7e0fcd063551bfea18a59`
- **Publication / version :** publié sur Zenodo le 11/06/2022 par S. Tas, O. Sari, Y. Dalveren, S. Pazar, A. Kara et M. Derawi. Article associé, à citer : Tas et al., *Deep Learning-Based Vehicle Classification for Low Quality Images*, Sensors 2022, 22(13), 4740, doi:[10.3390/s22134740](https://doi.org/10.3390/s22134740).
- **Licence et conditions d'utilisation :** CC-BY 4.0 (accès ouvert). L'utilisation est libre ; citer l'article ci-dessus.
- **Nombre total d'images :** 4 800
- **Classes disponibles :** `bike`, `car`, `juggernaut`, `minibus`, `pickup`, `truck` (6 classes)
- **Nombre d'images par classe :** 800, soit 795 pour `truck` après retrait de 5 doublons exacts.
- **Type d'annotation :** étiquette de classe uniquement, donnée par le nom du dossier (pas de boîte englobante).
- **Résolution et formats :** 100 × 100 px, 96 dpi, RGB, JPEG.
- **Images extraites de vidéos ?** Oui. Les véhicules ont été recadrés à la main dans les images d'une caméra de surveillance qui filme une place à Konya (Turquie), selon l'article.
- **Identifiants de séquence ou de véhicule disponibles ?** Non. Les fichiers sont seulement numérotés par classe (`bike1.jpg` … `bike800.jpg`).
- **Contraintes de téléchargement :** archive RAR de 29 Mo à extraire avec 7-Zip ou WinRAR. Renommer le dossier extrait `Dataset (Vehicles)` en `Dataset_Vehicles` et le placer dans `data/raw/Dataset_Vehicles/` : c'est le chemin utilisé par le code et par `data/metadata/dataset_split.csv`. Le dossier `data/raw/` n'est pas versionné.

### À ne pas confondre : enregistrement Zenodo 8282760

Les mêmes auteurs ont publié en 2023 un autre enregistrement, *A Dataset Containing Tiny Vehicle Images Collected in Low Quality Imaging Conditions* (https://zenodo.org/records/8282760, `Dataset.rar`). **Ce n'est pas la même version, ne pas l'utiliser :**

- les noms de fichiers sont les mêmes, mais les images sont différentes ;
- la classe y est orthographiée `jaggernaut` ;
- elle contient 62 doublons exacts au lieu de 5.

Avec cette version, `data/metadata/dataset_split.csv` ne correspond plus aux images : 11 paires de doublons se retrouveraient à la fois en train et en test.

## Comparaison avec d'autres datasets publics

> Ajouté le 25/12/2026 par le Membre 2 pour compléter T02 ; à relire par le Membre 1. Chiffres et licences vérifiés sur les pages officielles ou les articles des auteurs ; « non vérifiée » signale une information que nous n'avons pas pu confirmer.

| Dataset | Images | Classes | Origine et format | Licence | Adéquation au projet |
|---|---|---|---|---|---|
| **Zenodo 6634554** (Tas et al., 2022) — **retenu** | 4 800 | 6 types : `bike`, `car`, `juggernaut`, `minibus`, `pickup`, `truck` (800 chacune) | Caméra de surveillance fixe ; véhicules déjà recadrés, 100 × 100 px | CC-BY 4.0 | Très bonne : une image = un véhicule = un type ; équilibré ; léger (29 Mo) |
| **BIT-Vehicle** (Dong et al., 2015) [1] | 9 850 | 6 types : bus (558), microbus (883), minivan (476), sedan (5 922), SUV (1 392), truck (822) | Deux caméras, vues de face ; images 1 600 × 1 200 et 1 920 × 1 080, position du véhicule annotée | Non vérifiée (diffusé pour la recherche) | Moyenne : déséquilibre marqué (60 % de berlines), recadrage à faire à partir des annotations, gros volume |
| **MIO-TCD**, partie classification (Luo et al., 2018) [2] | 648 959 | 11 classes, dont véhicules (voiture, bus, pick-up, camion porteur, semi-remorque, fourgon, moto, vélo…), piétons et fond | Caméras de trafic au Canada et aux États-Unis ; recadrages de tailles variables | CC BY-NC-SA 4.0 | Moyenne : classes proches des nôtres, mais volume très lourd pour un SVM, classes non-véhicules à écarter, fort déséquilibre |
| **Stanford Cars** (Krause et al., 2013) [3] | 16 185 | 196 modèles précis de voitures (marque, modèle, année) | Photos du web, haute résolution | Non vérifiée | Faible : reconnaissance fine de modèles de voitures, pas de types de véhicules (aucun camion, bus ni deux-roues) |
| **CompCars** (Yang et al., 2015) [4] | 208 826 au total (web et surveillance) | 1 716 modèles de voitures | Photos du web et images de caméras de surveillance (vues de face) | Recherche non commerciale, accord de diffusion à signer, redistribution interdite | Faible : même problème que Stanford Cars ; accès soumis à accord |

**Conclusion.** Le dataset retenu est le seul qui réunit les quatre conditions du projet : des **types** de véhicules (et non des modèles), des images **déjà recadrées** sur un véhicule, des classes **équilibrées** et une **licence ouverte** permettant de citer et de redistribuer les résultats. BIT-Vehicle et MIO-TCD restent intéressants pour un **test de robustesse** (autre caméra, autre point de vue), extension facultative du cahier des charges : les classes communes (voiture, bus/minibus, pick-up, camion) permettraient de mesurer la baisse de précision hors de la caméra d'origine. Ce test n'a pas été réalisé.

Références de la comparaison :

[1] Z. Dong, Y. Wu, M. Pei, Y. Jia, « Vehicle Type Classification Using a Semisupervised Convolutional Neural Network », *IEEE Transactions on Intelligent Transportation Systems*, vol. 16, n° 4, p. 2247-2256, 2015.
[2] Z. Luo et al., « MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization », *IEEE Transactions on Image Processing*, vol. 27, n° 10, p. 5129-5141, 2018. doi:10.1109/TIP.2018.2848705. Page officielle : https://tcd.miovision.com/challenge/dataset.html
[3] J. Krause, M. Stark, J. Deng, L. Fei-Fei, « 3D Object Representations for Fine-Grained Categorization », *IEEE ICCV Workshops (3dRR)*, 2013.
[4] L. Yang, P. Luo, C. C. Loy, X. Tang, « A Large-Scale Car Dataset for Fine-Grained Categorization and Verification », *IEEE CVPR*, 2015. Page officielle : https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/

## Critères d'évaluation

| Critère | Évaluation | Commentaire / preuve |
|---|---|---|
| Adéquation avec la reconnaissance de types | Bonne | Une image recadrée = un véhicule et une classe : correspond à la version obligatoire du projet (classification d'une image ou d'un recadrage). |
| Qualité des labels | Bonne | Aucun contenu présent dans deux classes différentes. Quelques cas ambigus repérés à l'œil : un trois-roues en `bike`, de petits camions `truck` proches des pickups, des utilitaires `car` proches des minibus (notebook 01). |
| Quantité par classe | Suffisante | 800 images par classe, 795 pour `truck` après nettoyage. Le split donne 560 images d'entraînement par classe (555 pour `truck`). |
| Équilibre des classes | Excellent | 16,67 % par classe, pas de rééchantillonnage nécessaire ; l'accuracy est pertinente, à compléter par la matrice de confusion et le F1 par classe. |
| Variété des angles / éclairages / fonds | Limitée | Une seule caméra fixe, donc un seul point de vue et un même fond. Faible luminosité et météo variées : niveau de gris moyen de 131 (pickup) à 144 (bike) selon la classe. La généralisation à d'autres caméras n'est pas garantie. |
| Risque de doublons ou de fuite entre splits | Moyen, maîtrisé | 5 doublons exacts (tous `truck`) retirés avant le split. Les images viennent de vidéos sans identifiant de séquence : des quasi-doublons sont possibles. 149 candidats ont été trouvés par hash perceptuel, faux positifs pour la plupart ; une seule paire très proche (car59 / car60). Le split stratifié de `data/metadata/dataset_split.csv` ne contient aucun doublon exact entre train, val et test. |
| Licence compatible avec le projet | Oui | CC-BY 4.0 : usage académique autorisé, avec citation. |
| Facilité de téléchargement et d'exploitation | Bonne | Téléchargement direct de 29 Mo sans compte, un dossier par classe, images déjà à taille fixe. |

## Décision de l'équipe

- **Dataset retenu :** Zenodo 6634554 (Tas et al., 2022), copie utilisée par le Membre 1. Vérifié le 14/12/2026 : ses 4 800 images sont identiques octet par octet à l'archive officielle.
- **Classes retenues :** les 6 classes : `bike`, `car`, `juggernaut`, `minibus`, `pickup`, `truck`.
- **Dataset complémentaire :** Aucun (BIT-Vehicle ou MIO-TCD envisageables pour un test de robustesse, voir la comparaison ci-dessus)
- **Emplacement local des images brutes :** `data/raw/Dataset_Vehicles/` (décision D007, proposée). Le dossier `data/raw/dataset_secondary/` est réservé à un éventuel dataset complémentaire.
- **Date de validation :** validé par les trois membres (MOUNIB Yahya, SALHI Yassine, BENMAZZANE Nissrine), consigné le 24/12/2026
- **Justification :** Dataset ouvert et équilibré, déjà recadré sur un véhicule par image, adapté à une chaîne prétraitement + DCT + SVM. Sa faible variété (une seule caméra) est une limite à mentionner dans le rapport.
