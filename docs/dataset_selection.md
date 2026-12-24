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
- **Dataset complémentaire :** Aucun
- **Date de validation :** validé par les trois membres (MOUNIB Yahya, SALHI Yassine, BENMAZZANE Nissrine), consigné le 24/12/2026
- **Justification :** Dataset ouvert et équilibré, déjà recadré sur un véhicule par image, adapté à une chaîne prétraitement + DCT + SVM. Sa faible variété (une seule caméra) est une limite à mentionner dans le rapport.
