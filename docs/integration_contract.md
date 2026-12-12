# Contrat d'intégration entre les modules

Ce document fixe les formats d'échange avant que les membres développent leurs modules. Les détails marqués « à valider » doivent être décidés par l'équipe et consignés dans `decision_log.md`.

## 1. Chaîne de traitement

Image ou ROI → prétraitement → DCT → sélection / vectorisation des coefficients → standardisation → SVM → classe prédite.

La vidéo et la webcam, si elles sont développées, fournissent une succession d'images/ROI à cette même chaîne. Elles ne changent pas la méthode du classificateur.

## 2. Contrats par étape

| Étape | Producteur | Consommateur | Contrat à respecter |
|---|---|---|---|
| Lecture dataset | Membre 1 | Prétraitement / entraînement | Image lisible et label présent |
| Prétraitement | Membre 1 | Extracteur DCT | Image de taille fixe, niveaux de gris ou représentation convenue, type numérique cohérent |
| Extraction DCT | Membre 2 | Entraînement / prédiction | Vecteur unidimensionnel de dimension constante et ordre des coefficients constant |
| Étiquettes | Membre 1 | Membre 2 | Noms de classes stables selon `class_mapping.json` |
| Pipeline modèle | Membre 2 | Membre 3 | Un seul artefact chargeable contenant toutes les étapes apprises nécessaires, y compris la standardisation et le SVM |
| Prédiction | Membre 2 / service modèle | Application Membre 3 | Classe retournée appartenant au mapping documenté ; score/confiance uniquement si sa signification est expliquée |
| Interface | Membre 3 | Utilisateur | Entrée acceptée, classe affichée, erreur d'entrée gérée clairement |

## 3. Paramètres qui doivent être identiques

- Taille d'image utilisée pour l'entraînement et l'inférence.
- Conversion en niveaux de gris ou choix de canaux.
- Méthode de redimensionnement.
- Normalisation des pixels si utilisée.
- Taille et sélection du bloc de coefficients DCT.
- Ordre d'aplatissement des coefficients.
- Standardisation ajustée sur les données d'entraînement uniquement.
- Ordre et noms des classes.

## 4. Découpage des données et prévention des fuites

- Le test reste isolé jusqu'à l'évaluation finale.
- Si plusieurs images viennent d'une même vidéo, d'une même séquence ou d'un même véhicule, éviter de répartir des images quasi identiques dans train et test.
- Toute transformation qui apprend des paramètres (par exemple standardisation) est ajustée sur train seulement.
- Les décisions de split doivent être reproductibles et enregistrées dans `data/metadata/`.

## 5. Configuration initiale à décider

| Paramètre | Décision de l'équipe |
|---|---|
| Dataset principal | À compléter |
| Classes retenues | À compléter |
| Taille d'entrée | À compléter |
| Conversion couleur | À compléter |
| Sélections DCT comparées | À compléter |
| Noyaux SVM | À compléter |
| Stratégie de validation | À compléter |
| Format du modèle final | À compléter |
| Extension vidéo/webcam | Oui / Non / À décider |

## 6. Critère d'intégration

Une image doit produire le même vecteur de caractéristiques lorsqu'elle passe par l'extracteur utilisé lors de l'entraînement et par celui utilisé au moment de l'inférence. L'application ne doit pas réimplémenter la DCT de façon indépendante : elle doit appeler le module partagé du projet.
