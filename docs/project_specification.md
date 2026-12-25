# Fiche de cadrage du projet

## Sujet
Reconnaissance des types de véhicules par extraction de caractéristiques DCT et classification SVM.

## Problématique
Dans quelle mesure les coefficients de la transformée en cosinus discrète (DCT), utilisés comme descripteurs d'images, permettent-ils à un classificateur SVM de distinguer différentes catégories de véhicules ?

## Objectif principal
Concevoir, entraîner et évaluer un système qui reçoit une image (ou une région recadrée contenant un véhicule), applique un prétraitement uniforme, extrait un vecteur de caractéristiques DCT et prédit une catégorie à l'aide d'un SVM.

## Périmètre obligatoire
- Étude et sélection d'un dataset annoté par classe.
- Analyse de la distribution des classes et contrôle de qualité des images.
- Définition d'un découpage entraînement / validation / test sans fuite de données.
- Prétraitement uniforme des images.
- Extraction DCT et expérimentation sur plusieurs sélections de coefficients.
- Entraînement et comparaison de configurations SVM.
- Évaluation avec accuracy, precision, recall, F1-score, macro F1 et matrice de confusion.
- Sauvegarde du modèle et démonstration de prédiction sur image.
- Rapport scientifique et dépôt de code documenté.

## Extensions facultatives
- Test de robustesse sur un deuxième dataset ou sur des conditions différentes.
- Démonstration sur vidéo ou webcam, avec sélection d'une ROI.
- Détection automatique de véhicules dans une scène, uniquement si le temps et les consignes pédagogiques le permettent. Cette extension exige un détecteur distinct ; elle ne fait pas partie du classificateur DCT + SVM de base.

## Décisions à valider collectivement

> État au 25/12/2026 (détail dans `decision_log.md`) : dataset (D001), classes (D002), résolution et niveaux de gris (D003), format des données préparées (D006) **validés** ; découpage stratifié 70/15/15 appliqué (chapitre 3) ; coefficients DCT (D004), SVM et recherche d'hyperparamètres (D005), emplacement des données brutes (D007), interface Streamlit (D008) et démonstration vidéo/webcam facultative sur ROI fixe (D009) **proposés, à valider**.

- Dataset principal et licence d'utilisation.
- Noms définitifs des classes.
- Résolution d'entrée.
- Traitement couleur ou niveaux de gris.
- Configuration des coefficients DCT à comparer.
- Noyaux SVM et méthode de recherche d'hyperparamètres.
- Stratégie de découpage des données, notamment si les images proviennent de vidéos.
- Démonstration finale obligatoire ou facultative.

## Critères d'acceptation
1. Un utilisateur peut fournir une image et obtenir une classe prédite.
2. La chaîne de prédiction réutilise exactement le prétraitement et l'extracteur DCT du modèle entraîné.
3. Les résultats sont calculés sur un ensemble de test isolé.
4. Les expériences et paramètres sont traçables.
5. Le dépôt contient les instructions permettant de reproduire l'entraînement et la prédiction.
6. Le rapport décrit les limites et ne présente pas la classification comme une détection d'objets.
