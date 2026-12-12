# Architecture fonctionnelle du système

## Chaîne principale — classification d'une image

1. Chargement d'une image étiquetée.
2. Prétraitement commun : taille fixe, conversion de couleur convenue et mise au format numérique.
3. Transformation DCT bidimensionnelle.
4. Sélection et vectorisation des coefficients définis dans le protocole expérimental.
5. Standardisation apprise sur les données d'entraînement.
6. Classification SVM multi-classes.
7. Évaluation sur des données non utilisées pour l'entraînement.
8. Sauvegarde du pipeline final.

## Chaîne d'utilisation

Image utilisateur ou ROI → prétraitement identique → extracteur DCT identique → pipeline standardisation + SVM → classe prédite → affichage.

## Extension vidéo / webcam

Une vidéo ou un flux webcam peut être lu image par image. L'utilisateur peut définir une ROI contenant un véhicule ; chaque ROI est envoyée au classificateur. La détection automatique de véhicules et le suivi multi-objets ne sont pas inclus dans l'architecture minimale.

## Séparation des responsabilités

- Données : Membre 1.
- DCT, SVM et métriques : Membre 2.
- Interface, adaptation vidéo/webcam et intégration : Membre 3.
