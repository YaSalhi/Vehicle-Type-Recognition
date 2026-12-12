# Vehicle Type Recognition — DCT + SVM

Projet de reconnaissance des types de véhicules par extraction de caractéristiques avec la transformée en cosinus discrète (DCT) et classification par machine à vecteurs de support (SVM).

## État de ce dépôt

Ce dépôt est un **squelette de projet pour le travail en groupe**. Il contient l'arborescence, des fichiers de coordination et des emplacements réservés aux futurs développements. Les fichiers Python sont volontairement vides : aucune implémentation n'est fournie dans cette version.

## Démarrage de l'équipe

1. Lire `docs/project_specification.md`.
2. Compléter les noms des trois membres dans `docs/file_ownership.md`.
3. Valider les entrées/sorties dans `docs/integration_contract.md`.
4. Choisir et documenter le dataset dans `docs/dataset_selection.md`.
5. Utiliser `docs/task_board.md` pour suivre le travail et `docs/development_plan.md` pour le calendrier.
6. Respecter `docs/git_workflow.md` pour les branches et les fusions.

## Rôles proposés

- **Membre 1 — Données** : exploration, nettoyage, découpage et prétraitement.
- **Membre 2 — Méthode** : extraction DCT, entraînement SVM, optimisation et évaluation.
- **Membre 3 — Application / intégration** : interface, prédiction à l'utilisation, vidéo/webcam optionnelles, intégration et livraison.

Les rôles sont des responsabilités principales, pas des silos : les décisions structurantes et la validation finale sont collectives.

## Structure principale

- `data/` : données brutes, intermédiaires, préparées et métadonnées.
- `notebooks/` : exploration et expériences.
- `src/` : futurs modules Python du projet.
- `models/` : modèles finaux et expérimentaux.
- `results/` : métriques, figures, prédictions et journaux.
- `tests/` : futurs tests.
- `report/` : chapitres, bibliographie, figures et rapport final.
- `docs/` : règles de collaboration et documents de pilotage.
- `scripts/` : futurs points d'entrée en ligne de commande.

## Périmètre conseillé

**Version obligatoire :** classification d'une image ou d'un recadrage contenant un véhicule, avec prétraitement, DCT et SVM.

**Extension facultative :** classification sur une vidéo ou une webcam à partir d'une région d'intérêt (ROI). La détection automatique de plusieurs véhicules dans une scène, éventuellement avec YOLO, est une extension distincte et ne doit pas bloquer la version obligatoire.

## Important

- Ne téléversez pas les datasets volumineux dans Git sans décision collective.
- Ne placez pas de données de test dans l'entraînement.
- Le prétraitement et l'extraction DCT utilisés à l'entraînement doivent être strictement identiques à ceux utilisés en prédiction.
- Toute performance annoncée dans le rapport doit provenir d'une expérience reproductible et documentée.
