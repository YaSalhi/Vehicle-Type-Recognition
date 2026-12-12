# Workflow Git recommandé

## Branches

- `main` : version stable destinée à la livraison.
- `develop` : branche d'intégration de l'équipe.
- `feature/member1-data` : travail Membre 1.
- `feature/member2-dct-svm` : travail Membre 2.
- `feature/member3-application` : travail Membre 3.

## Cycle de travail

1. Mettre à jour sa branche à partir de `develop`.
2. Travailler uniquement sur les fichiers attribués ou coordonner toute modification partagée.
3. Faire des commits courts et descriptifs.
4. Pousser la branche et ouvrir une Pull Request vers `develop`.
5. Demander une revue à un autre membre.
6. Corriger les remarques et fusionner après validation.
7. À chaque jalon stable, fusionner `develop` dans `main`.

## Convention de commits

Préfixes suggérés :
- `data:` préparation et dataset
- `feat:` fonctionnalité
- `model:` DCT/SVM et entraînement
- `eval:` métriques et expériences
- `app:` interface et intégration
- `docs:` documentation et rapport
- `test:` tests
- `chore:` organisation du dépôt

Exemple de message : `model: documenter les paramètres du SVM RBF`.

## Règles de protection

- Ne pas pousser de dataset volumineux, d'environnement virtuel, de secrets ou de cache.
- Ne pas pousser de notebook contenant des sorties énormes ou des données sensibles.
- Ne pas modifier directement `main`.
- Ne pas écraser les résultats d'une expérience ; créer un nouvel identifiant ou nom de configuration.
- Tout changement des contrats d'intégration doit être validé par les trois membres.
