# File Ownership — Attribution des fichiers et responsabilités

> Document de référence pour savoir qui crée, maintient et valide chaque élément du dépôt. Remplacer « Membre 1/2/3 » par les noms réels au démarrage.

## 1. Identification des membres

| Rôle | Nom | Branche Git | Responsabilité principale |
|---|---|---|---|
| Membre 1 | MOUNIB Yahya | `feature/member1-data` | Dataset, analyse, nettoyage, découpage et prétraitement |
| Membre 2 | SALHI Yassine | `feature/member2-dct-svm` | DCT, SVM, entraînement, optimisation et évaluation |
| Membre 3 | BENMAZZANE Nissrine | `feature/member3-application` | Application, intégration, démonstration et livraison |

## 2. Règles d'attribution

- **Responsable** : crée le fichier, en assure la cohérence et propose les modifications principales.
- **Relecteur** : vérifie le contenu avant fusion ; il ne remplace pas le responsable.
- **Fichier partagé** : plusieurs membres contribuent, mais une personne est désignée coordinateur pour éviter les modifications concurrentes.
- Les fichiers de données brutes ne sont pas modifiés après leur acquisition ; toute transformation est réalisée dans `interim/` ou `processed/`.
- Les noms et formats d'entrée/sortie doivent respecter `integration_contract.md`.

## 3. Attribution détaillée des fichiers

### Membre 1 — Dataset et prétraitement

| Fichier / dossier | Action attendue | Livrable / résultat |
|---|---|---|
| `data/raw/Dataset_Vehicles/` | Alimenter localement avec le dataset principal, sans altérer les originaux (D007) | Dataset source local |
| `data/raw/dataset_secondary/` | Ajouter le dataset complémentaire si retenu | Dataset complémentaire local |
| `data/interim/` | Conserver les résultats temporaires de préparation | Fichiers intermédiaires documentés |
| `data/processed/train/` | Organiser les données d'entraînement selon le format retenu | Données train préparées |
| `data/processed/validation/` | Organiser les données de validation | Données validation préparées |
| `data/processed/test/` | Organiser les données de test, isolées du développement | Données test préparées |
| `data/metadata/class_mapping.json` | Documenter l'identifiant et le nom de chaque classe | Correspondance stable des classes |
| `data/metadata/dataset_info.json` | Documenter source, version, licence, classes et tailles | Fiche dataset structurée |
| `data/metadata/dataset_split.csv` | Enregistrer l'affectation de chaque échantillon au split | Traçabilité des splits |
| `src/data/data_loader.py` | Créer les fonctions de lecture des données et labels | Chargeur réutilisable |
| `src/data/dataset_analyzer.py` | Décrire classes, tailles et distributions | Analyse descriptive |
| `src/data/data_cleaner.py` | Vérifier les fichiers illisibles et doublons selon la méthode convenue | Rapport de nettoyage |
| `src/data/data_splitter.py` | Créer les splits de façon reproductible | Découpage documenté |
| `src/preprocessing/image_preprocessor.py` | Définir le prétraitement commun | Prétraitement réutilisable |
| `notebooks/01_dataset_exploration.ipynb` | Explorer le dataset et les classes | Notebook exploratoire |
| `notebooks/02_data_preprocessing.ipynb` | Tester et documenter le prétraitement | Notebook de préparation |
| `tests/test_data_loader.py` | Vérifier le chargement et les étiquettes | Tests du chargement |
| `tests/test_preprocessing.py` | Vérifier dimensions, type et cohérence de sortie | Tests de prétraitement |

### Membre 2 — DCT, SVM et évaluation

| Fichier / dossier | Action attendue | Livrable / résultat |
|---|---|---|
| `src/features/dct_extractor.py` | Définir la DCT et la sélection des coefficients | Extracteur DCT réutilisable |
| `src/models/svm_classifier.py` | Définir la configuration du classificateur SVM | Module de classification |
| `src/models/model_trainer.py` | Entraîner, rechercher les paramètres et sauvegarder le pipeline | Modèle/pipeline entraîné |
| `src/models/model_predictor.py` | Fournir la fonction de prédiction utilisant le pipeline sauvegardé | Interface de prédiction côté modèle |
| `src/evaluation/metrics.py` | Calculer les métriques de classification | Résultats numériques |
| `src/evaluation/confusion_matrix.py` | Produire la matrice de confusion | Figure et données de matrice |
| `src/evaluation/model_comparator.py` | Comparer les expériences validées | Tableau comparatif |
| `models/trained/` | Déposer uniquement le modèle final approuvé et ses informations associées | Artefact final de modèle |
| `models/experiments/` | Conserver localement les modèles expérimentaux non retenus | Artefacts intermédiaires, non versionnés par défaut |
| `results/metrics/` | Enregistrer les métriques et comparaisons | CSV ou autres tableaux de résultats |
| `results/figures/` | Enregistrer les visualisations des expériences | Figures destinées au rapport |
| `results/logs/` | Conserver les paramètres et journaux d'expériences utiles | Traçabilité des essais |
| `notebooks/03_dct_analysis.ipynb` | Analyser et visualiser les coefficients DCT | Notebook DCT |
| `notebooks/04_svm_experiments.ipynb` | Tester les configurations SVM | Notebook expériences |
| `notebooks/05_model_evaluation.ipynb` | Évaluer les modèles | Notebook évaluation |
| `notebooks/06_final_results.ipynb` | Reproduire les résultats finaux retenus | Notebook résultats finaux |
| `tests/test_dct_extractor.py` | Vérifier la dimension et la stabilité des caractéristiques | Tests DCT |
| `tests/test_svm_classifier.py` | Vérifier l'entraînement et les prédictions | Tests SVM |
| `tests/test_model_predictor.py` | Vérifier le chargement et la prédiction | Tests du module modèle |
| `scripts/predict_image.py` | Classer des images en ligne de commande avec le modèle final | Commande de prédiction |
| `tests/test_scripts_model.py` | Vérifier les commandes d'entraînement et d'évaluation | Tests de `train_model.py` et `evaluate_model.py` |
| `scripts/evaluate_robustness.py` | Mesurer la robustesse du modèle final à des perturbations des images de test | `results/metrics/robustesse_test.csv`, figure 6.5 |
| `tests/test_robustesse.py` | Vérifier les perturbations et les résultats de robustesse | Tests de robustesse |

### Membre 3 — Application, intégration et livraison

| Fichier / dossier | Action attendue | Livrable / résultat |
|---|---|---|
| `src/application/image_interface.py` | Préparer l'interface de prédiction sur image | Interface image |
| `src/application/video_processor.py` | Traitement vidéo sur une ROI fixe (D009) : une trame sur N, vote glissant, export annoté, vidéo de démonstration | Démonstration vidéo facultative (réalisée par le Membre 2, à relire) |
| `src/application/webcam_processor.py` | Traitement d'un flux webcam sur une ROI (D009) | Démonstration webcam facultative (réalisée par le Membre 2, à relire) |
| `src/utils/config.py` | Centraliser les paramètres applicatifs convenus | Configuration commune |
| `src/utils/paths.py` | Centraliser les chemins du projet | Gestion des chemins |
| `src/utils/logger.py` | Définir la journalisation applicative si nécessaire | Journaux applicatifs |
| `tests/test_utils.py` | Vérifier chemins, configuration et journalisation | Tests des utilitaires |
| `scripts/prepare_dataset.py` | Préparer le point d'entrée de préparation des données avec le Membre 1 | Commande de préparation |
| `scripts/train_model.py` | Préparer le point d'entrée d'entraînement avec le Membre 2 | Commande d'entraînement |
| `scripts/evaluate_model.py` | Préparer le point d'entrée d'évaluation avec le Membre 2 | Commande d'évaluation |
| `scripts/run_application.py` | Préparer le lancement de l'application | Commande d'exécution |
| `scripts/run_webcam.py` | Lancer la classification en direct sur la webcam (OpenCV) | Commande de démonstration webcam |
| `app.py` | Relier l'interface au service de prédiction | Application principale |
| `requirements.txt` | Maintenir la liste commune des dépendances validées | Environnement reproductible |
| `README.md` | Maintenir les instructions générales et de lancement | Guide d'utilisation |
| `scripts/build_report.py` | Assembler le rapport final (bibliographie commune, DOCX, PDF) | Rapport final |
| `report/front/` | Page de titre, résumé et abstract | Pages liminaires du rapport |
| `scripts/make_application_figures.py` | Produire les figures du chapitre 5 | Figures de l'application |
| `tests/test_application.py` | Vérifier les scénarios de l'application (image, vidéo, webcam, Streamlit) | Tests d'intégration applicative |
| `tests/test_systeme.py` | Vérifier chaque critère d'acceptation sur le système complet (T14) | Tests système |
| `docs/rapport_tests.md` | Documenter l'environnement, les résultats et les limites des tests (T14) | Compte rendu des tests |

## 4. Fichiers et dossiers partagés

| Élément | Coordinateur | Contributeurs | Règle |
|---|---|---|---|
| `docs/project_specification.md` | Membre 3 | Tous | Modifications validées collectivement |
| `docs/architecture.md` | Membre 3 | Membres 1 et 2 | Mettre à jour après changement de pipeline |
| `docs/development_plan.md` | Membre 3 | Tous | Planning et jalons suivis par tous |
| `docs/integration_contract.md` | Membre 3 | Membres 1 et 2 | Interfaces approuvées collectivement |
| `docs/task_board.md` | Membre 3 | Tous | Chaque personne met à jour ses tâches |
| `docs/meeting_log.md` | Membre 3 | Tous | Une entrée par réunion |
| `docs/decision_log.md` | Membre 3 | Tous | Toute décision technique importante est tracée |
| `docs/dataset_selection.md` | Membre 1 | Tous | Choix final approuvé par l'équipe |
| `docs/git_workflow.md` | Membre 3 | Tous | Règles communes de collaboration |
| `report/` | Membre 3 coordonne | Tous | Chaque membre rédige sa partie et relit les autres |
| `results/predictions/` | Membre 2 | Membre 3 | Exemples de prédictions validés et anonymisés si besoin |

## 5. Responsabilités sur le rapport

| Chapitre | Rédacteur principal | Relecteur |
|---|---|---|
| `01_introduction/` | Membre 3 | Membres 1 et 2 |
| `02_state_of_art/` | Tous, avec coordination Membre 3 | Tous |
| `03_dataset_preprocessing/` | Membre 1 | Membre 2 |
| `04_methodology/` | Membre 2 | Membre 1 |
| `05_implementation/` | Membre 3 | Membres 1 et 2 |
| `06_experiments_results/` | Membre 2 | Membre 1 |
| `07_conclusion/` | Membre 3, avec contributions de tous | Tous |
| Bibliographie et vérification des références | Membre 3 coordonne | Tous |
| Rapport PDF final | Membre 3 assemble | Validation des trois membres |

## 6. Fichiers qui ne doivent pas être modifiés sans accord

- Les labels et le mapping de classes après gel du protocole expérimental.
- Le découpage de test après le début des expérimentations finales.
- Le format de sortie du prétraitement et de l'extracteur DCT.
- Le pipeline final sauvegardé et ses paramètres.
- Les résultats déjà cités dans le rapport.

Toute modification de ces éléments doit être inscrite dans `docs/decision_log.md`.

## 7. Validation d'un livrable

Un fichier est considéré comme livré lorsque :
1. il est placé au chemin convenu ;
2. son rôle et son format sont documentés ;
3. il respecte le contrat d'intégration ;
4. il a été testé ou relu par au moins un autre membre ;
5. les changements sont commités et fusionnés dans `develop`.
