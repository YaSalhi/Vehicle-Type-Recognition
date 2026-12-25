# Tableau de suivi des tâches

> Mettre à jour ce tableau pendant les réunions. Membre 1 : MOUNIB Yahya ; Membre 2 : SALHI Yassine ; Membre 3 : BENMAZZANE Nissrine.

Statuts proposés : `À faire` · `En cours` · `À relire` · `Bloqué` · `Terminé`.

| ID | Tâche | Responsable | Dépendance | Statut | Échéance | Lien / remarque |
|---|---|---|---|---|---|---|
| T01 | Valider la problématique et le périmètre | Tous | — | À faire | Semaine 1 | |
| T02 | Comparer les datasets et licences | Membre 1 | T01 | À relire | Semaine 1 | Le dataset retenu est documenté (source, licence CC-BY 4.0, critères) dans `docs/dataset_selection.md`. Comparaison avec BIT-Vehicle, MIO-TCD, Stanford Cars et CompCars ajoutée le 25/12/2026 par le Membre 2 (`dataset_selection.md`), à relire par le Membre 1. |
| T03 | Choisir le dataset principal et les classes | Tous (M1 pilote) | T02 | Terminé | Semaine 1 | Zenodo 6634554 et les 6 classes (`class_mapping.json`), validés par les trois membres (D001, D002). |
| T04 | Définir les formats d'entrée/sortie des modules | Tous (M3 pilote) | T01 | À faire | Semaine 1 | `integration_contract.md` |
| T05 | Explorer et contrôler le dataset | Membre 1 | T03 | Terminé | Semaine 2 | `notebooks/01_dataset_exploration.ipynb`, figures dans `report/figures/` (PR #1). Source du dataset corrigée (PR #2). Vérification visuelle des étiquettes conclue (PR #8). |
| T06 | Préparer les splits et métadonnées | Membre 1 | T05 | Terminé | Semaine 2 | Fusionné (PR #5) : `data/metadata/` contient `dataset_split.csv` (70/15/15 stratifié, graine 42, 5 doublons retirés), `class_mapping.json` et `dataset_info.json`. Script `scripts/prepare_dataset.py`. Format `data/processed/` validé (D006). |
| T07 | Implémenter le prétraitement | Membre 1 | T04 | Terminé | Semaine 2 | Fusionné (PR #5) : `src/preprocessing/` et `src/data/`, `load_processed`, tests (57) et contrat d'intégration §2 bis. Prétraitement validé (D003 : 64 × 64, niveaux de gris ; un essai rapide DCT + SVM ne montre pas d'écart notable avec 100 × 100 ou RGB). |
| T08 | Implémenter l'extraction DCT | Membre 2 | T04 | À relire | Semaine 2 | `src/features/dct_extractor.py` (DCT globale ou par blocs 8 × 8, ordre zigzag, transformateur `DCTExtractor` pour le pipeline scikit-learn), 30 tests dans `tests/test_dct_extractor.py`, analyse dans `notebooks/03_dct_analysis.ipynb` (figures dans `results/figures/`). Contrat d'intégration §3 et §5 complétés. |
| T09 | Construire les premiers essais SVM | Membre 2 | T08 | À relire | Semaine 3 | `src/models/svm_classifier.py` (pipeline DCT → StandardScaler → SVC), `src/models/model_trainer.py` (entraînement, évaluation sur val, journal, sauvegarde), 16 tests dans `tests/test_svm_classifier.py`, `notebooks/04_svm_experiments.ipynb`. Meilleure configuration provisoire sur val : DCT globale 64 coefficients, RBF, C = 10 → 92,2 %. Test non utilisé. |
| T10 | Comparer les paramètres et configurations | Membre 2 | T09 | À relire | Semaine 3-4 | `notebooks/04_svm_experiments.ipynb`, partie 2 : 200 configurations en validation croisée 5 plis sur train (`grid_search`), choix par la règle « un écart-type » (`src/evaluation/model_comparator.py`). Proposé : DCT globale 64 coefficients, RBF, C = 3, gamma = 0,02 (D004, D005) ; CV 89,6 %, val 92,6 %. Test non utilisé. |
| T11 | Produire les métriques et matrices de confusion | Membre 2 | T10 | À relire | Semaine 4-5 | `notebooks/05_model_evaluation.ipynb`, `src/evaluation/metrics.py` et `confusion_matrix.py` (8 tests). Test évalué une seule fois : **93,1 %** (IC 95 % : 91,0–94,7 %), F1 macro 0,931. Modèle dans `models/trained/dct_svm_pipeline.joblib` (+ fiche JSON). Résultats dans `results/metrics/`, figures dans `results/figures/`. |
| T12 | Construire l'interface de prédiction sur image | Membre 3 | T04 | À relire | Semaine 3 | Réalisé le 25/12/2026 par le Membre 2 (à relire par le Membre 3) : `src/application/image_interface.py` (lecture et contrôle de l'image, ROI, prédiction, indicateur d'hésitation choisi sur val), `app.py` (Streamlit : image téléversée ou exemple du test, recadrage, scores), `scripts/run_application.py`. Décision D008 proposée. |
| T13 | Intégrer le pipeline entraîné dans l'application | Membre 3 | T10 | À relire | Semaine 4 | L'application charge `models/trained/dct_svm_pipeline.joblib` par `load_predictor` (aucune réimplémentation du prétraitement ni de la DCT). Vérifié : depuis les fichiers bruts, l'interface redonne les prédictions de l'évaluation finale (`tests/test_application.py`). |
| T14 | Tester le système complet | Tous (M3 pilote) | T11, T13 | À faire | Semaine 5 | |
| T15 | Réaliser l'extension vidéo/webcam si retenue | Membre 3 | T14 | À faire | Semaine 5 | Optionnelle |
| T16 | Rédiger les chapitres du rapport | Tous | Résultats disponibles | En cours | Semaine 3-6 | Voir `report_plan.md`. Chapitre 3 rédigé par le Membre 1 (PR #6) et relu par le Membre 2. Chapitre 4 (méthodologie) et chapitre 6 (expérimentations et résultats) rédigés par le Membre 2, à relire par le Membre 1. |
| T17 | Assembler et relire le rapport final | Membre 3 | T16 | À faire | Semaine 6 | |
| T18 | Vérifier README, dépôt et reproductibilité | Tous (M3 pilote) | T14, T17 | À faire | Semaine 6 | Partie modèle (Membre 2) : `notebooks/06_final_results.ipynb` réentraîne la configuration retenue et vérifie que le modèle, les métriques, la matrice de confusion et les prédictions depuis les fichiers bruts sont identiques aux résultats publiés (17 vérifications sur 17). Synthèse dans `results/metrics/resultats_finaux_synthese.csv`. Commandes : `scripts/train_model.py` (entraîne sur train, évalue sur val, enregistre dans `models/experiments/`) et `scripts/evaluate_model.py` (métriques, matrice de confusion, `--split test` avec avertissement). |

## Blocages et actions

| Date | ID tâche | Blocage | Personne concernée | Action décidée | Responsable de l'action | État |
|---|---|---|---|---|---|---|
| 2026-12-14 | T03, T06, T07 | Décisions D001, D002, D003, D006 et contrat d'intégration proposés mais non validés. Le 24/12/2026 : D001, D002, D003 et D006 validés, PR #5 fusionnée, T03, T06 et T07 terminées. | Tous | Valider en réunion, puis fusionner la PR #5 | Membre 3 (coordination), Membre 1 | Résolu |
| 2026-12-14 | T06 | Choix entre `data/raw/dataset_primary/` (prévu par la structure) et `data/raw/Dataset_Vehicles/` (utilisé par le code) | Membre 1 | À trancher, puis consigner dans `decision_log.md`. Le 25/12/2026 : `data/raw/Dataset_Vehicles/` proposé (D007), structure et `.gitignore` corrigés | Membre 1 | Proposé, à valider |
