# Architecture du système

> Mise à jour le 25/12/2026 (Membre 2), d'après le code. À relire par le Membre 3, coordinateur de ce document.

## 1. Vue d'ensemble

```text
                 ENTRAÎNEMENT (une fois)                              UTILISATION
 data/raw/Dataset_Vehicles/  ──►  src/data  ──►  dataset_split.csv     image, photo webcam, trame vidéo
                                     │            class_mapping.json        │  (ROI éventuelle)
                                     ▼                                       ▼
                         src/preprocessing.preprocess_image   ◄──── même fonction ────┐
                         gris, 64 × 64 bilinéaire, [0, 1]                              │
                                     │                                                 │
                                     ▼                                                 │
        ┌──────────── Pipeline scikit-learn enregistré (models/trained/dct_svm_pipeline.joblib) ─────────┐
        │  dct : DCTExtractor (globale, 64 coeff. zigzag) → scaler : StandardScaler → svm : SVC (RBF)     │
        └─────────────────────────────────────────────────────────────────────────────────────────────────┘
                                     │                                                 │
                                     ▼                                                 ▼
                   src/evaluation : métriques, matrices          src/models.VehiclePredictor : classe + scores
                   results/metrics, results/figures             src/application → app.py, scripts
```

Le point central est le **pipeline unique** : la DCT, la standardisation et le SVM sont enregistrés ensemble. L'évaluation et l'application chargent le même fichier et appellent la même fonction de prétraitement : une image donne donc exactement le même vecteur de caractéristiques à l'entraînement et à l'utilisation (critère d'intégration, vérifié par `tests/test_systeme.py`).

## 2. Modules

| Module | Rôle | Fonctions principales | Responsable |
|---|---|---|---|
| `src/data/` | Liste des images, nettoyage (corrompues, doublons), découpage stratifié, correspondance des classes, export des tableaux | `get_data`, `load_processed`, `load_class_mapping`, `clean_dataset`, `split_dataset` | Membre 1 |
| `src/preprocessing/` | Prétraitement commun | `preprocess_image`, `load_and_preprocess` | Membre 1 |
| `src/features/` | DCT 2D globale ou par blocs, parcours zigzag, transformateur scikit-learn | `DCTExtractor`, `extract_features`, `zigzag_indices` | Membre 2 |
| `src/models/` | Construction et entraînement du pipeline, journal des expériences, chargement et prédiction | `build_pipeline`, `train_pipeline`, `run_experiments`, `grid_search`, `save_pipeline`, `VehiclePredictor`, `load_predictor` | Membre 2 |
| `src/evaluation/` | Exactitude, F1, intervalle de Wilson, matrices de confusion, règle d'un écart-type | `classification_metrics`, `wilson_interval`, `per_class_metrics`, `compute_confusion`, `one_se_choice` | Membre 2 |
| `src/application/` | Lecture et contrôle des images, ROI, mise en forme des scores, indicateur d'hésitation ; vidéo et webcam sur ROI fixe | `read_image`, `classify_image`, `classify_video`, `WebcamClassifier` | Membre 3 |
| `src/utils/` | Chemins du projet, configuration de l'application (`VTR_*`), journalisation | `load_config`, `get_logger`, constantes de chemins | Membre 3 |
| `app.py` | Interface Streamlit (onglets Image, Vidéo, À propos) | — | Membre 3 |
| `scripts/` | Commandes : `prepare_dataset`, `train_model`, `evaluate_model`, `predict_image`, `run_application`, `run_webcam` | — | Tous |

Les noms exacts des fonctions et leurs entrées/sorties sont fixés dans `docs/integration_contract.md`.

## 3. Chaîne d'entraînement

1. `scripts/prepare_dataset.py --download --export` : téléchargement (MD5 vérifié), contrôle du découpage, tableaux prétraités dans `data/processed/`.
2. Choix de la configuration DCT sur la validation (`notebooks/03_dct_analysis.ipynb`, D004).
3. Choix de C et γ par validation croisée à 5 plis sur l'entraînement, avec la règle d'un écart-type (`notebooks/04_svm_experiments.ipynb`, D005).
4. Entraînement final sur train et enregistrement du pipeline avec sa fiche JSON (`models/trained/`).
5. Évaluation unique sur le test (`notebooks/05_model_evaluation.ipynb`, `scripts/evaluate_model.py --split test`).
6. Reproduction complète et contrôle des résultats publiés (`notebooks/06_final_results.ipynb`).

Chaque entraînement ajoute une ligne (configuration et scores) dans `results/logs/experiments.jsonl`.

## 4. Chaîne d'utilisation

Image utilisateur → `read_image` (contrôle du format et de la taille, orientation EXIF) → ROI éventuelle (`crop_roi`) → `VehiclePredictor.predict` (qui appelle `preprocess_image` puis le pipeline) → classe, scores de décision des 6 classes et écart entre les deux premiers → affichage.

Les scores sont les sorties de `decision_function` du SVM : ce ne sont pas des probabilités. Quand l'écart entre les deux premiers scores est inférieur à 1, l'application signale une hésitation. Sur la validation, ces images (6,7 %) sont mal classées dans 29 % des cas, contre 6 % pour les autres.

## 5. Extension vidéo / webcam (D009)

Une vidéo ou un flux de webcam est lu trame par trame avec OpenCV. L'utilisateur choisit une **ROI fixe** où passent les véhicules. Une trame sur N est recadrée sur cette ROI, convertie de BGR en RGB, puis classée par la même chaîne. Un vote majoritaire sur les 5 dernières prédictions stabilise l'étiquette affichée.

Il n'y a **ni détection ni suivi** : le modèle a appris sur des images contenant un seul véhicule recadré, et c'est la seule situation où il est fiable. La détection de plusieurs véhicules dans une scène (par exemple avec YOLO) reste hors du périmètre.

## 6. Configuration

Les paramètres de l'application sont dans `src/utils/config.py` et peuvent être changés par des variables d'environnement :
- `VTR_MODEL_PATH` : chemin du modèle ;
- `VTR_MAX_UPLOAD_MB` : taille maximale d'un fichier téléversé ;
- `VTR_TOP_K` : nombre de classes affichées dans le classement ;
- `VTR_VIDEO_FRAME_STEP` : nombre de trames entre deux analyses vidéo ;
- `VTR_VIDEO_MAX_FRAMES` : nombre maximal de trames analysées ;
- `VTR_SMOOTHING_WINDOW` : taille du vote glissant ;
- `VTR_CAMERA_INDEX` : caméra utilisée ;
- `VTR_LOG_LEVEL` : niveau de journalisation.

Les paramètres du modèle (taille 64 × 64, DCT, C, γ) ne sont pas configurables dans l'application : ils sont enregistrés dans le pipeline.
