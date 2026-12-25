# Compte rendu des tests (T14)

> Tâche T14, « Tester le système complet », pilotée par le Membre 3. Rédigé par le Membre 2 le 25/12/2026, **à relire par le Membre 3**.

## 1. Environnement

| Élément | Valeur |
|---|---|
| Système | Windows 11 (64 bits) |
| Python | 3.14.8 (environnement virtuel `.venv`) |
| Bibliothèques principales | numpy 2.5.5, scikit-learn 1.10.0, opencv-python 5.1.0, Pillow 13.0.0, pandas 3.1.2, streamlit 1.69.0, pytest 9.2.0 |
| Données | images brutes dans `data/raw/Dataset_Vehicles/` (D007), split officiel `data/metadata/dataset_split.csv` |
| Modèle | `models/trained/dct_svm_pipeline.joblib` (DCT globale, 64 coefficients, RBF, C = 3, γ = 0,02) |

Commande : `python -m pytest` depuis la racine du dépôt.

## 2. Résultat global

**214 tests, 214 réussis, 0 échec, 0 ignoré**, en 80 s environ.

Les tests qui ont besoin du modèle final ou des images brutes sont **ignorés** (et non en échec) si ces fichiers sont absents, par exemple sur un clone sans les données. Sur un tel clone, il reste les tests sur données synthétiques.

| Fichier | Tests | Ce qui est vérifié |
|---|---:|---|
| `test_data_loader.py` | 39 | Liste des images, détection des fichiers corrompus et des doublons, split stratifié sans recouvrement et reproductible, correspondance classe ↔ indice, export `data/processed/`, cohérence du split officiel et de `dataset_info.json` |
| `test_preprocessing.py` | 18 | Niveaux de gris, redimensionnement 64 × 64 bilinéaire, normalisation dans [0, 1], formes et types |
| `test_dct_extractor.py` | 30 | DCT globale et par blocs, ordre zigzag, nombre de coefficients, inversibilité, compatibilité scikit-learn (`Pipeline`, `clone`) |
| `test_svm_classifier.py` | 18 | Construction du pipeline DCT → standardisation → SVM, entraînement, journal des expériences, sauvegarde, recherche d'hyperparamètres sur train, configuration retenue |
| `test_evaluation.py` | 8 | Exactitude, F1, métriques par classe, matrice de confusion, principales confusions, intervalle de Wilson |
| `test_model_comparator.py` | 6 | Choix de la configuration par la règle d'un écart-type (départage par la simplicité puis par C), tableaux des scores |
| `test_model_predictor.py` | 21 | Chargement du modèle, préparation des entrées (chemin, PIL, tableau, BGR), scores, prédictions identiques à l'évaluation finale |
| `test_scripts_model.py` | 11 | `train_model.py` et `evaluate_model.py` : entraînement puis évaluation, configuration retenue redonnant le modèle final |
| `test_utils.py` | 9 | Chemins, configuration de l'application (`VTR_*`), journalisation |
| `test_application.py` | 34 | Interface image (lecture, EXIF, refus dont image démesurée, ROI), vidéo (vidéo synthétique, lissage, export annoté, vidéo de démonstration), webcam simulée, application Streamlit lancée sans navigateur |
| `test_systeme.py` | 16 | Un test (ou plus) par critère d'acceptation, par les commandes qu'un utilisateur lance réellement (section 3) |
| `test_robustesse.py` | 4 | Fonctions de perturbation de `scripts/evaluate_robustness.py` (taille conservée, décalage exact, pas de bande noire) et cohérence des résultats publiés avec l'évaluation finale |

## 3. Critères d'acceptation

Les critères sont ceux de `docs/project_specification.md`.

| N° | Critère | Test(s) | Résultat |
|---|---|---|---|
| 1 | Un utilisateur peut fournir une image et obtenir une classe prédite | `test_critere1_ligne_de_commande` : `scripts/predict_image.py --json` sur 12 images de test (une bien classée et une erreur par classe) redonne les prédictions publiées. `test_critere1_image_quelconque_et_erreur_lisible` : une image PNG 640 × 480 est classée, un fichier absent donne un code d'erreur. `test_critere1_application_prete` : `run_application.py --check`. Dans l'application : `test_application_classe_un_exemple` | Validé |
| 2 | La chaîne de prédiction réutilise exactement le prétraitement et l'extracteur DCT du modèle entraîné | `test_critere2_meme_vecteur_de_caracteristiques` : pour 12 images, l'entrée 64 × 64 de l'application est identique, au bit près, à celle de `load_and_preprocess` (entraînement), et le vecteur DCT aussi. L'extracteur du pipeline est la classe partagée `src.features.dct_extractor.DCTExtractor` (critère d'intégration du contrat, §6) | Validé |
| 3 | Les résultats sont calculés sur un ensemble de test isolé | `test_critere3_test_isole_et_resultats_coherents` : aucune image du test dans train ou val ; les prédictions publiées portent exactement sur les 720 images du test et redonnent 93,06 %. `test_critere3_modele_entraine_sur_train_seulement` : le SVM a été ajusté sur 3 355 images, soit l'ensemble d'entraînement seul. Le test n'a servi qu'une fois (T11), après le choix de la configuration sur la validation (D004, D005) | Validé |
| 4 | Les expériences et paramètres sont traçables | `test_critere4_tracabilite` : `results/logs/experiments.jsonl` contient toutes les expériences avec leurs paramètres ; la configuration du modèle enregistré est celle de `resultats_finaux_synthese.csv` ; les décisions citées dans la fiche du modèle existent dans `decision_log.md` | Validé |
| 5 | Le dépôt contient les instructions permettant de reproduire l'entraînement et la prédiction | `test_critere5_scripts_documentes` : les 6 scripts répondent à `--help`. `test_critere5_readme_cite_des_commandes_existantes` : le README cite les commandes de préparation, d'entraînement, d'évaluation, de prédiction et de lancement, et elles existent. `test_critere5_dependances_figees` : toutes les dépendances de `requirements.txt` ont une version fixée. La reproduction complète est vérifiée par `notebooks/06_final_results.ipynb` (17 vérifications sur 17) et par `test_configuration_retenue_redonne_le_modele_final`. Les commandes sont décrites dans le `README.md` | Validé |
| 6 | Le rapport décrit les limites et ne présente pas la classification comme une détection d'objets | `test_critere6_application_annonce_ses_limites` : l'onglet « À propos » de l'application dit « classification, pas détection » et que les scores ne sont pas des probabilités. Pour le rapport, la vérification est une relecture (chapitres 6 et 7) | Validé pour l'application ; rapport à relire |

## 4. Scénarios de l'application vérifiés

| Scénario | Comment | Résultat |
|---|---|---|
| Démarrage de l'application | `AppTest` : aucune exception, titre, trois onglets, précision sur test dans la barre latérale | OK |
| Image d'exemple du jeu de test | `AppTest` : la classe prédite est l'une des 6 classes, tableau des scores affiché | OK |
| Modèle absent | `VTR_MODEL_PATH` vers un fichier absent : message « introuvable », pas de plantage | OK |
| Fichier refusé (extension, taille, image vide ou trop petite) | `test_entrees_refusees`, `test_refus_extension_taille_et_fichier_absent` : message clair (`ImageInputError`) | OK |
| Photo de téléphone tournée (EXIF) | `test_orientation_exif_respectee` | OK |
| ROI choisie par l'utilisateur | la ROI est appliquée **avant** le prétraitement (`test_roi_appliquee_avant_le_pretraitement`) ; ROI invalide refusée | OK |
| Vidéo de démonstration | `AppTest` : onglet Vidéo, vidéo fabriquée avec une image de test par classe, bouton « Analyser » | OK |
| Vidéo : classes trame par trame | une image de test par classe, 2 trames analysées par image : 12 trames sur 12 bien classées malgré la compression mp4v | OK |
| Webcam | `WebcamClassifier` avec des trames fournies par le test : une trame classée sur N, vote glissant ; caméra indisponible → code 1 et message | OK (sans vraie caméra) |
| Serveur réel | `scripts/run_application.py --headless --port 8765` : point de santé `/_stcore/health` → `ok` (vérification manuelle du 25/12/2026) | OK |

## 5. Ce qui n'est pas testé

- **Vraie caméra** : le script `run_webcam.py` (fenêtre OpenCV, sélection de la ROI à la souris) n'a pas été essayé avec une webcam. Seule la logique de traitement est testée.
- **Vraies vidéos de trafic** : la partie vidéo est testée sur des vidéos fabriquées à partir d'images du dataset. Rien ne garantit les performances sur des vidéos prises par une autre caméra.
- **Robustesse sur de vraies images d'autres caméras** : non mesurée. Les perturbations simulées (`scripts/evaluate_robustness.py`, chapitre 6, section 6.5.4) montrent une forte sensibilité au cadrage et à l'orientation. Toutes les images du dataset viennent du même dispositif ; c'est la principale limite du modèle (chapitre 6).
- **Navigateurs** : l'interface n'a été testée que sans navigateur (`streamlit.testing`) et par le point de santé du serveur, pas par des clics réels.
- **Téléversement dans l'application** : `streamlit.testing` ne simule pas `st.file_uploader` ni `st.camera_input`. La fonction derrière (`read_image`) est testée directement avec des octets, des chemins et des fichiers.

## 6. Reproduire

```bash
python -m pytest                       # toute la suite
python -m pytest tests/test_systeme.py # critères d'acceptation seulement
python -m pytest -rs                   # affiche les tests ignorés et pourquoi
```
