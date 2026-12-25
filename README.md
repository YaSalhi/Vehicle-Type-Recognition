# Vehicle Type Recognition — DCT + SVM

Reconnaissance du type d'un véhicule à partir d'une image : les caractéristiques sont les coefficients basse fréquence de la **transformée en cosinus discrète (DCT)** de l'image, et la classification est faite par une **machine à vecteurs de support (SVM)**.

Projet du module *Vision par ordinateur*, MAICS S3. Équipe :
- MOUNIB Yahya (Membre 1, données) ;
- SALHI Yassine (Membre 2, DCT, SVM et évaluation) ;
- BENMAZZANE Nissrine (Membre 3, application et intégration).

## Résultat

Six classes : `bike`, `car`, `juggernaut` (poids lourd articulé), `minibus`, `pickup` et `truck`. Le modèle retenu utilise la DCT globale de l'image 64 × 64 en niveaux de gris, avec les 64 premiers coefficients dans l'ordre zigzag, une standardisation et un SVM à noyau RBF (C = 3, γ = 0,02).

| Ensemble | Images | Précision | F1 macro |
|---|---:|---:|---:|
| Validation | 720 | 92,6 % | 0,926 |
| **Test** (utilisé une seule fois) | 720 | **93,1 %** (IC 95 % : 91,0 – 94,7 %) | 0,931 |

Les confusions les plus fréquentes concernent les paires `pickup` / `car` et `truck` / `minibus`. La prédiction prend environ 0,5 ms par image. Le détail est dans le chapitre 6 du rapport et dans `notebooks/05_model_evaluation.ipynb`.

> **Limite principale.** Toutes les images du dataset viennent d'une seule caméra de surveillance fixe (une place de Konya, en Turquie) : même angle, même fond. Sur les images de test perturbées (`python scripts/evaluate_robustness.py`), le modèle résiste au flou, à la compression JPEG et au bruit, mais un décalage de 10 % du cadrage lui coûte 23 points et un véhicule vu dans l'autre sens n'est reconnu qu'à 30 %. Les performances sur des photos prises sous un autre angle ou dans un autre décor seront donc nettement plus basses. Le système **classe** une image qui contient un seul véhicule déjà recadré : il ne **détecte** pas les véhicules dans une scène.

## Installation

Python 3.12 ou plus récent, imposé par les versions figées de NumPy, SciPy et scikit-learn (testé avec Python 3.14 sous Windows 11).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux / macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

## Données

Le dataset est celui de Tas et al. (2022), publié sur Zenodo (DOI [10.5281/zenodo.6634554](https://doi.org/10.5281/zenodo.6634554), licence CC-BY 4.0). Il contient 4 800 images. Les 5 doublons exacts sont retirés, ce qui laisse 4 795 images, réparties en train / validation / test (70 / 15 / 15 %, stratifié, graine 42).

Les images ne sont pas dans Git. Pour les télécharger et les vérifier :

```bash
python scripts/prepare_dataset.py --download   # télécharge l'archive (MD5 vérifié) dans data/raw/Dataset_Vehicles/
python scripts/prepare_dataset.py --export     # vérifie et écrit les tableaux prétraités dans data/processed/
```

L'extraction de l'archive `.rar` utilise 7-Zip s'il est installé, sinon le `tar` fourni avec Windows 10 et 11. Le découpage officiel (`data/metadata/dataset_split.csv`) et la correspondance classe ↔ indice (`data/metadata/class_mapping.json`) sont versionnés : tout le monde travaille donc sur les mêmes images.

Le modèle final (`models/trained/dct_svm_pipeline.joblib`) est aussi versionné. **Les données ne sont pas nécessaires pour utiliser l'application ou classer une image.**

## Utilisation

### Classer une image

```bash
python scripts/predict_image.py chemin/vers/image.jpg            # classe et 3 meilleurs scores
python scripts/predict_image.py img1.jpg img2.png --json         # une ligne JSON par image
```

Depuis Python :

```python
from src.models import load_predictor

predictor = load_predictor()                 # modèle final
result = predictor.predict("image.jpg")      # chemin, image PIL ou tableau numpy
print(result.class_name, result.top(3))
```

Les scores sont les sorties de décision du SVM : **ce ne sont pas des probabilités**.

### Application

```bash
python scripts/run_application.py            # ouvre l'application dans le navigateur
python scripts/run_application.py --check    # vérifie seulement l'installation
```

L'application (Streamlit, `app.py`) a trois onglets :
- **Image** : téléverser une image, prendre une photo avec la webcam ou choisir un exemple du jeu de test. On peut recadrer une zone d'intérêt (ROI). L'onglet affiche la classe prédite, le classement des scores, l'image 64 × 64 vue par le modèle, et un avertissement quand les deux meilleurs scores sont proches.
- **Vidéo** (extension facultative) : téléverser une vidéo ou utiliser la vidéo de démonstration, choisir une ROI fixe, puis classer une trame sur N avec un vote glissant. On peut télécharger la vidéo annotée.
- **À propos** : fonctionnement et limites.

### Webcam en direct (extension facultative)

```bash
python scripts/run_webcam.py                 # q : quitter, r : redessiner la ROI, s : capture
```

Ce script ouvre une fenêtre OpenCV. Il faut une caméra et un écran.

### Réentraîner et évaluer

```bash
python scripts/train_model.py --n-coeffs 64 --C 3 --gamma 0.02             # entraîne sur train, évalue sur val
python scripts/evaluate_model.py --model models/experiments/<fichier>.joblib --split val
python scripts/evaluate_model.py --split test                               # modèle final, à ne faire qu'une fois
```

`train_model.py` écrit le modèle dans `models/experiments/` et ajoute une ligne dans `results/logs/experiments.jsonl`. Pour seulement vérifier la reproduction sans modifier ce journal versionné, ajouter `--no-log` : la commande ci-dessus doit redonner 92,64 % sur la validation. Les scripts n'écrasent jamais un fichier existant sans `--overwrite`, et `train_model.py` refuse d'écrire dans `models/trained/`. `notebooks/06_final_results.ipynb` réentraîne la configuration retenue et vérifie que l'on retrouve exactement le modèle et les résultats publiés (17 vérifications).

### Tests

```bash
python -m pytest                             # 214 tests, environ 1 minute
python -m pytest tests/test_systeme.py       # critères d'acceptation seulement
```

Les tests qui ont besoin des images brutes sont ignorés si elles sont absentes. Le compte rendu se trouve dans `docs/rapport_tests.md`.

## Démarche

| Notebook | Contenu |
|---|---|
| `01_dataset_exploration` | classes, tailles, doublons, luminosité |
| `02_data_preprocessing` | niveaux de gris, 64 × 64 bilinéaire, découpage |
| `03_dct_analysis` | compaction de l'énergie, spectres par classe, choix des configurations DCT |
| `04_svm_experiments` | premiers essais, recherche d'hyperparamètres en validation croisée (règle d'un écart-type) |
| `05_model_evaluation` | évaluation unique sur le test, erreurs, indicateur d'hésitation |
| `06_final_results` | reproduction complète et synthèse |

Les choix (dataset, prétraitement, configuration DCT, hyperparamètres, interface, extension vidéo) sont justifiés dans `docs/decision_log.md`.

## Structure du dépôt

```text
app.py                  application Streamlit
src/
  data/                 chargement, nettoyage, découpage (Membre 1)
  preprocessing/        prétraitement commun (Membre 1)
  features/             extracteur DCT (Membre 2)
  models/               pipeline SVM, entraînement, prédiction (Membre 2)
  evaluation/           métriques, matrices de confusion, comparaison (Membre 2)
  application/          interface image, vidéo, webcam (Membre 3)
  utils/                chemins, configuration, journalisation
scripts/                commandes (préparation, entraînement, évaluation, prédiction, application, webcam)
notebooks/              démarche expérimentale (01 à 06)
data/metadata/          découpage, correspondance des classes, description du dataset
models/trained/         modèle final et sa fiche JSON
results/                métriques, figures, prédictions sur le test, journal des expériences
tests/                  tests unitaires, d'application et système
report/                 chapitres du rapport et rapport assemblé (report/final/)
docs/                   spécification, architecture, contrat d'intégration, décisions, suivi
```

L'arborescence complète se trouve dans `docs/project_tree.txt`, et l'architecture dans `docs/architecture.md`.

## Organisation de l'équipe

- Branches et fusions : `docs/git_workflow.md`.
- Répartition des fichiers : `docs/file_ownership.md`.
- Tâches : `docs/task_board.md`.
- Interfaces entre les modules : `docs/integration_contract.md`.

## Référence du dataset

Tas, S., Sari, O., Dalveren, Y., Pazar, S., Kara, A., & Derawi, M. (2022). *Deep Learning-Based Vehicle Classification for Low Quality Images*. Sensors, 22(13), 4740. https://doi.org/10.3390/s22134740
