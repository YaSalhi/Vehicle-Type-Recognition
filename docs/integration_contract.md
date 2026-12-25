# Contrat d'intégration entre les modules

Ce document fixe les formats d'échange avant que les membres développent leurs modules. Les détails marqués « à valider » doivent être décidés par l'équipe et consignés dans `decision_log.md`.

## 1. Chaîne de traitement

Image ou ROI → prétraitement → DCT → sélection / vectorisation des coefficients → standardisation → SVM → classe prédite.

La vidéo et la webcam, si elles sont développées, fournissent une succession d'images/ROI à cette même chaîne. Elles ne changent pas la méthode du classificateur.

## 2. Contrats par étape

| Étape | Producteur | Consommateur | Contrat à respecter |
|---|---|---|---|
| Lecture dataset | Membre 1 | Prétraitement / entraînement | Image lisible et label présent. `load_processed(split)` (ou `get_data`) renvoie `(X, y)` pour `train`, `val` et `test`, selon `data/metadata/dataset_split.csv` |
| Prétraitement | Membre 1 | Extracteur DCT | Tableau numpy `float32` de forme `(64, 64, 1)` (H, W, C), niveaux de gris, valeurs dans [0, 1]. Lot : `(N, 64, 64, 1)`. Voir §2 bis |
| Extraction DCT | Membre 2 | Entraînement / prédiction | Vecteur unidimensionnel de dimension constante et ordre des coefficients constant |
| Étiquettes | Membre 1 | Membre 2 | Noms de classes stables selon `data/metadata/class_mapping.json` ; `y` est un tableau `int64` d'indices de ce mapping |
| Pipeline modèle | Membre 2 | Membre 3 | Un seul artefact chargeable contenant toutes les étapes apprises nécessaires, y compris la standardisation et le SVM |
| Prédiction | Membre 2 / service modèle | Application Membre 3 | Classe retournée appartenant au mapping documenté ; score/confiance uniquement si sa signification est expliquée. Voir §5 bis (`load_predictor`) |
| Interface | Membre 3 | Utilisateur | Entrée acceptée, classe affichée, erreur d'entrée gérée clairement |

## 2 bis. Interfaces Python fournies par le Membre 1

> Proposé le 14/12/2026. Dataset, classes et format de `data/processed/` validés par les trois membres (D001, D002, D003, D006). Le code de référence est dans `src/data/` et `src/preprocessing/`, et il est testé par `tests/test_data_loader.py` et `tests/test_preprocessing.py`.

```python
from src.data import get_data, load_processed, load_class_mapping
from src.preprocessing import preprocess_image, load_and_preprocess, IMG_SIZE

# Entraînement / évaluation (Membre 2) : entrée officielle = données prétraitées
# (créées une fois par membre avec `python scripts/prepare_dataset.py --export`)
X_train, y_train = load_processed("train")       # (3355, 64, 64, 1) float32, (3355,) int64
X_val,   y_val   = load_processed("val")         # (720, 64, 64, 1)
X_test,  y_test  = load_processed("test")        # réservé à l'évaluation finale
class_names = load_class_mapping()               # class_names[y] = nom

# Équivalent, en relisant les images brutes (mêmes tableaux)
data = get_data("data/raw/Dataset_Vehicles")
X_train, y_train = data["train"]   # (3355, 64, 64, 1) float32 dans [0, 1], (3355,) int64
X_val,   y_val   = data["val"]     # (720, 64, 64, 1)
X_test,  y_test  = data["test"]    # (720, 64, 64, 1) : réservé à l'évaluation finale
class_names = data["class_names"]  # = load_class_mapping() ; class_names[y] = nom

# Prédiction (Membre 3) : une image PIL -> même format qu'à l'entraînement
x = preprocess_image(pil_image)    # (64, 64, 1) float32
x = load_and_preprocess("photo.jpg")
```

**Données prétraitées (`data/processed/`)** :

| Fichier | Contenu |
|---|---|
| `data/processed/train/arrays.npz` | `X` (3355, 64, 64, 1) float32 dans [0, 1] · `y` (3355,) int64 · `paths` (chemins relatifs à `data/raw/Dataset_Vehicles`) · `class_names` |
| `data/processed/validation/arrays.npz` | idem, 720 images |
| `data/processed/test/arrays.npz` | idem, 720 images |

- **Ces fichiers ne sont pas versionnés** (`.gitignore`). Chaque membre les régénère avec `python scripts/prepare_dataset.py --export`, et le résultat est identique pour tous : il est fixé par le split et le mapping versionnés.
- **`load_processed` vérifie l'export :** il refuse un fichier exporté avec des classes différentes de `class_mapping.json`. Le message demande alors de relancer l'export.
- **Après tout changement du prétraitement, du split ou du mapping, il faut relancer `--export`.** Un test (`tests/test_data_loader.py`) vérifie que l'export est identique à `get_data`.

**Règles :**
- L'application, la vidéo et la webcam **appellent `preprocess_image`**, sans réimplémenter le prétraitement. Le redimensionnement d'OpenCV (`cv2.resize`) ne donne pas les mêmes pixels que celui de PIL, et les coefficients DCT seraient différents.
- **Les images OpenCV sont en BGR.** Avant l'appel, il faut les convertir : `Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))`. Sinon, la conversion en gris pondère le rouge et le bleu à l'envers.
- **Pour une ROI**, on recadre d'abord la zone du véhicule dans l'image d'origine, puis on passe ce recadrage à `preprocess_image`.
- **Les labels utilisés sont les indices de `class_mapping.json`.** Le nom d'une classe s'obtient avec `load_class_mapping()[indice]`.

## 3. Paramètres qui doivent être identiques

Valeurs actuelles (validées, décisions D002 et D003) :

| Paramètre | Valeur | Où elle est définie |
|---|---|---|
| Taille d'image | 64 × 64 px (`size = (largeur, hauteur)`) | `IMG_SIZE`, `src/preprocessing/image_preprocessor.py` |
| Conversion couleur | Niveaux de gris, PIL `convert("L")` (L = 0,299 R + 0,587 G + 0,114 B) | `to_grayscale` |
| Méthode de redimensionnement | PIL `Image.BILINEAR`, seulement si la taille diffère | `resize` |
| Normalisation des pixels | `float32`, division par 255, valeurs dans [0, 1] | `normalize` |
| Taille et sélection du bloc DCT | DCT 2D de type II orthonormée (`scipy.fft.dctn`, `norm="ortho"`). Deux méthodes implémentées : `global` (image entière, *n* premiers coefficients zigzag ; défaut *n* = 256) et `block` (blocs 8 × 8, *n* premiers coefficients zigzag par bloc). Choix final : décision D004, après les essais T09/T10 | `src/features/dct_extractor.py` (`DCTExtractor`) |
| Ordre d'aplatissement des coefficients | Zigzag JPEG : (0,0), (0,1), (1,0), (2,0), (1,1), (0,2)… En `block`, blocs parcourus ligne par ligne, de gauche à droite, *n* coefficients par bloc | `zigzag_indices`, `src/features/dct_extractor.py` |
| Standardisation | Ajustée sur `train` uniquement, incluse dans le pipeline sauvegardé | Membre 2 |
| Ordre et noms des classes | 0 `bike`, 1 `car`, 2 `juggernaut`, 3 `minibus`, 4 `pickup`, 5 `truck` | `data/metadata/class_mapping.json` |

Tout changement de l'une de ces valeurs passe par `docs/decision_log.md`. Il oblige à réentraîner le modèle.

## 4. Découpage des données et prévention des fuites

- Le test reste isolé jusqu'à l'évaluation finale.
- Si plusieurs images viennent d'une même vidéo, d'une même séquence ou d'un même véhicule, éviter de répartir des images quasi identiques dans train et test.
- Toute transformation qui apprend des paramètres (par exemple standardisation) est ajustée sur train seulement.
- Les décisions de split doivent être reproductibles et enregistrées dans `data/metadata/`.

**Application actuelle :**
- **Split fixe** dans `data/metadata/dataset_split.csv` : stratifié, 70/15/15, graine 42, soit 3 355 train, 720 val et 720 test. Il est fait après le retrait des 5 doublons exacts. Le fichier est relu tel quel par `get_data` : ne pas le régénérer une fois les expériences commencées.
- **Aucun doublon exact entre ensembles.** C'est vérifié par `tests/test_data_loader.py`.
- **Risque restant :** les images viennent d'une même caméra et n'ont pas d'identifiant de séquence. Des images quasi identiques, prises à des instants proches, peuvent se trouver dans des ensembles différents (par exemple car59 et car60). Ce risque est à mentionner dans le rapport.
- **Métadonnées :** source, nettoyage et effectifs sont dans `data/metadata/dataset_info.json`.

## 5. Configuration retenue

> Ce tableau était la liste des choix à faire au démarrage ; il donne maintenant la décision prise pour chacun et son statut (voir `decision_log.md`).

| Paramètre | Décision de l'équipe |
|---|---|
| Dataset principal | Validé : Zenodo 6634554 (Tas et al., 2022), voir `data/metadata/dataset_info.json` (D001) |
| Classes retenues | Validé : les 6 classes, voir `data/metadata/class_mapping.json` (D002) |
| Taille d'entrée | Validé : 64 × 64 px (D003) |
| Conversion couleur | Validé : niveaux de gris, 1 canal (D003) |
| Données prétraitées | Validé : `.npz` dans `data/processed/<train\|validation\|test>/`, lus avec `load_processed` ; non versionnés, régénérés par `prepare_dataset.py --export` (D006) |
| Sélections DCT comparées | Comparées en T09/T10 (notebook 04) : `global` *n* ∈ {16, …, 512}, `block` 8 × 8 *n* ∈ {1, …, 10}. Proposé (D004) : `global`, 64 coefficients |
| Noyaux SVM | Essayés en T09 (notebook 04) : linéaire 74–76 %, polynomial 73–78 %, RBF 85–92 % sur val ; RBF retenu. Proposé (D005) : RBF, C = 3, gamma = 0,02, après `StandardScaler` ; configuration complète dans `src.models.RETAINED_CONFIG` |
| Stratégie de validation | Appliqué en T10 : recherche des paramètres par validation croisée stratifiée à 5 plis sur `train` (graine 42), choix par la règle « un écart-type », confirmation sur `val` ; `test` utilisé une seule fois, pour l'évaluation finale (T11) |
| Format du modèle final | `models/trained/dct_svm_pipeline.joblib` : pipeline scikit-learn complet (DCT → StandardScaler → SVC), chargé par `joblib.load`. Entrée : `preprocess_image(image)[None]`, tableau `(1, 64, 64, 1)` ; sortie : indice de classe de `class_mapping.json`. Fiche `dct_svm_pipeline.json` à côté (configuration, classes, versions, résultats). L'application le charge avec `load_predictor` (§5 bis). Pas de probabilité : le SVC n'est pas calibré |
| Extension vidéo/webcam | Proposé (D009, à valider par le Membre 3) : ROI fixe choisie par l'utilisateur, une trame sur `step` (5 par défaut, au plus 300 trames), conversion BGR → RGB puis `VehiclePredictor.predict(..., bgr=True)`, vote majoritaire glissant sur les 5 dernières prédictions. Ni détection ni suivi. Voir §5 ter |

## 5 bis. Interface de prédiction fournie par le Membre 2

Module `src/models/model_predictor.py`, importable depuis `src.models`. L'application l'appelle pour toute prédiction : elle n'utilise ni `joblib.load`, ni `preprocess_image`, ni la DCT directement.

```python
from src.models import load_predictor

predictor = load_predictor()                 # une fois au démarrage ; models/trained/dct_svm_pipeline.joblib
result = predictor.predict("photo.jpg")      # ou image PIL, ou tableau numpy
result.class_index, result.class_name        # 1, "car"
result.scores                                # {"bike": ..., "car": 5.29, ...}
result.top(3)                                # [("car", 5.29), ("pickup", 4.25), ("minibus", 2.83)]
result.to_dict()                             # dict sérialisable en JSON

predictor.predict(frame, bgr=True)           # image OpenCV (cv2.imread, webcam)
predictor.predict_batch([img1, img2, ...])   # plusieurs images ou ROI d'une trame, en un appel
```

| Entrée de `predict` | Traitement |
|---|---|
| Chemin (`str` ou `Path`) | `load_and_preprocess` |
| Image PIL (toute taille, couleur ou gris) | `preprocess_image` |
| Tableau `uint8` `(H, W)`, `(H, W, 1)`, `(H, W, 3)` ou `(H, W, 4)` | Image brute : conversion en image PIL puis `preprocess_image`. Canaux supposés RGB, sauf `bgr=True`. Canal alpha ignoré |
| Tableau `float` `(64, 64)` ou `(64, 64, 1)`, valeurs dans [0, 1] | Considéré comme déjà prétraité |
| Autre (float d'une autre taille, autre type) | `ValueError` ou `TypeError` avec un message explicite |

- **Sortie** : `Prediction(class_index, class_name, scores, probabilities)`. `class_index` est un indice de `class_mapping.json` ; les noms viennent de la fiche JSON du modèle.
- **Signification de `scores`** : sortie de `decision_function` du SVC (forme « un contre tous », 6 valeurs). Chaque score vaut le nombre de duels « un contre un » gagnés par la classe, corrigé de la confiance des SVM binaires (au plus ±1/3). Le score le plus élevé désigne presque toujours `class_name` (classe du vote) ; en cas d'égalité de votes, les deux peuvent différer (4 images sur 720 en validation comme en test, toutes signalées comme hésitantes). L'écart entre les deux premiers renseigne sur l'hésitation du modèle. **Ce n'est pas une probabilité** : l'application ne doit pas l'afficher en pourcentage. `probabilities` vaut `None` pour le modèle actuel.
- **Ligne de commande** : `python scripts/predict_image.py image.jpg [--json]`.
- **Contrôle** : `tests/test_model_predictor.py` vérifie que, depuis les fichiers image bruts, le module redonne les prédictions de l'évaluation finale (notebook 05).

## 5 ter. Interfaces de l'application (Membre 3)

> Réalisé par le Membre 2 le 25/12/2026, **à relire par le Membre 3**. Code dans `src/application/`, testé par `tests/test_application.py`.

```python
from src.application import read_image, classify_image, roi_from_fractions, get_predictor
from src.application import classify_video, build_demo_video, write_annotated_video, WebcamClassifier

predictor = get_predictor(chemin_du_modele)              # chargé une seule fois (cache)
image = read_image(octets_ou_chemin, max_bytes=10 * 2**20, filename="photo.jpg")  # PIL RGB, ImageInputError sinon
roi = roi_from_fractions(image.size, 0.1, 0.1, 0.9, 0.9) # (gauche, haut, droite, bas) en pixels
result = classify_image(image, predictor, roi=roi)       # ImageResult
result.class_name, result.ranking, result.margin, result.hesitant, result.model_input  # entrée 64 × 64 vue par le modèle

video = classify_video("trafic.mp4", predictor, roi=(x0, y0, x1, y1), step=5, smoothing_window=5)
video.majority, video.agreement, video.to_rows()         # classe majoritaire, part des trames d'accord, frise

clf = WebcamClassifier(predictor, every=3, smoothing_window=5)
trame_annotee, etiquette = clf.process_frame(trame_bgr)  # trame OpenCV (BGR)
```

- **Erreurs** : `ImageInputError` (image) et `VideoInputError` (vidéo) portent un message destiné à l'utilisateur ; l'application l'affiche tel quel.
- **Hésitation** : `result.hesitant` vaut vrai si l'écart entre les deux meilleurs scores est inférieur à `HESITATION_MARGIN` (1,0, choisi sur la validation).
- **Ordre ROI puis prétraitement** : la ROI est découpée dans l'image d'origine, puis l'image recadrée passe par `preprocess_image` (via `VehiclePredictor`).

## 6. Critère d'intégration

Une image doit produire le même vecteur de caractéristiques lorsqu'elle passe par l'extracteur utilisé lors de l'entraînement et par celui utilisé au moment de l'inférence. L'application ne doit pas réimplémenter la DCT de façon indépendante : elle doit appeler le module partagé du projet.
