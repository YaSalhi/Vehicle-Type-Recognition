"""Prédiction avec le pipeline DCT + SVM enregistré (Membre 2, pour le Membre 3).

L'application (image, vidéo, webcam) ne réimplémente ni le prétraitement ni la
DCT : elle charge le modèle avec `load_predictor` et appelle `predict`.
Toute image passe ainsi par `src.preprocessing.preprocess_image`, comme à
l'entraînement (contrat d'intégration, §6).

Utilisation :

    from src.models import load_predictor

    predictor = load_predictor()            # models/trained/dct_svm_pipeline.joblib
    result = predictor.predict("photo.jpg")  # chemin, image PIL ou tableau numpy
    result.class_name                        # "car"
    result.scores                            # {"bike": ..., "car": ..., ...}

En ligne de commande :

    python scripts/predict_image.py image1.jpg image2.png [--json]

Sur les scores : le modèle final est un SVC sans calibration. `scores` contient
la sortie de `decision_function` (forme « un contre tous ») : plus le score est
élevé, plus la classe est probable, mais ce n'est pas une probabilité.
`probabilities` vaut `None`, sauf si le pipeline fournit `predict_proba`
(par exemple un SVC enveloppé dans `CalibratedClassifierCV`).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
from PIL import Image
from sklearn.pipeline import Pipeline

from src.data import PROJECT_ROOT, load_class_mapping
from src.preprocessing import IMG_SIZE, load_and_preprocess, preprocess_image
from .svm_classifier import STEP_DCT, STEP_SVM

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "trained" / "dct_svm_pipeline.joblib"


@dataclass(frozen=True)
class Prediction:
    """Résultat pour une image."""

    class_index: int
    class_name: str
    scores: dict[str, float]
    probabilities: dict[str, float] | None = None

    def top(self, k: int = 3) -> list[tuple[str, float]]:
        """Les k classes les plus probables, triées (probabilités si disponibles, sinon scores)."""
        values = self.probabilities if self.probabilities is not None else self.scores
        return sorted(values.items(), key=lambda kv: kv[1], reverse=True)[:k]

    def to_dict(self) -> dict:
        """Version sérialisable en JSON (pour une API ou un journal)."""
        return asdict(self)


class VehiclePredictor:
    """Enveloppe le pipeline scikit-learn : prétraitement, prédiction, noms de classes."""

    def __init__(self, pipeline: Pipeline, class_names: Sequence[str], info: dict | None = None):
        svm = pipeline.named_steps.get(STEP_SVM) if hasattr(pipeline, "named_steps") else None
        n_classes = len(svm.classes_) if svm is not None and hasattr(svm, "classes_") else None
        if n_classes is None:
            raise ValueError("Le pipeline n'est pas entraîné (pas d'étape SVM ajustée).")
        if list(svm.classes_) != list(range(n_classes)):
            raise ValueError(f"Classes du SVM inattendues : {list(svm.classes_)} (attendu 0..{n_classes - 1}).")
        if len(class_names) != n_classes:
            raise ValueError(
                f"{len(class_names)} noms de classes pour un modèle à {n_classes} classes : "
                "vérifier la fiche JSON du modèle ou data/metadata/class_mapping.json."
            )
        self.pipeline = pipeline
        self.class_names = list(class_names)
        self.info = info or {}

    # ------------------------------------------------------------------
    # Chargement
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH, class_names: Sequence[str] | None = None) -> "VehiclePredictor":
        """Charge le pipeline (.joblib) et sa fiche (.json, même nom).

        Les noms de classes viennent, dans l'ordre : de `class_names`, de la
        fiche JSON, sinon de `data/metadata/class_mapping.json`.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Modèle introuvable : {path}. Le modèle final est produit par "
                "notebooks/05_model_evaluation.ipynb (models/trained/dct_svm_pipeline.joblib)."
            )
        pipeline = joblib.load(path)
        info_path = path.with_suffix(".json")
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
        if class_names is None:
            if "classes" in info:
                classes = info["classes"]
                class_names = [classes[str(i)] for i in range(len(classes))]
            else:
                class_names = load_class_mapping()
        return cls(pipeline, class_names, info)

    # ------------------------------------------------------------------
    # Prétraitement
    # ------------------------------------------------------------------
    @property
    def image_shape(self) -> tuple[int, int]:
        """(hauteur, largeur) des images vues à l'entraînement."""
        dct = self.pipeline.named_steps.get(STEP_DCT)
        shape = getattr(dct, "image_shape_", None)
        return tuple(shape) if shape is not None else (IMG_SIZE[1], IMG_SIZE[0])

    def prepare(self, image, bgr: bool = False) -> np.ndarray:
        """Ramène une image au format d'entrée du modèle : (H, W, 1), float32 dans [0, 1].

        Entrées acceptées :
        - chemin (str ou Path) vers un fichier image ;
        - image PIL ;
        - tableau numpy uint8 brut, (H, W), (H, W, 1), (H, W, 3) ou (H, W, 4).
          Mettre `bgr=True` pour une image OpenCV (`cv2.imread`, webcam) ;
        - tableau float déjà prétraité, de la taille du modèle, valeurs dans [0, 1].
        """
        h, w = self.image_shape
        size = (w, h)  # PIL attend (largeur, hauteur)
        if isinstance(image, (str, Path)):
            return load_and_preprocess(image, size=size)
        if isinstance(image, Image.Image):
            return preprocess_image(image, size=size)
        if isinstance(image, np.ndarray):
            return self._prepare_array(image, size, bgr)
        raise TypeError(
            f"Type d'image non pris en charge : {type(image).__name__} "
            "(attendu : chemin, image PIL ou tableau numpy)."
        )

    def _prepare_array(self, arr: np.ndarray, size: tuple[int, int], bgr: bool) -> np.ndarray:
        if arr.dtype == np.uint8:
            if arr.ndim == 3 and arr.shape[-1] == 1:
                arr = arr[..., 0]
            if arr.ndim == 3 and arr.shape[-1] in (3, 4):
                arr = arr[..., :3]
                if bgr:
                    arr = arr[..., ::-1]
                return preprocess_image(Image.fromarray(np.ascontiguousarray(arr)), size=size)
            if arr.ndim == 2:
                return preprocess_image(Image.fromarray(np.ascontiguousarray(arr)), size=size)
            raise ValueError(f"Tableau uint8 de forme {arr.shape} : attendu (H, W) ou (H, W, 1/3/4).")

        if np.issubdtype(arr.dtype, np.floating):
            expected = self.image_shape
            if arr.ndim == 2:
                arr = arr[..., None]
            if arr.shape != (*expected, 1):
                raise ValueError(
                    f"Tableau float de forme {arr.shape} : un tableau float doit être déjà prétraité, "
                    f"de forme {expected} ou {(*expected, 1)}. Pour une image brute, passer un tableau "
                    "uint8, une image PIL ou un chemin."
                )
            if arr.size and (np.nanmin(arr) < 0 or np.nanmax(arr) > 1):
                raise ValueError("Tableau float hors de [0, 1] : utiliser src.preprocessing.preprocess_image.")
            return arr.astype(np.float32, copy=False)

        raise ValueError(f"Type de pixels non pris en charge : {arr.dtype} (attendu uint8 ou float).")

    # ------------------------------------------------------------------
    # Prédiction
    # ------------------------------------------------------------------
    def predict(self, image, bgr: bool = False) -> Prediction:
        """Classe une image (voir `prepare` pour les entrées acceptées)."""
        return self.predict_batch([image], bgr=bgr)[0]

    def predict_batch(self, images: Iterable, bgr: bool = False) -> list[Prediction]:
        """Classe plusieurs images en un seul appel au pipeline (plus rapide image par image)."""
        prepared = [self.prepare(img, bgr=bgr) for img in images]
        if not prepared:
            return []
        X = np.stack(prepared)
        indices = self.pipeline.predict(X)
        probas = self._probabilities(X)
        scores = self._decision_scores(X, probas)
        results = []
        for i, idx in enumerate(indices):
            idx = int(idx)
            results.append(
                Prediction(
                    class_index=idx,
                    class_name=self.class_names[idx],
                    scores=self._as_dict(scores[i]),
                    probabilities=None if probas is None else self._as_dict(probas[i]),
                )
            )
        return results

    def _decision_scores(self, X: np.ndarray, probas: np.ndarray | None) -> np.ndarray:
        if not hasattr(self.pipeline, "decision_function"):
            return probas  # estimateur calibré sans decision_function
        scores = np.asarray(self.pipeline.decision_function(X), dtype=float)
        if scores.ndim == 1:  # cas binaire : un seul score, positif pour la classe 1
            scores = np.stack([-scores, scores], axis=1)
        return scores

    def _probabilities(self, X: np.ndarray) -> np.ndarray | None:
        # hasattr suit `available_if` de scikit-learn : faux pour un SVC non calibré.
        if not hasattr(self.pipeline, "predict_proba"):
            return None
        return self.pipeline.predict_proba(X)

    def _as_dict(self, values: np.ndarray) -> dict[str, float]:
        return {name: float(v) for name, v in zip(self.class_names, values)}


def load_predictor(path: str | Path | None = None, class_names: Sequence[str] | None = None) -> VehiclePredictor:
    """Charge le modèle final (par défaut `models/trained/dct_svm_pipeline.joblib`).

    À appeler une seule fois au démarrage de l'application, puis réutiliser l'objet.
    """
    return VehiclePredictor.load(DEFAULT_MODEL_PATH if path is None else path, class_names=class_names)


def predict_image(image, model_path: str | Path | None = None, bgr: bool = False) -> Prediction:
    """Raccourci pour une image isolée (recharge le modèle : éviter dans une boucle)."""
    return load_predictor(model_path).predict(image, bgr=bgr)


# ----------------------------------------------------------------------
# Ligne de commande
# ----------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée de scripts/predict_image.py."""
    parser = argparse.ArgumentParser(description="Classe des images de véhicules avec le pipeline DCT + SVM.")
    parser.add_argument("images", nargs="+", type=Path, help="fichiers image à classer")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="pipeline .joblib")
    parser.add_argument("--json", action="store_true", help="sortie JSON (une ligne par image)")
    args = parser.parse_args(argv)

    predictor = load_predictor(args.model)
    for path, result in zip(args.images, predictor.predict_batch(args.images)):
        if args.json:
            print(json.dumps({"image": str(path), **result.to_dict()}, ensure_ascii=False))
        else:
            top = ", ".join(f"{name} {score:+.2f}" for name, score in result.top(3))
            print(f"{path}: {result.class_name}  ({top})")
    return 0

