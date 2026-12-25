"""Logique de l'interface de prédiction sur image (sans dépendance à Streamlit).

L'application (`app.py`) n'appelle que ce module : lecture et contrôle de
l'image fournie, recadrage éventuel sur le véhicule (ROI), prédiction avec le
pipeline enregistré via `src.models.load_predictor`, mise en forme du résultat.
Le prétraitement et la DCT ne sont jamais réimplémentés ici (contrat
d'intégration, §6).

Indicateur d'hésitation : `scores` est la sortie « un contre tous » du SVC.
Quand l'écart entre les deux meilleurs scores est inférieur à
`HESITATION_MARGIN` (= 1), les deux classes ont presque autant de votes. Le
seuil a été choisi sur l'ensemble de validation : 6,7 % des images y sont
signalées, avec 29 % d'erreurs, contre 5,8 % d'erreurs pour les autres. Sur
test, l'indicateur se comporte de même (5,4 % signalées, 23 % contre 6 %
d'erreurs). Ce n'est pas une probabilité.
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from src.models import Prediction, VehiclePredictor, load_predictor
from src.utils.config import IMAGE_EXTENSIONS

HESITATION_MARGIN = 1.0
MIN_ROI_SIZE = 8  # pixels : en dessous, le recadrage n'a plus de sens

#: Libellés en français des classes (chapitre 3, tableau 3.2).
CLASS_LABELS = {
    "bike": "Deux-roues motorisé",
    "car": "Voiture particulière",
    "juggernaut": "Poids lourd articulé",
    "minibus": "Minibus / grand fourgon",
    "pickup": "Pick-up",
    "truck": "Camion porteur léger",
}


class ImageInputError(ValueError):
    """Image refusée : message destiné à l'utilisateur."""


@dataclass(frozen=True)
class ImageResult:
    """Résultat d'une prédiction sur une image (ou sur sa ROI)."""

    prediction: Prediction
    roi: tuple[int, int, int, int] | None
    image_size: tuple[int, int]
    model_input: np.ndarray          # image vue par le modèle : (H, W), [0, 1]
    elapsed_ms: float
    top_k: int = 3

    @property
    def class_name(self) -> str:
        return self.prediction.class_name

    @property
    def label(self) -> str:
        return CLASS_LABELS.get(self.class_name, self.class_name)

    @property
    def ranking(self) -> list[tuple[str, float]]:
        return self.prediction.top(self.top_k)

    @property
    def margin(self) -> float:
        """Écart entre le meilleur et le deuxième score."""
        best = self.prediction.top(2)
        return best[0][1] - best[1][1] if len(best) > 1 else float("inf")

    @property
    def hesitant(self) -> bool:
        return self.margin < HESITATION_MARGIN

    def to_dict(self) -> dict:
        return {
            "classe": self.class_name,
            "libelle": self.label,
            "scores": self.prediction.scores,
            "ecart_deux_premiers": round(self.margin, 3),
            "hesitant": self.hesitant,
            "roi": self.roi,
            "taille_image": self.image_size,
            "temps_ms": round(self.elapsed_ms, 2),
        }


# ----------------------------------------------------------------------
# Lecture de l'image
# ----------------------------------------------------------------------
def read_image(source, max_bytes: int | None = None, filename: str | None = None) -> Image.Image:
    """Ouvre une image fournie par l'utilisateur et la ramène en RGB ou en gris.

    `source` : octets, chemin, ou objet fichier (par exemple le fichier
    téléversé de Streamlit). Les erreurs sont converties en `ImageInputError`
    avec un message compréhensible.
    """
    name = filename or getattr(source, "name", None) or (str(source) if isinstance(source, (str, Path)) else None)
    if name and Path(name).suffix and Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
        raise ImageInputError(
            f"Format « {Path(name).suffix} » non pris en charge. Formats acceptés : {', '.join(IMAGE_EXTENSIONS)}."
        )

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ImageInputError(f"Fichier introuvable : {path}")
        data = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif hasattr(source, "read"):
        data = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
    else:
        raise ImageInputError(f"Source d'image non prise en charge : {type(source).__name__}")

    if not data:
        raise ImageInputError("Le fichier est vide.")
    if max_bytes is not None and len(data) > max_bytes:
        raise ImageInputError(f"Image trop volumineuse ({len(data) / 1e6:.1f} Mo, maximum {max_bytes / 1e6:.0f} Mo).")

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)  # photos de téléphone : respecter l'orientation
    except Image.DecompressionBombError as e:  # protection de Pillow contre les images démesurées
        raise ImageInputError("Image trop grande (nombre de pixels excessif).") from e
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise ImageInputError("Le fichier n'est pas une image lisible.") from e

    if img.mode not in ("RGB", "L"):
        img = img.convert("RGBA").convert("RGB") if "A" in img.getbands() or img.mode == "P" else img.convert("RGB")
    if min(img.size) < MIN_ROI_SIZE:
        raise ImageInputError(f"Image trop petite ({img.size[0]} × {img.size[1]} px).")
    return img


# ----------------------------------------------------------------------
# Région d'intérêt (ROI)
# ----------------------------------------------------------------------
def roi_from_fractions(size: tuple[int, int], left: float, top: float, right: float, bottom: float) -> tuple[int, int, int, int]:
    """Convertit une ROI exprimée en fractions de l'image (0 à 1) en pixels (gauche, haut, droite, bas)."""
    for v in (left, top, right, bottom):
        if not 0.0 <= v <= 1.0:
            raise ImageInputError("Les bornes de la zone doivent être comprises entre 0 et 100 %.")
    w, h = size
    box = (round(left * w), round(top * h), round(right * w), round(bottom * h))
    return validate_roi(size, box)


def validate_roi(size: tuple[int, int], box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Vérifie qu'une ROI (gauche, haut, droite, bas) est dans l'image et assez grande."""
    w, h = size
    left, top, right, bottom = (int(v) for v in box)
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ImageInputError(f"Zone ({left}, {top}, {right}, {bottom}) hors de l'image ({w} × {h} px).")
    if right - left < MIN_ROI_SIZE or bottom - top < MIN_ROI_SIZE:
        raise ImageInputError(f"Zone trop petite : au moins {MIN_ROI_SIZE} × {MIN_ROI_SIZE} px.")
    return left, top, right, bottom


def crop_roi(image: Image.Image, box: tuple[int, int, int, int] | None) -> Image.Image:
    """Recadre l'image sur la ROI (ou la renvoie telle quelle si `box` vaut None)."""
    if box is None:
        return image
    return image.crop(validate_roi(image.size, box))


def draw_roi(image: Image.Image, box: tuple[int, int, int, int] | None, color=(230, 57, 70)) -> Image.Image:
    """Copie de l'image avec la ROI encadrée (pour l'affichage)."""
    out = image.convert("RGB").copy()
    if box is not None:
        width = max(2, round(min(out.size) / 100))
        ImageDraw.Draw(out).rectangle(box, outline=color, width=width)
    return out


# ----------------------------------------------------------------------
# Prédiction
# ----------------------------------------------------------------------
@lru_cache(maxsize=4)
def _cached_predictor(path: str, mtime: float) -> VehiclePredictor:
    return load_predictor(path)


def get_predictor(model_path: str | Path) -> VehiclePredictor:
    """Charge le modèle une seule fois (rechargé seulement si le fichier change)."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Modèle introuvable : {path}. Il est produit par notebooks/05_model_evaluation.ipynb."
        )
    return _cached_predictor(str(path.resolve()), path.stat().st_mtime)


def classify_image(image: Image.Image, predictor: VehiclePredictor,
                   roi: tuple[int, int, int, int] | None = None, top_k: int = 3) -> ImageResult:
    """Recadre (si demandé), prétraite et classe une image."""
    region = crop_roi(image, roi)
    t0 = time.perf_counter()
    model_input = predictor.prepare(region)
    prediction = predictor.predict(model_input)
    elapsed = (time.perf_counter() - t0) * 1000
    return ImageResult(
        prediction=prediction,
        roi=None if roi is None else validate_roi(image.size, roi),
        image_size=image.size,
        model_input=model_input[..., 0],
        elapsed_ms=elapsed,
        top_k=max(1, min(top_k, len(predictor.class_names))),
    )


def scores_table(result: ImageResult):
    """Tableau des scores (toutes les classes, du plus élevé au plus faible) pour l'affichage."""
    import pandas as pd

    rows = sorted(result.prediction.scores.items(), key=lambda kv: kv[1], reverse=True)
    return pd.DataFrame(
        [{"rang": i + 1, "classe": c, "libellé": CLASS_LABELS.get(c, c), "score": round(s, 3)} for i, (c, s) in enumerate(rows)]
    )


def model_view(result: ImageResult, scale: int = 4) -> Image.Image:
    """Image 64 × 64 vue par le modèle, agrandie sans lissage pour l'affichage."""
    arr = np.clip(result.model_input * 255, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)
