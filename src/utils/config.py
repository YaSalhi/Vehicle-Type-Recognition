"""Paramètres de l'application (interface image, vidéo et webcam).

Les valeurs par défaut conviennent à la démonstration. Chacune peut être
remplacée par une variable d'environnement, sans modifier le code :

| Paramètre | Variable d'environnement | Défaut |
|---|---|---|
| `model_path` | `VTR_MODEL_PATH` | `models/trained/dct_svm_pipeline.joblib` |
| `max_upload_mb` | `VTR_MAX_UPLOAD_MB` | 10 |
| `top_k` | `VTR_TOP_K` | 3 |
| `video_frame_step` | `VTR_VIDEO_FRAME_STEP` | 5 |
| `video_max_frames` | `VTR_VIDEO_MAX_FRAMES` | 300 |
| `smoothing_window` | `VTR_SMOOTHING_WINDOW` | 5 |
| `camera_index` | `VTR_CAMERA_INDEX` | 0 |

Les paramètres du modèle (taille d'image, coefficients DCT, SVM) ne sont pas
ici : ils sont lus dans le modèle enregistré et sa fiche JSON, pour qu'ils ne
puissent pas diverger de ceux de l'entraînement.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from src.utils.paths import FINAL_MODEL_PATH

#: Extensions acceptées par l'interface (lecture assurée par Pillow).
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
#: Extensions vidéo acceptées (lecture assurée par OpenCV).
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


@dataclass(frozen=True)
class AppConfig:
    """Paramètres de l'application ; voir la docstring du module."""

    model_path: Path = FINAL_MODEL_PATH
    max_upload_mb: float = 10.0
    top_k: int = 3
    video_frame_step: int = 5
    video_max_frames: int = 300
    smoothing_window: int = 5
    camera_index: int = 0
    image_extensions: tuple[str, ...] = field(default=IMAGE_EXTENSIONS)
    video_extensions: tuple[str, ...] = field(default=VIDEO_EXTENSIONS)
    title: str = "Reconnaissance du type de véhicule — DCT + SVM"

    def __post_init__(self):
        for name in ("top_k", "video_frame_step", "video_max_frames", "smoothing_window"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} doit être ≥ 1 (reçu : {getattr(self, name)})")
        if self.max_upload_mb <= 0:
            raise ValueError("max_upload_mb doit être > 0")
        if self.camera_index < 0:
            raise ValueError("camera_index doit être ≥ 0")

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


_ENV = {
    "model_path": ("VTR_MODEL_PATH", Path),
    "max_upload_mb": ("VTR_MAX_UPLOAD_MB", float),
    "top_k": ("VTR_TOP_K", int),
    "video_frame_step": ("VTR_VIDEO_FRAME_STEP", int),
    "video_max_frames": ("VTR_VIDEO_MAX_FRAMES", int),
    "smoothing_window": ("VTR_SMOOTHING_WINDOW", int),
    "camera_index": ("VTR_CAMERA_INDEX", int),
}


def load_config(environ: dict | None = None, **overrides) -> AppConfig:
    """Configuration par défaut, modifiée par les variables d'environnement puis par `overrides`."""
    environ = os.environ if environ is None else environ
    values = {}
    for name, (var, cast) in _ENV.items():
        if environ.get(var, "").strip():
            try:
                values[name] = cast(environ[var].strip())
            except ValueError as e:
                raise ValueError(f"Valeur invalide pour {var} : {environ[var]!r}") from e
    return replace(AppConfig(), **values, **overrides)
