"""Prétraitement commun des images (entraînement ET prédiction).

Dataset : "A Dataset Containing Tiny and Low Quality Images for Vehicle
Classification" (Zenodo 6634554, 4 800 images, 6 classes, 100x100 px).

Toute image, quelle que soit son origine (dataset, application, vidéo),
doit passer par `preprocess_image` ou `load_and_preprocess` : le
redimensionnement PIL bilinéaire ne donne pas les mêmes pixels qu'OpenCV.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
IMG_SIZE = (64, 64)  # (largeur, hauteur) ; à décider avec l'équipe


def to_grayscale(img: Image.Image) -> Image.Image:
    return img.convert("L")


def resize(img: Image.Image, size: tuple[int, int] = IMG_SIZE) -> Image.Image:
    return img.resize(size, Image.BILINEAR)


def normalize(arr: np.ndarray) -> np.ndarray:
    """Ramène les pixels de [0, 255] vers [0, 1] (float32)."""
    return arr.astype(np.float32) / 255.0


def preprocess_image(
    img: Image.Image,
    size: tuple[int, int] = IMG_SIZE,
    grayscale: bool = True,
    do_normalize: bool = True,
) -> np.ndarray:
    """Pipeline complet. Sortie : tableau (H, W, C), C = 1 si niveaux de gris."""
    img = to_grayscale(img) if grayscale else img.convert("RGB")
    if img.size != size:
        img = resize(img, size)
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = arr[..., None]
    return normalize(arr) if do_normalize else arr.astype(np.uint8)


def load_and_preprocess(path: str | Path, **kwargs) -> np.ndarray:
    with Image.open(path) as img:
        img.load()
        return preprocess_image(img, **kwargs)
