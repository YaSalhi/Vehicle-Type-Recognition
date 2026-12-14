"""Fonctions de prétraitement et de contrôle qualité des images.

Dataset : "A Dataset Containing Tiny and Low Quality Images for Vehicle
Classification" (Zenodo 6634554, 4 800 images, 6 classes, 100x100 px).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
IMG_SIZE = (64, 64)  # (largeur, hauteur) ; à décider avec l'équipe


# --------------------------------------------------------------------------
# Contrôle qualité
# --------------------------------------------------------------------------
def is_corrupted(path: str | Path) -> bool:
    """True si l'image ne peut pas être ouverte / décodée."""
    try:
        with Image.open(path) as img:
            img.verify()  # vérifie l'intégrité du fichier
        with Image.open(path) as img:
            img.load()  # force le décodage complet
        return False
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return True


def file_md5(path: str | Path) -> str:
    """Hash MD5 du contenu : détecte les doublons exacts."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def average_hash(path: str | Path, hash_size: int = 8) -> str:
    """Hash perceptuel simple : détecte les quasi-doublons."""
    with Image.open(path) as img:
        small = img.convert("L").resize((hash_size, hash_size), Image.BILINEAR)
    px = np.asarray(small, dtype=np.float32)
    bits = (px > px.mean()).flatten()
    return "".join("1" if b else "0" for b in bits)


# --------------------------------------------------------------------------
# Prétraitement
# --------------------------------------------------------------------------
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