"""Contrôle qualité : images illisibles, doublons exacts et quasi-doublons."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError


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


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Retire les images corrompues et les doublons exacts.

    À faire AVANT le split, sinon une même image peut se retrouver à la
    fois en train et en test (fuite de données).
    """
    report = {"total": len(df)}

    corrupted = df["path"].map(is_corrupted)
    report["corrompues"] = int(corrupted.sum())
    df = df[~corrupted].copy()

    df["md5"] = df["path"].map(file_md5)
    dup = df.duplicated(subset="md5", keep="first")
    report["doublons_exacts"] = int(dup.sum())

    # Même contenu rangé dans des classes différentes = étiquette suspecte
    conflict = df.groupby("md5")["label"].nunique()
    report["md5_avec_labels_differents"] = int((conflict > 1).sum())

    df = df[~dup].drop(columns="md5").reset_index(drop=True)
    report["restantes"] = len(df)
    return df, report
