"""Chargeur de données réutilisable pour tout le projet.

Hypothèse : le dataset décompressé est organisé en un dossier par classe
(ex. data/raw/<Bike|Car|Juggernaut|Minibus|Pickup|Truck>/xxx.jpg).
La classe = nom du dossier parent de l'image. Vérifier après téléchargement
et adapter `list_images` si la structure est différente.

Utilisation rapide :
    from src.data_loader import get_data
    data = get_data("data/raw")
    X_train, y_train = data["train"]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    IMG_EXTS,
    IMG_SIZE,
    file_md5,
    is_corrupted,
    load_and_preprocess,
)

SEED = 42


def list_images(root: str | Path) -> pd.DataFrame:
    """Parcourt le dossier et renvoie un DataFrame (path, label)."""
    root = Path(root)
    rows = [
        {"path": str(p), "label": p.parent.name}
        for p in sorted(root.rglob("*"))
        if p.suffix.lower() in IMG_EXTS
    ]
    if not rows:
        raise FileNotFoundError(f"Aucune image trouvée dans {root}")
    return pd.DataFrame(rows)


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


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Tableau : nombre d'images et pourcentage par classe."""
    counts = df["label"].value_counts().sort_index()
    return pd.DataFrame({"images": counts, "%": (100 * counts / len(df)).round(2)})


def split_dataset(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = SEED,
) -> pd.DataFrame:
    """Split stratifié train / val / test. Ajoute une colonne 'split'."""
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=train_val["label"], random_state=seed
    )
    out = pd.concat(
        [
            train.assign(split="train"),
            val.assign(split="val"),
            test.assign(split="test"),
        ]
    )
    return out.sort_index().reset_index(drop=True)


def load_arrays(
    df: pd.DataFrame,
    class_names: list[str],
    size: tuple[int, int] = IMG_SIZE,
    grayscale: bool = True,
    do_normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Charge et prétraite les images de df -> (X, y)."""
    label_to_idx = {c: i for i, c in enumerate(class_names)}
    X = np.stack(
        [
            load_and_preprocess(
                p, size=size, grayscale=grayscale, do_normalize=do_normalize
            )
            for p in df["path"]
        ]
    )
    y = df["label"].map(label_to_idx).to_numpy(dtype=np.int64)
    return X, y


def get_data(
    root: str | Path,
    size: tuple[int, int] = IMG_SIZE,
    grayscale: bool = True,
    do_normalize: bool = True,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = SEED,
    splits_csv: str | Path | None = "data/splits.csv",
) -> dict:
    """Point d'entrée pour les autres membres de l'équipe.

    Retourne un dict :
        {"train": (X, y), "val": (X, y), "test": (X, y),
         "class_names": [...], "report": {...}}
    Le split est sauvegardé dans `splits_csv` pour être identique pour tous.
    """
    root = Path(root)
    splits_csv = Path(splits_csv) if splits_csv else None

    if splits_csv and splits_csv.exists():
        # Le CSV contient des chemins relatifs à `root` : il fonctionne donc
        # quel que soit le dossier d'où l'on lance le code.
        df = pd.read_csv(splits_csv)
        df["path"] = df["path"].map(lambda p: str(root / p))
        report = {"info": f"split rechargé depuis {splits_csv}"}
    else:
        df = list_images(root)
        df, report = clean_dataset(df)
        df = split_dataset(df, val_size, test_size, seed)
        if splits_csv:
            splits_csv.parent.mkdir(parents=True, exist_ok=True)
            rel = df["path"].map(lambda p: Path(p).relative_to(root).as_posix())
            df.assign(path=rel).to_csv(splits_csv, index=False)

    class_names = sorted(df["label"].unique())
    out = {"class_names": class_names, "report": report}
    for name in ("train", "val", "test"):
        out[name] = load_arrays(
            df[df["split"] == name], class_names, size, grayscale, do_normalize
        )
    return out
