"""Chargeur de données réutilisable pour tout le projet.

Le dataset décompressé est organisé en un dossier par classe
(data/raw/Dataset_Vehicles/<bike|car|juggernaut|minibus|pickup|truck>/xxx.jpg).
La classe = nom du dossier parent de l'image.

Utilisation rapide (depuis la racine du projet) :
    from src.data import get_data
    data = get_data("data/raw/Dataset_Vehicles")
    X_train, y_train = data["train"]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.data_cleaner import clean_dataset
from src.data.data_splitter import SEED, load_splits, save_splits, split_dataset
from src.preprocessing import IMG_EXTS, IMG_SIZE, load_and_preprocess

# Chemins absolus : valables quel que soit le dossier courant (racine, notebooks/…).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_CSV = PROJECT_ROOT / "data" / "metadata" / "dataset_split.csv"
CLASS_MAPPING_JSON = PROJECT_ROOT / "data" / "metadata" / "class_mapping.json"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
# Nom du split dans dataset_split.csv -> dossier dans data/processed/
PROCESSED_DIRS = {"train": "train", "val": "validation", "test": "test"}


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


# --------------------------------------------------------------------------
# Correspondance indice <-> nom de classe
# --------------------------------------------------------------------------
def load_class_mapping(path: str | Path = CLASS_MAPPING_JSON) -> list[str]:
    """Renvoie les noms de classes, rangés par indice (class_names[i] = nom)."""
    with open(path, encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    ids = sorted(int(i) for i in classes)
    if ids != list(range(len(ids))):
        raise ValueError(f"Indices de classes non contigus dans {path} : {ids}")
    return [classes[str(i)] for i in ids]


def save_class_mapping(class_names: list[str], path: str | Path = CLASS_MAPPING_JSON) -> None:
    """Écrit {"classes": {"0": nom0, "1": nom1, ...}}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"classes": {str(i): c for i, c in enumerate(class_names)}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(content, f, ensure_ascii=False, indent=2)
        f.write("\n")


# --------------------------------------------------------------------------
# Chargement des tableaux
# --------------------------------------------------------------------------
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
    splits_csv: str | Path | None = SPLITS_CSV,
    class_mapping_json: str | Path | None = CLASS_MAPPING_JSON,
) -> dict:
    """Point d'entrée pour les autres membres de l'équipe.

    Retourne un dict :
        {"train": (X, y), "val": (X, y), "test": (X, y),
         "class_names": [...], "report": {...}}
    Le split est sauvegardé dans `splits_csv` et l'ordre des classes dans
    `class_mapping_json`, pour être identiques pour tous. S'ils existent
    déjà, ils sont relus tels quels.
    """
    root = Path(root)
    splits_csv = Path(splits_csv) if splits_csv else None
    class_mapping_json = Path(class_mapping_json) if class_mapping_json else None

    if splits_csv and splits_csv.exists():
        df = load_splits(splits_csv, root)
        report = {"info": f"split rechargé depuis {splits_csv}"}
    else:
        df, report = clean_dataset(list_images(root))
        df = split_dataset(df, val_size, test_size, seed)
        if splits_csv:
            save_splits(df, root, splits_csv)

    if class_mapping_json and class_mapping_json.exists():
        class_names = load_class_mapping(class_mapping_json)
        unknown = sorted(set(df["label"]) - set(class_names))
        if unknown:
            raise ValueError(f"Classes absentes de {class_mapping_json} : {unknown}")
    else:
        class_names = sorted(df["label"].unique())
        if class_mapping_json:
            save_class_mapping(class_names, class_mapping_json)

    out = {"class_names": class_names, "report": report}
    for name in ("train", "val", "test"):
        out[name] = load_arrays(
            df[df["split"] == name], class_names, size, grayscale, do_normalize
        )
    return out


# --------------------------------------------------------------------------
# Données prétraitées sauvegardées (data/processed/<train|validation|test>/)
# --------------------------------------------------------------------------
def _processed_file(split: str, processed_root: str | Path) -> Path:
    alias = {"validation": "val"}
    split = alias.get(split, split)
    if split not in PROCESSED_DIRS:
        raise ValueError(f"split inconnu : {split!r} (train, val/validation ou test)")
    return Path(processed_root) / PROCESSED_DIRS[split] / "arrays.npz"


def save_processed(
    split: str,
    X: np.ndarray,
    y: np.ndarray,
    paths: list[str],
    class_names: list[str],
    processed_root: str | Path = PROCESSED_ROOT,
) -> Path:
    """Écrit X, y, chemins (relatifs au dataset) et noms de classes en .npz."""
    out = _processed_file(split, processed_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, X=X, y=y, paths=np.array(paths, dtype=str), class_names=np.array(class_names, dtype=str)
    )
    return out


def save_processed_images(
    split: str,
    X: np.ndarray,
    paths: list[str],
    processed_root: str | Path = PROCESSED_ROOT,
) -> Path:
    """Écrit chaque image prétraitée en PNG : <split>/<classe>/<nom>.png."""
    out_dir = _processed_file(split, processed_root).parent
    for x, rel in zip(X, paths):
        out = out_dir / Path(rel).with_suffix(".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.rint(x[..., 0] * 255).astype(np.uint8)).save(out)
    return out_dir


def load_processed(
    split: str,
    processed_root: str | Path = PROCESSED_ROOT,
    class_mapping_json: str | Path = CLASS_MAPPING_JSON,
) -> tuple[np.ndarray, np.ndarray]:
    """Charge (X, y) d'un split déjà prétraité : rapide, sans relire les images.

    split : "train", "val" (ou "validation") ou "test".
    Mêmes tableaux que get_data(...)[split]. Les fichiers sont créés par
    `python scripts/prepare_dataset.py --export`.
    """
    path = _processed_file(split, processed_root)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable : lancer `python scripts/prepare_dataset.py --export`"
        )
    with np.load(path) as data:
        X, y, saved_classes = data["X"], data["y"], data["class_names"].tolist()
    expected = load_class_mapping(class_mapping_json)
    if saved_classes != expected:
        raise ValueError(
            f"{path} a été exporté avec les classes {saved_classes}, "
            f"différentes de {class_mapping_json} ({expected}) : relancer l'export"
        )
    return X, y
