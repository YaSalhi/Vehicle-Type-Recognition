"""Découpage train / val / test reproductible et sa sauvegarde en CSV."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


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


def save_splits(df: pd.DataFrame, root: str | Path, csv_path: str | Path) -> None:
    """Écrit le split avec des chemins relatifs à `root` (format posix).

    Le CSV fonctionne ainsi quel que soit le dossier d'où l'on lance le code.
    """
    root, csv_path = Path(root), Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rel = df["path"].map(lambda p: Path(p).relative_to(root).as_posix())
    df.assign(path=rel).to_csv(csv_path, index=False)


def load_splits(csv_path: str | Path, root: str | Path) -> pd.DataFrame:
    """Relit un split sauvegardé et préfixe les chemins par `root`."""
    root = Path(root)
    df = pd.read_csv(csv_path)
    df["path"] = df["path"].map(lambda p: str(root / p))
    return df
