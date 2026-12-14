"""Analyse descriptive du dataset."""
from __future__ import annotations

import pandas as pd


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Tableau : nombre d'images et pourcentage par classe."""
    counts = df["label"].value_counts().sort_index()
    return pd.DataFrame({"images": counts, "%": (100 * counts / len(df)).round(2)})
