"""Matrice de confusion : calcul, principales confusions et figure (Membre 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix as _sk_confusion_matrix


def compute_confusion(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str],
                      normalize: bool = False) -> pd.DataFrame:
    """Matrice de confusion : lignes = vraie classe, colonnes = classe prédite.

    `normalize=True` divise chaque ligne par son effectif : la diagonale donne
    alors le rappel de chaque classe.
    """
    labels = list(range(len(class_names)))
    cm = _sk_confusion_matrix(y_true, y_pred, labels=labels).astype(float if normalize else int)
    if normalize:
        totals = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, totals, out=np.zeros_like(cm), where=totals > 0)
    return pd.DataFrame(cm, index=pd.Index(class_names, name="vraie"), columns=pd.Index(class_names, name="prédite"))


def top_confusions(cm: pd.DataFrame, k: int = 6) -> pd.DataFrame:
    """Les k erreurs les plus fréquentes (hors diagonale), de la plus fréquente à la moins fréquente."""
    rows = [(t, p, cm.loc[t, p]) for t in cm.index for p in cm.columns if t != p and cm.loc[t, p] > 0]
    df = pd.DataFrame(rows, columns=["vraie", "prédite", "nombre"])
    return df.sort_values("nombre", ascending=False, kind="stable").head(k).reset_index(drop=True)


def plot_confusion(cm_counts: pd.DataFrame, title: str = "", path: Path | str | None = None, ax=None):
    """Matrice en couleurs (proportions par ligne), annotée « nombre (pourcentage) »."""
    import matplotlib.pyplot as plt

    totals = cm_counts.to_numpy().sum(axis=1, keepdims=True)
    pct = np.divide(cm_counts.to_numpy(), totals, out=np.zeros(cm_counts.shape), where=totals > 0)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    names = list(cm_counts.columns)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    for i in range(len(names)):
        for j in range(len(names)):
            n = cm_counts.iat[i, j]
            if n:
                ax.text(j, i, f"{n}\n({pct[i, j]:.0%})", ha="center", va="center", fontsize=8,
                        color="white" if pct[i, j] > 0.5 else "black")
    if title:
        ax.set_title(title)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, label="Proportion de la vraie classe")
    if own:
        ax.figure.tight_layout()
        if path is not None:
            ax.figure.savefig(path, dpi=150)
    return ax
