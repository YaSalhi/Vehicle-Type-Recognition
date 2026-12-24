"""Métriques de classification (Membre 2)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def wilson_interval(n_correct: int, n_total: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance de Wilson (95 % par défaut) pour une proportion.

    Indique la précision qu'on peut attendre sur d'autres images de même
    origine : avec 720 images de test, l'incertitude est d'environ ± 2 points.
    """
    if n_total <= 0:
        raise ValueError("n_total doit être > 0.")
    if not 0 <= n_correct <= n_total:
        raise ValueError("n_correct doit être compris entre 0 et n_total.")
    p = n_correct / n_total
    denom = 1 + z ** 2 / n_total
    centre = (p + z ** 2 / (2 * n_total)) / denom
    half = z * math.sqrt(p * (1 - p) / n_total + z ** 2 / (4 * n_total ** 2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Métriques globales : précision (accuracy) avec IC 95 %, précision équilibrée, P/R/F1 macro."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true et y_pred doivent être non vides et de même forme.")
    n_correct = int((y_true == y_pred).sum())
    low, high = wilson_interval(n_correct, y_true.size)
    return {
        "n": int(y_true.size),
        "n_correct": n_correct,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_ic95_bas": low,
        "accuracy_ic95_haut": high,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> pd.DataFrame:
    """Précision (precision), rappel, F1 et effectif pour chaque classe, dans l'ordre des indices."""
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return pd.DataFrame({"classe": class_names, "precision": p, "rappel": r, "f1": f, "effectif": s})
