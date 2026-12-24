"""Tests des métriques et de la matrice de confusion (src/evaluation/)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from src.evaluation import (
    classification_metrics,
    compute_confusion,
    per_class_metrics,
    plot_confusion,
    top_confusions,
    wilson_interval,
)

CLASSES = ["a", "b", "c"]
Y_TRUE = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2])
Y_PRED = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])  # 7 bonnes réponses sur 10


def test_metriques_globales():
    m = classification_metrics(Y_TRUE, Y_PRED)
    assert m["n"] == 10 and m["n_correct"] == 7
    assert m["accuracy"] == pytest.approx(0.7)
    # rappels : a 3/4, b 2/4, c 2/2 → précision équilibrée = moyenne
    assert m["balanced_accuracy"] == pytest.approx((0.75 + 0.5 + 1.0) / 3)
    assert m["accuracy_ic95_bas"] < 0.7 < m["accuracy_ic95_haut"]


def test_metriques_entrees_invalides():
    with pytest.raises(ValueError):
        classification_metrics(Y_TRUE, Y_PRED[:-1])
    with pytest.raises(ValueError):
        classification_metrics(np.array([]), np.array([]))


def test_intervalle_de_wilson():
    low, high = wilson_interval(667, 720)  # 92,6 %
    assert 0.90 < low < 0.926 < high < 0.95
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_metriques_par_classe():
    df = per_class_metrics(Y_TRUE, Y_PRED, CLASSES)
    assert df["classe"].tolist() == CLASSES
    assert df["rappel"].tolist() == pytest.approx([0.75, 0.5, 1.0])
    assert df["precision"].tolist() == pytest.approx([1.0, 2 / 3, 0.5])
    assert df["effectif"].tolist() == [4, 4, 2]


def test_matrice_de_confusion():
    cm = compute_confusion(Y_TRUE, Y_PRED, CLASSES)
    assert cm.loc["a", "a"] == 3 and cm.loc["a", "b"] == 1 and cm.loc["b", "c"] == 2
    assert cm.to_numpy().sum() == 10
    cmn = compute_confusion(Y_TRUE, Y_PRED, CLASSES, normalize=True)
    assert np.allclose(cmn.sum(axis=1), 1.0)
    assert cmn.loc["b", "b"] == pytest.approx(0.5)


def test_classe_absente_conserve_la_taille():
    cm = compute_confusion(np.array([0, 0]), np.array([0, 1]), CLASSES, normalize=True)
    assert cm.shape == (3, 3) and cm.loc["c"].sum() == 0


def test_principales_confusions():
    top = top_confusions(compute_confusion(Y_TRUE, Y_PRED, CLASSES))
    assert top.iloc[0].tolist() == ["b", "c", 2]
    assert len(top) == 2


def test_figure(tmp_path):
    path = tmp_path / "cm.png"
    plot_confusion(compute_confusion(Y_TRUE, Y_PRED, CLASSES), "test", path)
    assert path.stat().st_size > 0
