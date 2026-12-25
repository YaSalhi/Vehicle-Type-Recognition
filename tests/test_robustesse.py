"""Tests de scripts/evaluate_robustness.py : perturbations et résultats publiés."""

import importlib.util

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.utils import METRICS_DIR, PREDICTIONS_DIR, PROJECT_ROOT

spec = importlib.util.spec_from_file_location("evaluate_robustness", PROJECT_ROOT / "scripts" / "evaluate_robustness.py")
rob = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rob)


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    arr = np.full((100, 100, 3), 120, np.uint8)
    arr[30:70, 20:80] = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def test_perturbations_gardent_la_taille(image):
    for _, name, fn in rob.perturbations(np.random.default_rng(1)):
        out = fn(image)
        assert out.size == image.size and out.mode == "RGB", name


def test_decalage_deplace_le_contenu(image):
    out = np.asarray(rob.shift(image, 0.10, 0.0))
    np.testing.assert_array_equal(out[:, 10:], np.asarray(image)[:, :90])


def test_zoom_et_rotation_sans_bande_noire(image):
    for out in (rob.zoom(image, 0.8), rob.rotate(image, 15)):
        arr = np.asarray(out)
        assert arr[0, 0].min() > 50 and arr[-1, -1].min() > 50  # coins de la couleur du bord (120), pas noirs


def test_resultats_publies_coherents():
    path = METRICS_DIR / "robustesse_test.csv"
    if not path.is_file():
        pytest.skip("résultats de robustesse absents")
    df = pd.read_csv(path)
    ref = df[df["perturbation"] == "aucune"].iloc[0]
    preds = pd.read_csv(PREDICTIONS_DIR / "predictions_test.csv")
    assert ref["n"] == len(preds) and ref["n_correct"] == preds["correct"].sum()  # même modèle, mêmes images
    assert (df["ic95_bas"] <= df["precision"]).all() and (df["precision"] <= df["ic95_haut"]).all()
