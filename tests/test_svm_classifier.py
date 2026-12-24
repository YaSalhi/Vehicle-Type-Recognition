"""Tests du pipeline DCT + SVM (src/models/svm_classifier.py et model_trainer.py)."""

import json

import joblib
import numpy as np
import pytest
from sklearn.svm import SVC

from src.data import PROCESSED_ROOT, load_processed
from src.features import DCTExtractor
from src.models import (
    build_pipeline,
    build_svm,
    describe_pipeline,
    evaluate,
    run_experiments,
    save_pipeline,
    train_pipeline,
)

RNG = np.random.default_rng(0)


def toy_data(n_per_class=15, n_classes=3, size=64):
    """Classes séparables : chaque classe a une bande claire à une position différente."""
    X, y = [], []
    for k in range(n_classes):
        imgs = RNG.random((n_per_class, size, size, 1), dtype=np.float32) * 0.2
        imgs[:, k * 16:(k + 1) * 16, :, :] += 0.7
        X.append(imgs)
        y += [k] * n_per_class
    return np.concatenate(X), np.array(y)


def test_etapes_dans_l_ordre_du_contrat():
    pipe = build_pipeline()
    assert list(pipe.named_steps) == ["dct", "scaler", "svm"]
    assert isinstance(pipe.named_steps["dct"], DCTExtractor)
    assert isinstance(pipe.named_steps["svm"], SVC)


def test_parametres_transmis():
    pipe = build_pipeline(method="block", n_coeffs=6, kernel="poly", C=3.0, degree=2)
    assert pipe.get_params()["dct__method"] == "block"
    assert pipe.get_params()["dct__n_coeffs"] == 6
    assert pipe.get_params()["svm__kernel"] == "poly"
    assert pipe.get_params()["svm__C"] == 3.0
    assert pipe.get_params()["svm__degree"] == 2


def test_sans_standardisation():
    pipe = build_pipeline(standardize=False)
    assert pipe.named_steps["scaler"] == "passthrough"
    assert describe_pipeline(pipe)["standardize"] is False


@pytest.mark.parametrize("kwargs", [{"kernel": "ondelette"}, {"C": 0}, {"C": -1}])
def test_svm_parametres_invalides(kwargs):
    with pytest.raises(ValueError):
        build_svm(**kwargs)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly"])
def test_entrainement_et_prediction(kernel):
    X, y = toy_data()
    pipe, fit_time = train_pipeline(X, y, n_coeffs=32, kernel=kernel)
    pred = pipe.predict(X)
    assert pred.shape == y.shape
    assert set(pred) <= set(y)
    assert evaluate(pipe, X, y)["accuracy"] == 1.0
    assert fit_time >= 0


def test_deterministe():
    X, y = toy_data()
    p1, _ = train_pipeline(X, y, n_coeffs=32)
    p2, _ = train_pipeline(X, y, n_coeffs=32)
    assert np.array_equal(p1.decision_function(X), p2.decision_function(X))


def test_accepte_une_image_seule_apres_preprocess():
    X, y = toy_data()
    pipe, _ = train_pipeline(X, y, n_coeffs=32)
    assert pipe.predict(X[:1]).shape == (1,)


def test_describe_pipeline_apres_fit():
    X, y = toy_data()
    pipe, _ = train_pipeline(X, y, method="block", n_coeffs=3)
    info = describe_pipeline(pipe)
    assert info["dct_method"] == "block" and info["n_features"] == 64 * 3
    assert info["kernel"] == "rbf"


def test_run_experiments(tmp_path):
    X, y = toy_data()
    configs = [{"n_coeffs": 16}, {"n_coeffs": 32, "kernel": "linear"}]
    df = run_experiments(configs, (X, y), (X, y), name="test", log_dir=tmp_path)
    assert len(df) == 2
    for col in ("dct_method", "n_coeffs", "kernel", "C", "train_accuracy", "val_accuracy", "val_f1_macro"):
        assert col in df.columns
    lines = (tmp_path / "experiments.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["kernel"] == "linear"


def test_run_experiments_sans_journal(tmp_path):
    X, y = toy_data()
    run_experiments([{"n_coeffs": 16}], (X, y), (X, y), log_dir=None)
    assert not any(tmp_path.iterdir())


def test_sauvegarde_et_rechargement(tmp_path):
    X, y = toy_data()
    pipe, _ = train_pipeline(X, y, n_coeffs=32)
    path = save_pipeline(pipe, tmp_path / "m.joblib", ["a", "b", "c"], extra={"val_accuracy": 1.0})
    restored = joblib.load(path)
    assert np.array_equal(restored.predict(X), pipe.predict(X))
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert info["classes"] == {"0": "a", "1": "b", "2": "c"}
    assert info["pipeline"]["n_coeffs"] == 32
    assert info["val_accuracy"] == 1.0


@pytest.mark.skipif(
    not (PROCESSED_ROOT / "train" / "arrays.npz").exists(),
    reason="data/processed absent : lancer python scripts/prepare_dataset.py --export",
)
def test_donnees_reelles_configuration_par_defaut():
    train, val = load_processed("train"), load_processed("val")
    df = run_experiments([{}], train, val, log_dir=None)
    # Repère : environ 86 % mesuré le 24/12/2026 (D003) ; le hasard donne 17 %.
    assert df.loc[0, "val_accuracy"] > 0.80


def test_grid_search_sur_train():
    from src.models import grid_search

    X, y = toy_data(n_per_class=10)
    grid = {"dct__n_coeffs": [16, 32], "svm__C": [1.0, 10.0]}
    res = grid_search(grid, X, y, n_splits=3, n_jobs=1)
    assert len(res) == 4
    assert {"n_coeffs", "C", "cv_accuracy", "cv_std", "cv_sem", "train_accuracy"} <= set(res.columns)
    assert res["cv_accuracy"].is_monotonic_decreasing
    # reproductible (plis fixés par la graine)
    res2 = grid_search(grid, X, y, n_splits=3, n_jobs=1)
    assert res["cv_accuracy"].tolist() == res2["cv_accuracy"].tolist()


def test_configuration_retenue_valide():
    from src.models import RETAINED_CONFIG

    pipe = build_pipeline(**RETAINED_CONFIG)
    info = describe_pipeline(pipe)
    assert (info["dct_method"], info["n_coeffs"], info["kernel"]) == ("global", 64, "rbf")
    X, y = toy_data()
    assert pipe.fit(X, y).predict(X).shape == y.shape
