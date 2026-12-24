"""Tests de l'extracteur DCT (src/features/dct_extractor.py)."""

import pickle

import numpy as np
import pytest
from scipy.fft import idctn
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import PROCESSED_ROOT, load_processed
from src.features import (
    DCTExtractor,
    dct2,
    extract_batch,
    extract_features,
    n_features,
    zigzag_indices,
)
from src.preprocessing import preprocess_image

RNG = np.random.default_rng(0)


def images(n=5, size=64):
    """Lot d'images au format du contrat : (N, H, W, 1), float32 dans [0, 1]."""
    return RNG.random((n, size, size, 1), dtype=np.float32)


# --- Ordre zigzag ------------------------------------------------------------

def test_zigzag_suit_l_ordre_jpeg():
    rows, cols = zigzag_indices(8, 8)
    attendu = [(0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0)]
    assert list(zip(rows[:10], cols[:10])) == attendu
    assert (rows[-1], cols[-1]) == (7, 7)


def test_zigzag_parcourt_chaque_coefficient_une_fois():
    rows, cols = zigzag_indices(64, 64)
    assert len(set(zip(rows.tolist(), cols.tolist()))) == 64 * 64


def test_zigzag_frequences_croissantes():
    rows, cols = zigzag_indices(16, 16)
    assert np.all(np.diff(rows + cols) >= 0)


# --- DCT ---------------------------------------------------------------------

def test_dct_conserve_l_energie():
    x = RNG.random((64, 64))
    assert np.isclose(np.sum(x ** 2), np.sum(dct2(x) ** 2))


def test_dct_inversible():
    x = RNG.random((64, 64))
    assert np.allclose(idctn(dct2(x), norm="ortho"), x)


def test_image_constante_seulement_coefficient_dc():
    x = np.full((1, 64, 64, 1), 0.5, dtype=np.float32)
    f = extract_batch(x, method="global", n_coeffs=64 * 64)[0]
    assert np.isclose(f[0], 0.5 * 64)  # DC orthonormé = moyenne x sqrt(H x W)
    assert np.allclose(f[1:], 0, atol=1e-5)


def test_global_tous_les_coefficients_reconstruit_l_image():
    x = images(1)
    f = extract_batch(x, method="global", n_coeffs=64 * 64)[0].astype(np.float64)
    rows, cols = zigzag_indices(64, 64)
    c = np.zeros((64, 64))
    c[rows, cols] = f
    assert np.allclose(idctn(c, norm="ortho"), x[0, ..., 0], atol=1e-5)


# --- Dimensions et contenu ---------------------------------------------------

@pytest.mark.parametrize(
    "method, n, attendu",
    [("global", 256, 256), ("global", 1, 1), ("block", 10, 64 * 10), ("block", 64, 64 * 64)],
)
def test_dimension_constante(method, n, attendu):
    X = images(4)
    F = extract_batch(X, method=method, n_coeffs=n)
    assert F.shape == (4, attendu)
    assert F.dtype == np.float32
    assert n_features(method, n) == attendu


def test_global_premiers_coefficients_basse_frequence():
    x = images(1)
    f = extract_batch(x, method="global", n_coeffs=3)[0]
    c = dct2(x[0, ..., 0])
    assert np.allclose(f, [c[0, 0], c[0, 1], c[1, 0]], atol=1e-5)


def test_block_egal_au_calcul_bloc_par_bloc():
    x = images(1)
    f = extract_batch(x, method="block", n_coeffs=6, block_size=8)[0]
    rows, cols = zigzag_indices(8, 8)
    img = x[0, ..., 0]
    attendu = [
        dct2(img[r:r + 8, c:c + 8])[rows[:6], cols[:6]]
        for r in range(0, 64, 8)
        for c in range(0, 64, 8)
    ]
    assert np.allclose(f, np.concatenate(attendu), atol=1e-5)


def test_lot_egal_image_par_image():
    X = images(3)
    for method in ("global", "block"):
        F = extract_batch(X, method=method, n_coeffs=10)
        for i in range(3):
            assert np.array_equal(F[i], extract_features(X[i], method=method, n_coeffs=10))


def test_formes_acceptees_equivalentes():
    X = images(2)
    assert np.array_equal(extract_batch(X), extract_batch(X[..., 0]))
    assert np.array_equal(extract_features(X[0]), extract_features(X[0, ..., 0]))


def test_deterministe():
    X = images(2)
    assert np.array_equal(extract_batch(X), extract_batch(X.copy()))


def test_compatible_avec_preprocess_image():
    from PIL import Image

    rgb = Image.fromarray((RNG.random((100, 100, 3)) * 255).astype(np.uint8), "RGB")
    f = extract_features(preprocess_image(rgb))
    assert f.shape == (256,) and np.all(np.isfinite(f))


# --- Erreurs -----------------------------------------------------------------

@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "ondelettes"},
        {"n_coeffs": 0},
        {"n_coeffs": 64 * 64 + 1},
        {"method": "block", "n_coeffs": 65},
        {"method": "block", "block_size": 7},
    ],
)
def test_parametres_invalides(kwargs):
    with pytest.raises(ValueError):
        extract_batch(images(1), **kwargs)


def test_refuse_image_couleur():
    with pytest.raises(ValueError, match="canaux"):
        extract_batch(RNG.random((2, 64, 64, 3)))


def test_refuse_forme_inattendue():
    with pytest.raises(ValueError):
        extract_batch(RNG.random((64, 64)))


# --- Transformateur scikit-learn ---------------------------------------------

def test_transformateur_egal_a_extract_batch():
    X = images(3)
    ext = DCTExtractor(method="block", n_coeffs=10).fit(X)
    assert np.array_equal(ext.transform(X), extract_batch(X, method="block", n_coeffs=10))
    assert ext.n_features_out_ == 640
    assert len(ext.get_feature_names_out()) == 640


def test_transformateur_refuse_autre_taille():
    ext = DCTExtractor().fit(images(2, size=64))
    with pytest.raises(ValueError, match="même prétraitement"):
        ext.transform(images(2, size=32))


def test_transformateur_non_ajuste():
    with pytest.raises(RuntimeError):
        DCTExtractor().transform(images(1))


def test_clone_et_parametres():
    ext = clone(DCTExtractor(method="block", n_coeffs=6, block_size=16))
    assert ext.get_params() == {"method": "block", "n_coeffs": 6, "block_size": 16}


def test_pipeline_complet_et_sauvegarde():
    # Deux classes séparables : images claires / sombres
    X = np.concatenate([images(20) * 0.3, images(20) * 0.3 + 0.7])
    y = np.array([0] * 20 + [1] * 20)
    pipe = make_pipeline(DCTExtractor(n_coeffs=16), StandardScaler(), SVC()).fit(X, y)
    assert pipe.score(X, y) == 1.0
    restored = pickle.loads(pickle.dumps(pipe))
    assert np.array_equal(restored.predict(X), pipe.predict(X))


# --- Données réelles (si exportées) ------------------------------------------

@pytest.mark.skipif(
    not (PROCESSED_ROOT / "train" / "arrays.npz").exists(),
    reason="data/processed absent : lancer python scripts/prepare_dataset.py --export",
)
def test_donnees_reelles():
    X, y = load_processed("val")
    for method, n, d in [("global", 256, 256), ("block", 10, 640)]:
        F = extract_batch(X, method=method, n_coeffs=n)
        assert F.shape == (len(X), d)
        assert np.all(np.isfinite(F))
