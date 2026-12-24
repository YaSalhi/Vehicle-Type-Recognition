"""Extraction de caractéristiques DCT (Membre 2).

Entrée : images prétraitées par le Membre 1 (voir docs/integration_contract.md),
c'est-à-dire des tableaux float32 en niveaux de gris, de forme (H, W, 1) ou
(N, H, W, 1), valeurs dans [0, 1]. Les formes (H, W) et (N, H, W) sont aussi
acceptées.

Sortie : un vecteur de dimension fixe par image, float32.

Deux méthodes :

- "global" : DCT 2D de l'image entière, puis les `n_coeffs` premiers
  coefficients dans l'ordre zigzag (les basses fréquences d'abord).
- "block" : image découpée en blocs `block_size` x `block_size` (comme JPEG),
  DCT 2D de chaque bloc, puis les `n_coeffs` premiers coefficients zigzag de
  chaque bloc. Les blocs sont parcourus ligne par ligne, de gauche à droite.

La DCT utilisée est la DCT de type II orthonormée (scipy.fft.dctn,
norm="ortho") : elle conserve l'énergie (théorème de Parseval) et son inverse
est idctn(norm="ortho").
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.fft import dctn
from sklearn.base import BaseEstimator, TransformerMixin

DCT_METHODS = ("global", "block")
DEFAULT_METHOD = "global"
DEFAULT_N_COEFFS = 256
DEFAULT_BLOCK_SIZE = 8


@lru_cache(maxsize=None)
def zigzag_indices(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices (lignes, colonnes) d'une matrice h x w dans l'ordre zigzag JPEG.

    Les coefficients sont parcourus diagonale par diagonale (r + c croissant),
    en alternant le sens : (0,0), (0,1), (1,0), (2,0), (1,1), (0,2), ...
    """
    if h < 1 or w < 1:
        raise ValueError(f"Dimensions invalides : {h} x {w}")
    cells = [(r, c) for r in range(h) for c in range(w)]
    cells.sort(key=lambda rc: (rc[0] + rc[1], rc[0] if (rc[0] + rc[1]) % 2 else -rc[0]))
    rows = np.array([r for r, _ in cells], dtype=np.intp)
    cols = np.array([c for _, c in cells], dtype=np.intp)
    rows.flags.writeable = False
    cols.flags.writeable = False
    return rows, cols


def dct2(x: np.ndarray, axes: tuple[int, int] = (-2, -1)) -> np.ndarray:
    """DCT 2D de type II orthonormée sur les deux axes donnés."""
    return dctn(np.asarray(x, dtype=np.float64), type=2, norm="ortho", axes=axes)


def _as_gray_batch(X: np.ndarray) -> np.ndarray:
    """Ramène l'entrée à un lot (N, H, W) en float64."""
    X = np.asarray(X)
    if X.ndim == 4:
        if X.shape[-1] != 1:
            raise ValueError(
                f"Image à {X.shape[-1]} canaux : l'extracteur attend des niveaux de gris (C = 1)."
            )
        X = X[..., 0]
    elif X.ndim != 3:
        raise ValueError(f"Forme inattendue {X.shape} : attendu (N, H, W) ou (N, H, W, 1).")
    if X.shape[0] == 0:
        raise ValueError("Lot vide.")
    return X.astype(np.float64, copy=False)


def _check_params(method: str, n_coeffs: int, block_size: int, h: int, w: int) -> None:
    if method not in DCT_METHODS:
        raise ValueError(f"Méthode inconnue {method!r} : choisir parmi {DCT_METHODS}.")
    if not isinstance(n_coeffs, (int, np.integer)) or n_coeffs < 1:
        raise ValueError(f"n_coeffs doit être un entier >= 1 (reçu {n_coeffs!r}).")
    if method == "global":
        if n_coeffs > h * w:
            raise ValueError(f"n_coeffs = {n_coeffs} dépasse le nombre de coefficients ({h} x {w} = {h * w}).")
    else:
        if block_size < 1 or h % block_size or w % block_size:
            raise ValueError(
                f"La taille d'image {h} x {w} n'est pas un multiple de block_size = {block_size}."
            )
        if n_coeffs > block_size * block_size:
            raise ValueError(
                f"n_coeffs = {n_coeffs} dépasse le nombre de coefficients d'un bloc "
                f"({block_size} x {block_size} = {block_size * block_size})."
            )


def n_features(method: str, n_coeffs: int, block_size: int = DEFAULT_BLOCK_SIZE,
               image_shape: tuple[int, int] = (64, 64)) -> int:
    """Dimension du vecteur de caractéristiques pour une configuration donnée."""
    h, w = image_shape
    _check_params(method, n_coeffs, block_size, h, w)
    if method == "global":
        return n_coeffs
    return (h // block_size) * (w // block_size) * n_coeffs


def extract_batch(X: np.ndarray, method: str = DEFAULT_METHOD, n_coeffs: int = DEFAULT_N_COEFFS,
                  block_size: int = DEFAULT_BLOCK_SIZE) -> np.ndarray:
    """Caractéristiques DCT d'un lot d'images : renvoie un tableau (N, D) float32."""
    X = _as_gray_batch(X)
    n, h, w = X.shape
    _check_params(method, n_coeffs, block_size, h, w)

    if method == "global":
        rows, cols = zigzag_indices(h, w)
        coeffs = dct2(X, axes=(1, 2))
        feats = coeffs[:, rows[:n_coeffs], cols[:n_coeffs]]
    else:
        b = block_size
        # (N, H, W) -> (N, H/b, W/b, b, b) : blocs parcourus ligne par ligne
        blocks = X.reshape(n, h // b, b, w // b, b).transpose(0, 1, 3, 2, 4)
        coeffs = dct2(blocks, axes=(-2, -1))
        rows, cols = zigzag_indices(b, b)
        feats = coeffs[..., rows[:n_coeffs], cols[:n_coeffs]].reshape(n, -1)

    return np.ascontiguousarray(feats, dtype=np.float32)


def extract_features(img: np.ndarray, method: str = DEFAULT_METHOD, n_coeffs: int = DEFAULT_N_COEFFS,
                     block_size: int = DEFAULT_BLOCK_SIZE) -> np.ndarray:
    """Caractéristiques DCT d'une seule image (H, W) ou (H, W, 1) : vecteur (D,) float32."""
    img = np.asarray(img)
    if img.ndim not in (2, 3):
        raise ValueError(f"Forme inattendue {img.shape} : attendu (H, W) ou (H, W, 1).")
    return extract_batch(img[np.newaxis], method=method, n_coeffs=n_coeffs, block_size=block_size)[0]


class DCTExtractor(TransformerMixin, BaseEstimator):
    """Transformateur scikit-learn, à placer en tête du pipeline sauvegardé.

    >>> from sklearn.pipeline import make_pipeline
    >>> from sklearn.preprocessing import StandardScaler
    >>> from sklearn.svm import SVC
    >>> pipe = make_pipeline(DCTExtractor(), StandardScaler(), SVC())
    >>> pipe.fit(X_train, y_train)   # X_train : (N, 64, 64, 1)  # doctest: +SKIP

    `fit` n'apprend rien : il vérifie seulement la configuration et retient
    la taille d'image, pour refuser ensuite une image de taille différente.
    """

    def __init__(self, method: str = DEFAULT_METHOD, n_coeffs: int = DEFAULT_N_COEFFS,
                 block_size: int = DEFAULT_BLOCK_SIZE):
        self.method = method
        self.n_coeffs = n_coeffs
        self.block_size = block_size

    def fit(self, X, y=None):
        X = _as_gray_batch(X)
        self.image_shape_ = X.shape[1:]
        self.n_features_out_ = n_features(self.method, self.n_coeffs, self.block_size, self.image_shape_)
        return self

    def transform(self, X):
        if not hasattr(self, "image_shape_"):
            raise RuntimeError("DCTExtractor doit être ajusté (fit) avant transform.")
        X = _as_gray_batch(X)
        if X.shape[1:] != self.image_shape_:
            raise ValueError(
                f"Taille d'image {X.shape[1:]} différente de celle de l'entraînement {self.image_shape_} : "
                "appliquer le même prétraitement (src.preprocessing.preprocess_image)."
            )
        return extract_batch(X, method=self.method, n_coeffs=self.n_coeffs, block_size=self.block_size)

    def get_feature_names_out(self, input_features=None):
        if self.method == "global":
            return np.array([f"dct_{i}" for i in range(self.n_features_out_)], dtype=object)
        h, w = self.image_shape_
        b = self.block_size
        return np.array(
            [f"bloc{r}_{c}_dct_{i}" for r in range(h // b) for c in range(w // b) for i in range(self.n_coeffs)],
            dtype=object,
        )
