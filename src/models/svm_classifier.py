"""Construction du pipeline de classification DCT + SVM (Membre 2).

Le pipeline contient toutes les étapes apprises ou paramétrées, dans l'ordre
fixé par le contrat d'intégration :

    images prétraitées (N, 64, 64, 1) -> DCT -> StandardScaler -> SVC

Sauvegardé d'un bloc, il suffit à l'application (Membre 3) pour prédire :
elle n'a qu'à appliquer `src.preprocessing.preprocess_image` avant.
"""

from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import DEFAULT_BLOCK_SIZE, DEFAULT_METHOD, DEFAULT_N_COEFFS, DCTExtractor

SVM_KERNELS = ("linear", "rbf", "poly", "sigmoid")
DEFAULT_SVM_PARAMS = {"kernel": "rbf", "C": 10.0, "gamma": "scale"}

# Configuration retenue en T10 (décisions D004 et D005, notebook 04) :
# build_pipeline(**RETAINED_CONFIG). Validation croisée sur train : 89,6 % ; val : 92,6 %.
RETAINED_CONFIG = {"method": "global", "n_coeffs": 64, "kernel": "rbf", "C": 3.0, "gamma": 0.02}

# Noms des étapes : utilisés pour régler les paramètres, ex. "svm__C" ou "dct__n_coeffs"
STEP_DCT, STEP_SCALER, STEP_SVM = "dct", "scaler", "svm"


def build_svm(kernel: str = DEFAULT_SVM_PARAMS["kernel"], C: float = DEFAULT_SVM_PARAMS["C"],
              gamma="scale", **svc_kwargs) -> SVC:
    """SVC multi-classes (stratégie un-contre-un de libsvm)."""
    if kernel not in SVM_KERNELS:
        raise ValueError(f"Noyau inconnu {kernel!r} : choisir parmi {SVM_KERNELS}.")
    if C <= 0:
        raise ValueError(f"C doit être > 0 (reçu {C}).")
    return SVC(kernel=kernel, C=C, gamma=gamma, **svc_kwargs)


def build_pipeline(method: str = DEFAULT_METHOD, n_coeffs: int = DEFAULT_N_COEFFS,
                   block_size: int = DEFAULT_BLOCK_SIZE, standardize: bool = True,
                   kernel: str = DEFAULT_SVM_PARAMS["kernel"], C: float = DEFAULT_SVM_PARAMS["C"],
                   gamma="scale", **svc_kwargs) -> Pipeline:
    """Pipeline DCT -> (StandardScaler) -> SVC, non entraîné.

    `standardize=False` remplace la standardisation par une étape neutre
    ("passthrough") : à n'utiliser que pour mesurer son effet.
    """
    return Pipeline([
        (STEP_DCT, DCTExtractor(method=method, n_coeffs=n_coeffs, block_size=block_size)),
        (STEP_SCALER, StandardScaler() if standardize else "passthrough"),
        (STEP_SVM, build_svm(kernel=kernel, C=C, gamma=gamma, **svc_kwargs)),
    ])


def describe_pipeline(pipe: Pipeline) -> dict:
    """Configuration lisible d'un pipeline (pour les journaux d'expériences)."""
    dct, scaler, svm = (pipe.named_steps[s] for s in (STEP_DCT, STEP_SCALER, STEP_SVM))
    info = {
        "dct_method": dct.method,
        "n_coeffs": dct.n_coeffs,
        "block_size": dct.block_size if dct.method == "block" else None,
        "standardize": scaler != "passthrough",
        "kernel": svm.kernel,
        "C": svm.C,
        "gamma": svm.gamma,
    }
    if svm.kernel == "poly":
        info["degree"] = svm.degree
    if hasattr(dct, "n_features_out_"):
        info["n_features"] = dct.n_features_out_
    return info
