"""Entraînement, évaluation sur la validation et sauvegarde (Membre 2).

Règle du protocole : les paramètres sont réglés sur `train` (apprentissage) et
`val` (comparaison). L'ensemble `test` n'est jamais chargé ici ; il est réservé
à l'évaluation finale (T11).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data import PROJECT_ROOT
from .svm_classifier import build_pipeline, describe_pipeline

RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"
RESULTS_LOGS = PROJECT_ROOT / "results" / "logs"
MODELS_EXPERIMENTS = PROJECT_ROOT / "models" / "experiments"
CV_SEED = 42


def train_pipeline(X: np.ndarray, y: np.ndarray, **config) -> tuple[Pipeline, float]:
    """Construit et entraîne un pipeline ; renvoie (pipeline, durée d'entraînement en s)."""
    pipe = build_pipeline(**config)
    t0 = time.perf_counter()
    pipe.fit(X, y)
    return pipe, time.perf_counter() - t0


def evaluate(pipe: Pipeline, X: np.ndarray, y: np.ndarray) -> dict:
    """Précision et F1 macro d'un pipeline entraîné sur (X, y)."""
    t0 = time.perf_counter()
    y_pred = pipe.predict(X)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "f1_macro": float(f1_score(y, y_pred, average="macro")),
        "predict_time_s": time.perf_counter() - t0,
    }


def run_experiments(configs: list[dict], train: tuple[np.ndarray, np.ndarray],
                    val: tuple[np.ndarray, np.ndarray], name: str | None = None,
                    log_dir: Path | None = RESULTS_LOGS) -> pd.DataFrame:
    """Entraîne chaque configuration sur `train`, l'évalue sur `train` et `val`.

    Renvoie un tableau (une ligne par configuration). Si `log_dir` est donné,
    chaque essai est aussi ajouté à `log_dir/experiments.jsonl` (traçabilité).
    """
    (X_tr, y_tr), (X_va, y_va) = train, val
    rows = []
    for config in configs:
        pipe, fit_time = train_pipeline(X_tr, y_tr, **config)
        tr = evaluate(pipe, X_tr, y_tr)
        va = evaluate(pipe, X_va, y_va)
        row = {
            **describe_pipeline(pipe),
            "n_support": int(pipe.named_steps["svm"].n_support_.sum()),
            "train_accuracy": tr["accuracy"],
            "val_accuracy": va["accuracy"],
            "val_f1_macro": va["f1_macro"],
            "fit_time_s": round(fit_time, 3),
        }
        rows.append(row)
        if log_dir is not None:
            _log(log_dir, {"date": datetime.now().isoformat(timespec="seconds"), "experience": name,
                           "n_train": len(y_tr), "n_val": len(y_va), **row})
    return pd.DataFrame(rows)


def _log(log_dir: Path, record: dict) -> None:
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "experiments.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def save_pipeline(pipe: Pipeline, path: Path | str, class_names: list[str], extra: dict | None = None) -> Path:
    """Sauvegarde le pipeline (joblib) et une fiche JSON à côté (même nom, .json).

    La fiche décrit la configuration, les classes et les versions, pour que le
    Membre 3 sache ce qu'il charge.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    info = {
        "pipeline": describe_pipeline(pipe),
        "classes": {str(i): c for i, c in enumerate(class_names)},
        "entree": "tableau float32 (N, 64, 64, 1) en niveaux de gris dans [0, 1] : "
                  "appliquer src.preprocessing.preprocess_image",
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "date": datetime.now().isoformat(timespec="seconds"),
        **(extra or {}),
    }
    path.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str),
                                         encoding="utf-8")
    return path


def grid_search(param_grid: dict | list[dict], X: np.ndarray, y: np.ndarray, base_config: dict | None = None,
                n_splits: int = 5, seed: int = CV_SEED, n_jobs: int = -1) -> pd.DataFrame:
    """Recherche sur grille par validation croisée stratifiée, sur `train` uniquement.

    `param_grid` utilise les noms des étapes du pipeline, par exemple
    {"dct__n_coeffs": [32, 64], "svm__C": [1, 10], "svm__gamma": [0.005, 0.01]}.
    La standardisation est réapprise dans chaque pli (pas de fuite vers le pli
    de validation). Renvoie un tableau trié, une ligne par configuration, avec
    la précision moyenne et l'écart-type sur les plis.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    gs = GridSearchCV(build_pipeline(**(base_config or {})), param_grid, cv=cv, scoring="accuracy",
                      n_jobs=n_jobs, return_train_score=True, refit=False)
    gs.fit(X, y)
    res = pd.DataFrame(gs.cv_results_)
    params = pd.json_normalize(res["params"]).rename(columns=lambda c: c.split("__", 1)[1])
    out = pd.concat([params, res[["mean_test_score", "std_test_score", "mean_train_score", "mean_fit_time"]]], axis=1)
    out = out.rename(columns={"mean_test_score": "cv_accuracy", "std_test_score": "cv_std",
                              "mean_train_score": "train_accuracy", "mean_fit_time": "fit_time_s"})
    out["cv_sem"] = out["cv_std"] / np.sqrt(n_splits)
    return out.sort_values("cv_accuracy", ascending=False, ignore_index=True)
