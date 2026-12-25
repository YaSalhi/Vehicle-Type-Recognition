"""Chemins du projet, absolus et indépendants du dossier courant.

Les modules existants gardent leurs propres constantes (par exemple
`src.data.PROCESSED_ROOT` ou `src.models.DEFAULT_MODEL_PATH`) ; ce module les
rassemble pour l'application et les scripts. `tests/test_utils.py` vérifie que
les deux restent identiques.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_DATASET_DIR = RAW_DIR / "Dataset_Vehicles"      # décision D007
METADATA_DIR = DATA_DIR / "metadata"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_CSV = METADATA_DIR / "dataset_split.csv"
CLASS_MAPPING_JSON = METADATA_DIR / "class_mapping.json"

MODELS_DIR = PROJECT_ROOT / "models"
TRAINED_MODELS_DIR = MODELS_DIR / "trained"
EXPERIMENTS_DIR = MODELS_DIR / "experiments"
FINAL_MODEL_PATH = TRAINED_MODELS_DIR / "dct_svm_pipeline.joblib"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
LOGS_DIR = RESULTS_DIR / "logs"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

REPORT_DIR = PROJECT_ROOT / "report"
REPORT_FIGURES_DIR = REPORT_DIR / "figures"
REPORT_FINAL_DIR = REPORT_DIR / "final"


def ensure_dir(path: str | Path) -> Path:
    """Crée le dossier (et ses parents) s'il n'existe pas ; renvoie son chemin."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def relative_to_root(path: str | Path) -> str:
    """Chemin relatif à la racine du projet (notation POSIX), sinon chemin absolu."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)
