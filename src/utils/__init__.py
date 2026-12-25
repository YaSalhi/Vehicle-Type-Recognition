"""Utilitaires communs : chemins, configuration de l'application, journalisation."""
from src.utils.config import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, AppConfig, load_config
from src.utils.logger import get_logger
from src.utils.paths import (
    CLASS_MAPPING_JSON,
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    FINAL_MODEL_PATH,
    LOGS_DIR,
    METADATA_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DATASET_DIR,
    REPORT_DIR,
    REPORT_FIGURES_DIR,
    REPORT_FINAL_DIR,
    RESULTS_DIR,
    SPLITS_CSV,
    TRAINED_MODELS_DIR,
    ensure_dir,
    relative_to_root,
)

__all__ = [
    "AppConfig", "IMAGE_EXTENSIONS", "VIDEO_EXTENSIONS", "load_config", "get_logger",
    "CLASS_MAPPING_JSON", "EXPERIMENTS_DIR", "FIGURES_DIR", "FINAL_MODEL_PATH", "LOGS_DIR",
    "METADATA_DIR", "METRICS_DIR", "PREDICTIONS_DIR", "PROCESSED_DIR", "PROJECT_ROOT",
    "RAW_DATASET_DIR", "REPORT_DIR", "REPORT_FIGURES_DIR", "REPORT_FINAL_DIR", "RESULTS_DIR",
    "SPLITS_CSV", "TRAINED_MODELS_DIR", "ensure_dir", "relative_to_root",
]
