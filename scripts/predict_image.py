"""Classe des images de véhicules avec le modèle final DCT + SVM.

Usage :
    python scripts/predict_image.py image1.jpg image2.png
    python scripts/predict_image.py image.jpg --json               # une ligne JSON par image
    python scripts/predict_image.py image.jpg --model autre.joblib

Le code est dans `src/models/model_predictor.py` (fonction `main`).
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.model_predictor import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
