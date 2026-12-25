"""Démonstration en direct sur webcam (extension facultative T15).

Usage :
    python scripts/run_webcam.py                 # caméra 0
    python scripts/run_webcam.py --camera 1 --every 2 --smoothing 7

Au démarrage, tracer à la souris la zone contenant le véhicule puis valider
avec Entrée (Échap : ROI centrée par défaut). Touches : r (nouvelle ROI),
s (capture annotée), q ou Échap (quitter).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.application.image_interface import get_predictor  # noqa: E402
from src.application.webcam_processor import run  # noqa: E402
from src.utils import load_config  # noqa: E402


def main(argv=None) -> int:
    cfg = load_config()
    p = argparse.ArgumentParser(description="Classe en direct le véhicule présent dans une zone de la webcam.")
    p.add_argument("--camera", type=int, default=cfg.camera_index, help="indice de la caméra")
    p.add_argument("--every", type=int, default=3, help="classer une trame sur N")
    p.add_argument("--smoothing", type=int, default=cfg.smoothing_window, help="taille du vote majoritaire")
    p.add_argument("--model", type=Path, default=cfg.model_path)
    args = p.parse_args(argv)
    try:
        predictor = get_predictor(args.model)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    return run(predictor, camera=args.camera, every=args.every, smoothing_window=args.smoothing)


if __name__ == "__main__":
    sys.exit(main())
