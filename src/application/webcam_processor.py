"""Démonstration en direct sur webcam, dans une zone d'intérêt (extension T15).

Usage :
    python scripts/run_webcam.py                  # caméra 0, ROI choisie à la souris
    python scripts/run_webcam.py --camera 1 --every 2

Touches : `r` choisir une nouvelle ROI, `s` enregistrer une capture annotée
(results/predictions/webcam_*.png), `q` ou Échap pour quitter.

Le véhicule doit se trouver dans la ROI : il n'y a ni détection ni suivi. La
logique (`WebcamClassifier.process_frame`) est séparée de l'affichage OpenCV
pour pouvoir être testée sans caméra.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from src.application.video_processor import Box, annotate_frame, crop, smooth_labels, validate_box
from src.models import VehiclePredictor
from src.utils.paths import PREDICTIONS_DIR


def centered_box(width: int, height: int, fraction: float = 0.6) -> Box:
    """ROI par défaut : carré centré couvrant `fraction` du plus petit côté."""
    side = int(min(width, height) * fraction)
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


class WebcamClassifier:
    """Classe la ROI d'un flux vidéo toutes les `every` trames, avec vote majoritaire glissant."""

    def __init__(self, predictor: VehiclePredictor, roi: Box | None = None, every: int = 3,
                 smoothing_window: int = 5):
        if every < 1 or smoothing_window < 1:
            raise ValueError("every et smoothing_window doivent être ≥ 1")
        self.predictor = predictor
        self.roi = roi
        self.every = every
        self.history: deque[str] = deque(maxlen=smoothing_window)
        self.n_frames = 0
        self.label = ""

    def set_roi(self, roi: Box | None, frame_shape: tuple[int, ...]) -> None:
        h, w = frame_shape[:2]
        self.roi = validate_box(roi, w, h)
        self.history.clear()
        self.label = ""

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, str]:
        """Classe la trame si c'est son tour ; renvoie (trame annotée, étiquette lissée)."""
        h, w = frame_bgr.shape[:2]
        if self.roi is None:
            self.roi = centered_box(w, h)
        if self.n_frames % self.every == 0:
            result = self.predictor.predict(np.ascontiguousarray(crop(frame_bgr, self.roi)), bgr=True)
            self.history.append(result.class_name)
            self.label = smooth_labels(list(self.history), len(self.history))[-1]
        self.n_frames += 1
        return annotate_frame(frame_bgr, self.roi, self.label), self.label


def run(predictor: VehiclePredictor, camera: int = 0, every: int = 3, smoothing_window: int = 5,
        capture_factory: Callable[[int], cv2.VideoCapture] = cv2.VideoCapture,
        window: str = "Type de vehicule (q : quitter, r : ROI, s : capture)") -> int:
    """Boucle d'affichage OpenCV (nécessite une caméra et un écran)."""
    cap = capture_factory(camera)
    if not cap.isOpened():
        print(f"Caméra {camera} indisponible.")
        return 1
    clf = WebcamClassifier(predictor, every=every, smoothing_window=smoothing_window)
    try:
        ok, frame = cap.read()
        if not ok:
            print("Aucune image reçue de la caméra.")
            return 1
        _select_roi(clf, frame, window)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            shown, _ = clf.process_frame(frame)
            cv2.imshow(window, shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                _select_roi(clf, frame, window)
            if key == ord("s"):
                PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
                out = PREDICTIONS_DIR / f"webcam_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(str(out), shown)
                print("Capture enregistrée :", out)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def _select_roi(clf: WebcamClassifier, frame: np.ndarray, window: str) -> None:
    x, y, w, h = cv2.selectROI(window, frame, showCrosshair=True, fromCenter=False)
    roi = (int(x), int(y), int(x + w), int(y + h)) if w > 0 and h > 0 else None
    clf.set_roi(roi, frame.shape)
