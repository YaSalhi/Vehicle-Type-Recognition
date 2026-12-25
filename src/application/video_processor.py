"""Classification d'une vidéo, trame par trame, dans une zone d'intérêt fixe (extension T15).

Principe (docs/architecture.md, « Extension vidéo / webcam ») :

1. la vidéo est lue avec OpenCV, une trame toutes les `step` trames ;
2. chaque trame est recadrée sur la ROI choisie par l'utilisateur (le
   véhicule doit s'y trouver : il n'y a ni détection ni suivi) ;
3. les recadrages sont classés par lots avec le pipeline enregistré
   (`VehiclePredictor.predict_batch`, `bgr=True` car OpenCV fournit du BGR) ;
4. un vote majoritaire glissant sur les `smoothing_window` dernières
   prédictions stabilise l'étiquette affichée ;
5. en option, une vidéo annotée (ROI et classe) est écrite.

Le prétraitement et la DCT sont ceux du module de prédiction : rien n'est
réimplémenté ici.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np

from src.models import VehiclePredictor

Box = tuple[int, int, int, int]  # (gauche, haut, droite, bas), en pixels


class VideoInputError(ValueError):
    """Vidéo illisible ou paramètres invalides : message destiné à l'utilisateur."""


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    n_frames: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.fps > 0 else 0.0


@dataclass(frozen=True)
class FrameResult:
    index: int            # numéro de la trame dans la vidéo
    time_s: float
    class_name: str       # prédiction brute de la trame
    smoothed: str         # après vote majoritaire glissant
    margin: float         # écart entre les deux meilleurs scores


@dataclass
class VideoResult:
    info: VideoInfo
    roi: Box | None
    step: int
    frames: list[FrameResult] = field(default_factory=list)

    @property
    def counts(self) -> Counter:
        return Counter(f.class_name for f in self.frames)

    @property
    def majority(self) -> str | None:
        """Classe la plus fréquente sur les trames analysées."""
        return self.counts.most_common(1)[0][0] if self.frames else None

    @property
    def agreement(self) -> float:
        """Part des trames analysées qui donnent la classe majoritaire."""
        return self.counts[self.majority] / len(self.frames) if self.frames else 0.0

    def to_rows(self) -> list[dict]:
        return [{"trame": f.index, "temps_s": round(f.time_s, 2), "classe": f.class_name,
                 "classe_lissée": f.smoothed, "écart": round(f.margin, 3)} for f in self.frames]


# ----------------------------------------------------------------------
# Lecture
# ----------------------------------------------------------------------
def open_video(path: str | Path) -> cv2.VideoCapture:
    path = Path(path)
    if not path.is_file():
        raise VideoInputError(f"Vidéo introuvable : {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoInputError("La vidéo n'a pas pu être ouverte (format ou codec non pris en charge).")
    return cap


def video_info(path: str | Path) -> VideoInfo:
    cap = open_video(path)
    try:
        info = VideoInfo(fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0), n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                         width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()
    if info.width <= 0 or info.height <= 0:
        raise VideoInputError("Dimensions de la vidéo illisibles.")
    return info


def read_frame(path: str | Path, index: int = 0) -> np.ndarray:
    """Trame `index` (BGR), par exemple pour choisir la ROI sur la première image."""
    cap = open_video(path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise VideoInputError(f"Impossible de lire la trame {index}.")
    return frame


def iter_frames(path: str | Path, step: int = 1, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Trames (numéro, image BGR), une toutes les `step`, au plus `max_frames` trames analysées."""
    if step < 1:
        raise VideoInputError("Le pas d'échantillonnage doit être ≥ 1.")
    cap = open_video(path)
    try:
        index, kept = 0, 0
        while max_frames is None or kept < max_frames:
            ok = cap.grab()
            if not ok:
                break
            if index % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield index, frame
                kept += 1
            index += 1
    finally:
        cap.release()


# ----------------------------------------------------------------------
# ROI et lissage
# ----------------------------------------------------------------------
def validate_box(box: Box | None, width: int, height: int, min_size: int = 8) -> Box | None:
    if box is None:
        return None
    left, top, right, bottom = (int(v) for v in box)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise VideoInputError(f"Zone ({left}, {top}, {right}, {bottom}) hors de la vidéo ({width} × {height}).")
    if right - left < min_size or bottom - top < min_size:
        raise VideoInputError(f"Zone trop petite : au moins {min_size} × {min_size} px.")
    return left, top, right, bottom


def box_from_fractions(width: int, height: int, left: float, top: float, right: float, bottom: float) -> Box:
    return validate_box((round(left * width), round(top * height), round(right * width), round(bottom * height)), width, height)


def crop(frame: np.ndarray, box: Box | None) -> np.ndarray:
    if box is None:
        return frame
    left, top, right, bottom = box
    return frame[top:bottom, left:right]


def smooth_labels(labels: Sequence[str], window: int) -> list[str]:
    """Vote majoritaire glissant (causal) ; en cas d'égalité, la prédiction la plus récente l'emporte."""
    if window < 1:
        raise ValueError("window doit être ≥ 1")
    out, recent = [], deque(maxlen=window)
    for label in labels:
        recent.append(label)
        counts = Counter(recent)
        best = max(counts.values())
        out.append(next(l for l in reversed(recent) if counts[l] == best))
    return out


# ----------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------
def classify_video(path: str | Path, predictor: VehiclePredictor, roi: Box | None = None, step: int = 5,
                   max_frames: int | None = 300, smoothing_window: int = 5, batch_size: int = 64) -> VideoResult:
    """Classe les trames échantillonnées de la vidéo dans la ROI."""
    info = video_info(path)
    roi = validate_box(roi, info.width, info.height)
    fps = info.fps if info.fps > 0 else 25.0
    indices, raw, margins = [], [], []
    batch_idx, batch = [], []

    def flush():
        for i, r in zip(batch_idx, predictor.predict_batch(batch, bgr=True)):
            best = r.top(2)
            indices.append(i)
            raw.append(r.class_name)
            margins.append(best[0][1] - best[1][1] if len(best) > 1 else float("inf"))
        batch_idx.clear()
        batch.clear()

    for index, frame in iter_frames(path, step=step, max_frames=max_frames):
        batch_idx.append(index)
        batch.append(np.ascontiguousarray(crop(frame, roi)))
        if len(batch) >= batch_size:
            flush()
    if batch:
        flush()
    if not indices:
        raise VideoInputError("Aucune trame n'a pu être lue dans la vidéo.")

    smoothed = smooth_labels(raw, smoothing_window)
    result = VideoResult(info=info, roi=roi, step=step)
    result.frames = [FrameResult(i, i / fps, c, s, m) for i, c, s, m in zip(indices, raw, smoothed, margins)]
    return result


# ----------------------------------------------------------------------
# Vidéo annotée
# ----------------------------------------------------------------------
def annotate_frame(frame: np.ndarray, box: Box | None, label: str, color=(70, 57, 230)) -> np.ndarray:
    """Copie de la trame avec la ROI encadrée et l'étiquette (couleur en BGR)."""
    out = frame.copy()
    h, w = out.shape[:2]
    left, top, right, bottom = box if box is not None else (0, 0, w, h)
    thick = max(2, round(min(h, w) / 200))
    cv2.rectangle(out, (left, top), (right - 1, bottom - 1), color, thick)
    scale = max(0.5, min(h, w) / 600)
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    y = top - 6 if top - th - 10 >= 0 else bottom + th + 6
    y = min(max(y, th + 4), h - base - 2)
    cv2.rectangle(out, (left, y - th - 4), (left + tw + 6, y + base), color, -1)
    cv2.putText(out, label, (left + 3, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def write_annotated_video(path_in: str | Path, path_out: str | Path, result: VideoResult) -> Path:
    """Écrit une copie de la vidéo où chaque trame porte l'étiquette lissée la plus récente."""
    path_out = Path(path_out)
    path_out.parent.mkdir(parents=True, exist_ok=True)
    info = result.info
    fps = info.fps if info.fps > 0 else 25.0
    labels = {f.index: f.smoothed for f in result.frames}
    writer = cv2.VideoWriter(str(path_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (info.width, info.height))
    if not writer.isOpened():
        raise VideoInputError(f"Impossible d'écrire la vidéo : {path_out}")
    current = ""
    last = result.frames[-1].index if result.frames else -1
    try:
        for index, frame in iter_frames(path_in, step=1):
            if index > last + result.step:
                break
            current = labels.get(index, current)
            writer.write(annotate_frame(frame, result.roi, current) if current else frame)
    finally:
        writer.release()
    return path_out


# ----------------------------------------------------------------------
# Vidéo de démonstration
# ----------------------------------------------------------------------
def build_demo_video(image_paths: Sequence[str | Path], path_out: str | Path, frame_size: tuple[int, int] = (480, 360),
                     vehicle_size: int = 200, seconds_per_image: float = 1.5, fps: float = 10.0,
                     background: int = 128) -> Box:
    """Fabrique une vidéo où les images données défilent, toujours au même endroit.

    Sert à démontrer et à tester le traitement vidéo sans vidéo réelle : chaque
    image (par exemple une image du jeu de test) est agrandie et posée au centre
    d'un fond gris, pendant `seconds_per_image` secondes. Renvoie la ROI
    (gauche, haut, droite, bas) où se trouve le véhicule.
    """
    if not image_paths:
        raise VideoInputError("Aucune image fournie pour la vidéo de démonstration.")
    width, height = frame_size
    if vehicle_size > min(width, height):
        raise VideoInputError("Le véhicule ne tient pas dans la trame.")
    left, top = (width - vehicle_size) // 2, (height - vehicle_size) // 2
    box = (left, top, left + vehicle_size, top + vehicle_size)
    path_out = Path(path_out)
    path_out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise VideoInputError(f"Impossible d'écrire la vidéo : {path_out}")
    try:
        n_per_image = max(1, round(seconds_per_image * fps))
        for p in image_paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise VideoInputError(f"Image illisible : {p}")
            frame = np.full((height, width, 3), background, np.uint8)
            frame[top:top + vehicle_size, left:left + vehicle_size] = cv2.resize(
                img, (vehicle_size, vehicle_size), interpolation=cv2.INTER_LINEAR)
            for _ in range(n_per_image):
                writer.write(frame)
    finally:
        writer.release()
    return box
