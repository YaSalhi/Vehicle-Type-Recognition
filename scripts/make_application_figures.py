"""Figures du chapitre 5 (application), produites avec le code de l'application.

Utilisation (depuis la racine du projet, images brutes et modèle final présents) :
    python scripts/make_application_figures.py

Écrit dans report/figures/ :
- application_chaine_image.png : image du test, ROI, entrée 64 × 64 vue par le modèle, scores ;
- application_hesitation.png : taux d'erreur selon l'écart entre les deux meilleurs scores (validation) ;
- application_video_demo.png : trames de la vidéo de démonstration et classe prédite à chaque trame analysée.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.application import (  # noqa: E402
    HESITATION_MARGIN,
    build_demo_video,
    classify_image,
    classify_video,
    draw_roi,
    get_predictor,
    read_frame,
    read_image,
    roi_from_fractions,
)
from src.data import load_processed  # noqa: E402
from src.utils import FINAL_MODEL_PATH, PREDICTIONS_DIR, RAW_DATASET_DIR, REPORT_FIGURES_DIR  # noqa: E402

COLOR = "#2a6f97"
HIGHLIGHT = "#e63946"


def figure_image_chain(predictor, out: Path) -> None:
    df = pd.read_csv(PREDICTIONS_DIR / "predictions_test.csv")
    row = df[(df["vraie"] == "pickup") & df["correct"]].iloc[0]
    image = read_image(RAW_DATASET_DIR / row["path"])
    roi = roi_from_fractions(image.size, 0.05, 0.05, 0.95, 0.95)
    result = classify_image(image, predictor, roi=roi, top_k=6)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), gridspec_kw={"width_ratios": [1, 1, 1, 1.6]})
    axes[0].imshow(image)
    axes[0].set_title(f"1. Image fournie ({image.width} × {image.height})")
    axes[1].imshow(draw_roi(image, roi))
    axes[1].set_title("2. Zone d'intérêt (ROI)")
    axes[2].imshow(result.model_input, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[2].set_title("3. Entrée du modèle (64 × 64)")
    for ax in axes[:3]:
        ax.axis("off")
    names, scores = zip(*result.ranking)
    colors = [HIGHLIGHT if n == result.class_name else COLOR for n in names]
    axes[3].barh(names[::-1], scores[::-1], color=colors[::-1])
    axes[3].axvline(0, color="black", linewidth=0.6)
    axes[3].set_title(f"4. Scores SVM : « {result.class_name} » (écart {result.margin:.2f})")
    axes[3].set_xlabel("score de décision (pas une probabilité)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def figure_hesitation(predictor, out: Path) -> dict:
    X, y = load_processed("val")
    scores = predictor.pipeline.decision_function(X)
    pred = predictor.pipeline.predict(X)
    top2 = np.sort(scores, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    error = pred != y
    edges = np.array([0, 0.5, 1.0, 1.5, np.inf])
    labels = ["0 – 0,5", "0,5 – 1", "1 – 1,5", "≥ 1,5"]
    bins = np.digitize(margin, edges[1:-1])
    rates = [error[bins == i].mean() if (bins == i).any() else 0 for i in range(len(labels))]
    counts = [(bins == i).sum() for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(7, 3.4))
    colors = [HIGHLIGHT if edges[i + 1] <= HESITATION_MARGIN else COLOR for i in range(len(labels))]
    bars = ax.bar(labels, [100 * r for r in rates], color=colors)
    for bar, n in zip(bars, counts):
        ax.annotate(f"n = {n}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom",
                    fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_xlabel("écart entre les deux meilleurs scores (rouge : hésitation signalée)")
    ax.set_ylabel("images mal classées (%)")
    ax.set_title("Taux d'erreur selon l'écart des scores (validation, 720 images)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    flagged = margin < HESITATION_MARGIN
    return {"signalees": int(flagged.sum()), "erreurs_signalees": int(error[flagged].sum()),
            "erreurs_totales": int(error.sum())}


def figure_video(predictor, out: Path) -> None:
    df = pd.read_csv(PREDICTIONS_DIR / "predictions_test.csv")
    chosen = df[df["correct"]].groupby("vraie").head(1)
    video = Path(tempfile.gettempdir()) / "vtr_figure_demo.mp4"
    box = build_demo_video([RAW_DATASET_DIR / p for p in chosen["path"]], video)
    result = classify_video(video, predictor, roi=box, step=5, smoothing_window=5)
    expected = list(chosen["vraie"])

    fig = plt.figure(figsize=(12, 4.4))
    grid = fig.add_gridspec(2, 6, height_ratios=[1.1, 1])
    per_image = result.info.n_frames // len(expected)
    for i in range(6):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(read_frame(video, i * per_image + per_image // 2)[..., ::-1])
        ax.set_title(f"trame {i * per_image + per_image // 2} : {expected[i]}", fontsize=9)
        ax.axis("off")
    ax = fig.add_subplot(grid[1, :])
    classes = sorted(set(expected))
    t = [f.time_s for f in result.frames]
    ax.step(t, [classes.index(f.class_name) for f in result.frames], where="post", color=COLOR, label="trame seule")
    ax.step(t, [classes.index(f.smoothed) + 0.12 for f in result.frames], where="post", color=HIGHLIGHT,
            label="après vote sur 5 prédictions")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("temps (s)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Classe prédite au fil de la vidéo de démonstration (une trame analysée sur 5)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    if not FINAL_MODEL_PATH.is_file() or not RAW_DATASET_DIR.is_dir():
        print("Modèle final ou images brutes absents : rien à faire.")
        return 1
    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    predictor = get_predictor(FINAL_MODEL_PATH)
    figure_image_chain(predictor, REPORT_FIGURES_DIR / "application_chaine_image.png")
    stats = figure_hesitation(predictor, REPORT_FIGURES_DIR / "application_hesitation.png")
    figure_video(predictor, REPORT_FIGURES_DIR / "application_video_demo.png")
    print("Figures écrites dans", REPORT_FIGURES_DIR)
    print("Validation : {signalees} images signalées, {erreurs_signalees} des {erreurs_totales} erreurs".format(**stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
