"""Robustesse du modèle final à des perturbations contrôlées des images de test.

Utilisation (depuis la racine du projet, images brutes et modèle final présents) :
    python scripts/evaluate_robustness.py

Chaque perturbation est appliquée à l'image brute (100 × 100, RGB), avant le prétraitement
commun, comme le ferait une autre prise de vue. Le modèle n'est pas modifié et aucun choix
n'est fait d'après ces résultats : l'ensemble de test sert seulement à mesurer.

Écrit :
- results/metrics/robustesse_test.csv : précision et IC 95 % pour chaque perturbation ;
- report/figures/robustesse_test.png : figure du chapitre 6.

Ces perturbations simulent quelques effets d'un changement de caméra (cadrage, éclairage,
netteté, compression), mais pas un autre point de vue ni un autre décor : elles ne remplacent
pas un test sur un autre dataset.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageEnhance, ImageFilter, ImageOps  # noqa: E402

from src.data import load_splits  # noqa: E402
from src.evaluation import wilson_interval  # noqa: E402
from src.models import load_predictor  # noqa: E402
from src.utils import FINAL_MODEL_PATH, METRICS_DIR, RAW_DATASET_DIR, REPORT_FIGURES_DIR, SPLITS_CSV  # noqa: E402

SEED = 42


def shift(img: Image.Image, fx: float, fy: float) -> Image.Image:
    """Décale le contenu d'une fraction de la taille ; les bords sont prolongés (pas de bande noire)."""
    w, h = img.size
    dx, dy = round(fx * w), round(fy * h)
    arr = np.asarray(img)
    pad = max(abs(dx), abs(dy))
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    top, left = pad - dy, pad - dx
    return Image.fromarray(padded[top:top + h, left:left + w])


def zoom(img: Image.Image, factor: float) -> Image.Image:
    """factor > 1 : le véhicule est agrandi (recadrage serré) ; < 1 : il est réduit (bords prolongés)."""
    w, h = img.size
    if factor >= 1:
        cw, ch = round(w / factor), round(h / factor)
        left, top = (w - cw) // 2, (h - ch) // 2
        return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BILINEAR)
    small = img.resize((round(w * factor), round(h * factor)), Image.BILINEAR)
    arr = np.asarray(small)
    py, px = h - arr.shape[0], w - arr.shape[1]
    arr = np.pad(arr, ((py // 2, py - py // 2), (px // 2, px - px // 2), (0, 0)), mode="edge")
    return Image.fromarray(arr)


def rotate(img: Image.Image, degrees: float) -> Image.Image:
    """Rotation autour du centre ; les coins découverts prennent la couleur moyenne du bord (pas de noir)."""
    arr = np.asarray(img)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    fill = tuple(int(v) for v in border.mean(axis=0))
    return img.rotate(degrees, resample=Image.BILINEAR, fillcolor=fill)


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def noise(img: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img).astype(np.float32) + rng.normal(0, sigma, (img.height, img.width, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def perturbations(rng: np.random.Generator) -> list[tuple[str, str, callable]]:
    """(famille, libellé, fonction image → image)."""
    return [
        ("Référence", "aucune", lambda im: im),
        ("Géométrie", "symétrie horizontale", ImageOps.mirror),
        ("Géométrie", "décalage 5 %", lambda im: shift(im, 0.05, 0.0)),
        ("Géométrie", "décalage 10 %", lambda im: shift(im, 0.10, 0.0)),
        ("Géométrie", "décalage 20 %", lambda im: shift(im, 0.20, 0.0)),
        ("Géométrie", "zoom × 1,2", lambda im: zoom(im, 1.2)),
        ("Géométrie", "zoom × 0,8", lambda im: zoom(im, 0.8)),
        ("Géométrie", "rotation 5°", lambda im: rotate(im, 5)),
        ("Géométrie", "rotation 15°", lambda im: rotate(im, 15)),
        ("Éclairage", "luminosité × 0,6", lambda im: ImageEnhance.Brightness(im).enhance(0.6)),
        ("Éclairage", "luminosité × 1,4", lambda im: ImageEnhance.Brightness(im).enhance(1.4)),
        ("Éclairage", "contraste × 0,6", lambda im: ImageEnhance.Contrast(im).enhance(0.6)),
        ("Qualité", "flou (rayon 1)", lambda im: im.filter(ImageFilter.GaussianBlur(1))),
        ("Qualité", "flou (rayon 2)", lambda im: im.filter(ImageFilter.GaussianBlur(2))),
        ("Qualité", "JPEG qualité 20", lambda im: jpeg(im, 20)),
        ("Qualité", "bruit gaussien σ = 15", lambda im: noise(im, 15, rng)),
    ]


def main() -> int:
    if not FINAL_MODEL_PATH.is_file() or not RAW_DATASET_DIR.is_dir():
        print("Modèle final ou images brutes absents : rien à faire.")
        return 1
    predictor = load_predictor(FINAL_MODEL_PATH)
    split = load_splits(SPLITS_CSV, RAW_DATASET_DIR)
    test = split[split["split"] == "test"].reset_index(drop=True)
    images = [Image.open(p).convert("RGB") for p in test["path"]]
    truth = test["label"].to_numpy()
    rng = np.random.default_rng(SEED)

    rows = []
    for family, name, fn in perturbations(rng):
        pred = np.array([r.class_name for r in predictor.predict_batch([fn(im) for im in images])])
        n_ok, n = int((pred == truth).sum()), len(truth)
        low, high = wilson_interval(n_ok, n)
        rows.append({"famille": family, "perturbation": name, "n": n, "n_correct": n_ok,
                     "precision": n_ok / n, "ic95_bas": low, "ic95_haut": high})
        print(f"{name:<24} {100 * n_ok / n:5.1f} %")
    df = pd.DataFrame(rows)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(METRICS_DIR / "robustesse_test.csv", index=False)

    ref = df.loc[0, "precision"]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    colors = {"Référence": "#555555", "Géométrie": "#e63946", "Éclairage": "#f4a261", "Qualité": "#2a6f97"}
    y = np.arange(len(df))[::-1]
    ax.barh(y, 100 * df["precision"], color=[colors[f] for f in df["famille"]],
            xerr=[100 * (df["precision"] - df["ic95_bas"]), 100 * (df["ic95_haut"] - df["precision"])],
            error_kw={"elinewidth": 0.8, "capsize": 2})
    ax.axvline(100 * ref, color="black", linestyle="--", linewidth=0.8)
    ax.set_yticks(y, df["perturbation"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("précision sur les 720 images de test (%), IC 95 %")
    ax.set_title("Robustesse du modèle final à des perturbations des images de test")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, colors.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8)
    fig.tight_layout()
    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT_FIGURES_DIR / "robustesse_test.png", dpi=150)
    plt.close(fig)
    print("Écrit :", METRICS_DIR / "robustesse_test.csv", "et", REPORT_FIGURES_DIR / "robustesse_test.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
