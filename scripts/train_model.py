"""Entraîne un pipeline DCT + SVM sur train et l'évalue sur val.

Usage :
    python scripts/train_model.py                          # configuration retenue (D004, D005)
    python scripts/train_model.py --n-coeffs 80 --C 10 --gamma 0.01
    python scripts/train_model.py --method block --n-coeffs 2 --gamma scale
    python scripts/train_model.py --output models/experiments/essai.joblib

Le modèle est enregistré dans models/experiments/ (non versionné), avec sa
fiche JSON, et l'essai est ajouté à results/logs/experiments.jsonl.

Règles du protocole (chapitre 4, section 4.6) :
- l'ensemble test n'est jamais chargé ici : l'évaluer relève de
  scripts/evaluate_model.py --split test, une seule fois par configuration ;
- le script n'écrit jamais dans models/trained/ : le modèle final approuvé
  est produit par notebooks/05_model_evaluation.ipynb ;
- un modèle existant n'est pas écrasé, sauf avec --overwrite.

Prérequis : python scripts/prepare_dataset.py --export
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_class_mapping, load_processed  # noqa: E402
from src.features import DCT_METHODS  # noqa: E402
from src.models import (  # noqa: E402
    MODELS_EXPERIMENTS,
    RESULTS_LOGS,
    RETAINED_CONFIG,
    SVM_KERNELS,
    describe_pipeline,
    evaluate,
    save_pipeline,
    train_pipeline,
)
from src.models.model_trainer import _log  # noqa: E402

TRAINED_DIR = PROJECT_ROOT / "models" / "trained"


def _console_safe() -> None:
    """Évite un plantage si la console ne sait pas afficher un caractère (Windows, sortie redirigée)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def _gamma(value: str) -> float | str:
    if value in ("scale", "auto"):
        return value
    try:
        g = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"gamma doit être un nombre, 'scale' ou 'auto' (reçu : {value!r})")
    if g <= 0:
        raise argparse.ArgumentTypeError("gamma doit être strictement positif")
    return g


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entraîne un pipeline DCT + SVM sur train et l'évalue sur val.")
    p.add_argument("--method", choices=DCT_METHODS, default=RETAINED_CONFIG["method"], help="DCT globale ou par blocs")
    p.add_argument("--n-coeffs", type=int, default=RETAINED_CONFIG["n_coeffs"],
                   help="coefficients zigzag conservés (par bloc pour --method block)")
    p.add_argument("--block-size", type=int, default=8, help="taille des blocs pour --method block")
    p.add_argument("--kernel", choices=SVM_KERNELS, default=RETAINED_CONFIG["kernel"])
    p.add_argument("--C", type=float, default=RETAINED_CONFIG["C"])
    p.add_argument("--gamma", type=_gamma, default=RETAINED_CONFIG["gamma"], help="nombre, 'scale' ou 'auto'")
    p.add_argument("--no-standardize", action="store_true", help="sans StandardScaler (pour mesurer son effet)")
    p.add_argument("--output", type=Path, help="fichier .joblib (par défaut : models/experiments/<configuration>.joblib)")
    p.add_argument("--overwrite", action="store_true", help="remplacer un modèle existant")
    p.add_argument("--no-log", action="store_true", help="ne pas écrire dans results/logs/experiments.jsonl")
    return p.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> dict:
    config = {"method": args.method, "n_coeffs": args.n_coeffs, "kernel": args.kernel, "C": args.C, "gamma": args.gamma}
    if args.method == "block":
        config["block_size"] = args.block_size
    if args.no_standardize:
        config["standardize"] = False
    return config


def default_output(config: dict) -> Path:
    parts = [config["method"], f"n{config['n_coeffs']}"]
    if config["method"] == "block":
        parts.append(f"b{config['block_size']}")
    parts += [config["kernel"], f"C{config['C']:g}", f"g{config['gamma']:g}" if isinstance(config["gamma"], float)
              else f"g{config['gamma']}"]
    if config.get("standardize") is False:
        parts.append("sans-std")
    return MODELS_EXPERIMENTS / ("dct_svm_" + "_".join(parts) + ".joblib")


def main(argv=None, log_dir: Path | None = RESULTS_LOGS) -> int:
    _console_safe()
    args = parse_args(argv)
    config = config_from_args(args)
    output = (args.output or default_output(config)).resolve()

    if TRAINED_DIR.resolve() in output.parents:
        print(f"Refus : {output} est dans models/trained/, réservé au modèle final approuvé "
              "(produit par notebooks/05_model_evaluation.ipynb).", file=sys.stderr)
        return 2
    if output.exists() and not args.overwrite:
        print(f"Refus : {output} existe déjà. Ajouter --overwrite pour le remplacer.", file=sys.stderr)
        return 2

    try:
        X_tr, y_tr = load_processed("train")
        X_va, y_va = load_processed("val")
    except FileNotFoundError as e:
        print(f"{e}\nLancer d'abord : python scripts/prepare_dataset.py --export", file=sys.stderr)
        return 1

    retained = all(config.get(k) == v for k, v in RETAINED_CONFIG.items()) and config.get("standardize", True)
    print("Configuration :", config, "(retenue, D004/D005)" if retained else "")
    pipe, fit_time = train_pipeline(X_tr, y_tr, **config)
    n_support = int(pipe.named_steps["svm"].n_support_.sum())
    tr, va = evaluate(pipe, X_tr, y_tr), evaluate(pipe, X_va, y_va)
    print(f"Entraîné sur train ({len(y_tr)} images) en {fit_time:.2f} s ; {n_support} vecteurs de support")
    print(f"Précision train : {tr['accuracy']:.2%}")
    print(f"Précision val   : {va['accuracy']:.2%}  (F1 macro {va['f1_macro']:.3f}, {len(y_va)} images)")

    save_pipeline(pipe, output, load_class_mapping(), extra={
        "statut": "expérience (models/experiments/), non approuvée",
        "entraine_sur": f"train ({len(y_tr)} images, data/metadata/dataset_split.csv)",
        "configuration_retenue": bool(retained),
        "resultats": {"train_accuracy": round(tr["accuracy"], 4), "val_accuracy": round(va["accuracy"], 4),
                      "val_f1_macro": round(va["f1_macro"], 4)},
        "produit_par": "scripts/train_model.py",
    })
    print(f"Modèle enregistré : {output} (+ fiche {output.with_suffix('.json').name})")

    if not args.no_log and log_dir is not None:
        _log(log_dir, {"date": datetime.now().isoformat(timespec="seconds"), "experience": "scripts/train_model.py",
                       "n_train": len(y_tr), "n_val": len(y_va), **describe_pipeline(pipe), "n_support": n_support,
                       "train_accuracy": tr["accuracy"], "val_accuracy": va["accuracy"], "val_f1_macro": va["f1_macro"],
                       "fit_time_s": round(fit_time, 3), "modele": str(output)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
