"""Évalue un pipeline DCT + SVM enregistré sur un ou plusieurs ensembles.

Usage :
    python scripts/evaluate_model.py                       # modèle final, sur val
    python scripts/evaluate_model.py --split train val
    python scripts/evaluate_model.py --model models/experiments/essai.joblib
    python scripts/evaluate_model.py --split test          # voir l'avertissement ci-dessous
    python scripts/evaluate_model.py --output results/evaluations/essai

Affiche, pour chaque ensemble : précision avec intervalle de confiance à 95 %
(Wilson), F1 macro, métriques par classe, matrice de confusion et principales
confusions. Avec --output, écrit aussi les tableaux (CSV) et les matrices de
confusion (PNG) dans ce dossier, sans écraser de fichier existant (sauf --overwrite).

Ensemble test : il est réservé à l'évaluation finale, faite une seule fois par
configuration (chapitre 4, section 4.6). Ne jamais choisir ou modifier un
paramètre d'après le résultat sur test.

Prérequis : python scripts/prepare_dataset.py --export
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.data import load_processed  # noqa: E402
from src.evaluation import (  # noqa: E402
    classification_metrics,
    compute_confusion,
    per_class_metrics,
    plot_confusion,
    top_confusions,
)
from src.models import DEFAULT_MODEL_PATH, VehiclePredictor  # noqa: E402

SPLITS = ("train", "val", "test")


def _console_safe() -> None:
    """Évite un plantage si la console ne sait pas afficher un caractère (Windows, sortie redirigée)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Évalue un pipeline DCT + SVM enregistré.")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="pipeline .joblib (par défaut : modèle final)")
    p.add_argument("--split", nargs="+", choices=SPLITS, default=["val"], help="ensemble(s) à évaluer (par défaut : val)")
    p.add_argument("--output", type=Path, help="dossier où écrire les tableaux et les figures")
    p.add_argument("--overwrite", action="store_true", help="remplacer les fichiers existants dans --output")
    return p.parse_args(argv)


def evaluate_split(predictor: VehiclePredictor, split: str) -> dict:
    """Prédit un ensemble prétraité et calcule toutes les métriques."""
    X, y = load_processed(split)
    y_pred = predictor.pipeline.predict(X)
    names = predictor.class_names
    return {
        "global": {"ensemble": split, **classification_metrics(y, y_pred)},
        "par_classe": per_class_metrics(y, y_pred, names),
        "confusion": compute_confusion(y, y_pred, names),
    }


def print_report(split: str, res: dict) -> None:
    m = res["global"]
    print(f"\n=== {split} ({m['n']} images) ===")
    print(f"Précision : {m['accuracy']:.2%}  ({m['n_correct']}/{m['n']}, "
          f"IC 95 % : {m['accuracy_ic95_bas']:.1%} – {m['accuracy_ic95_haut']:.1%})")
    print(f"F1 macro : {m['f1_macro']:.3f}   précision équilibrée : {m['balanced_accuracy']:.2%}")
    print("\nPar classe :")
    print(res["par_classe"].round(3).to_string(index=False))
    print("\nMatrice de confusion (lignes : vraie classe, colonnes : classe prédite) :")
    print(res["confusion"].to_string())
    top = top_confusions(res["confusion"], k=5)
    top = top[top["nombre"] > 0]
    if len(top):
        print("\nConfusions les plus fréquentes :")
        for _, r in top.iterrows():
            print(f"  {r['vraie']} -> {r['prédite']} : {r['nombre']}")


def write_outputs(results: dict, output: Path, overwrite: bool, model: Path) -> list[Path]:
    planned = {output / "metriques.csv": None}
    for split in results:
        planned[output / f"par_classe_{split}.csv"] = None
        planned[output / f"confusion_{split}.csv"] = None
        planned[output / f"confusion_{split}.png"] = None
    existing = [p for p in planned if p.exists()]
    if existing and not overwrite:
        raise FileExistsError("Fichiers déjà présents (ajouter --overwrite) : " + ", ".join(p.name for p in existing))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([r["global"] for r in results.values()]).assign(modele=str(model))
    summary.to_csv(output / "metriques.csv", index=False)
    for split, r in results.items():
        r["par_classe"].to_csv(output / f"par_classe_{split}.csv", index=False)
        r["confusion"].to_csv(output / f"confusion_{split}.csv")
        acc = r["global"]["accuracy"]
        plot_confusion(r["confusion"], f"{split} ({r['global']['n']} images) : {acc:.1%}", output / f"confusion_{split}.png")
        plt.close("all")
    return list(planned)


def main(argv=None) -> int:
    _console_safe()
    args = parse_args(argv)
    splits = list(dict.fromkeys(args.split))  # sans doublon, ordre conservé
    try:
        predictor = VehiclePredictor.load(args.model)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1

    print(f"Modèle : {args.model}")
    if predictor.info.get("pipeline"):
        print("Configuration :", predictor.info["pipeline"])
    if "test" in splits:
        print("\nAttention : l'ensemble test est réservé à l'évaluation finale (une seule fois par configuration). "
              "Ne choisir aucun paramètre d'après ce résultat.")

    results = {}
    for split in splits:
        try:
            results[split] = evaluate_split(predictor, split)
        except FileNotFoundError as e:
            print(f"{e}\nLancer d'abord : python scripts/prepare_dataset.py --export", file=sys.stderr)
            return 1
        print_report(split, results[split])

    if args.output:
        try:
            written = write_outputs(results, args.output, args.overwrite, args.model)
        except FileExistsError as e:
            print(f"\nRefus : {e}", file=sys.stderr)
            return 2
        print(f"\n{len(written)} fichiers écrits dans {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
