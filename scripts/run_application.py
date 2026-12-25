"""Lance l'application Streamlit de démonstration.

Usage :
    python scripts/run_application.py                 # ouvre http://localhost:8501
    python scripts/run_application.py --port 8502
    python scripts/run_application.py --headless      # sans ouvrir le navigateur
    python scripts/run_application.py --check         # vérifie seulement que tout est prêt

Équivaut à `streamlit run app.py`, avec une vérification préalable : modèle
présent et Streamlit installé.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config  # noqa: E402

APP = PROJECT_ROOT / "app.py"


def check_ready() -> list[str]:
    """Liste des problèmes empêchant de lancer l'application (vide si tout est prêt)."""
    problems = []
    if importlib.util.find_spec("streamlit") is None:
        problems.append("Streamlit n'est pas installé : pip install -r requirements.txt")
    model = load_config().model_path
    if not Path(model).is_file():
        problems.append(f"Modèle introuvable : {model} (produit par notebooks/05_model_evaluation.ipynb)")
    if not APP.is_file():
        problems.append(f"Fichier introuvable : {APP}")
    return problems


def build_command(port: int, headless: bool) -> list[str]:
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.port", str(port),
           "--browser.gatherUsageStats", "false"]
    if headless:
        cmd += ["--server.headless", "true"]
    return cmd


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Lance l'application de reconnaissance du type de véhicule.")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--headless", action="store_true", help="ne pas ouvrir le navigateur")
    p.add_argument("--check", action="store_true", help="vérifier l'installation sans lancer l'application")
    args = p.parse_args(argv)

    problems = check_ready()
    for msg in problems:
        print("Problème :", msg, file=sys.stderr)
    if problems:
        return 1
    if args.check:
        print("Prêt : modèle présent, Streamlit installé.")
        return 0
    cmd = build_command(args.port, args.headless)
    print("Lancement :", " ".join(cmd[2:]))
    return subprocess.call(cmd, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    sys.exit(main())
