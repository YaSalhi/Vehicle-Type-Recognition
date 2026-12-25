"""Tests du système complet (T14) : un test par critère d'acceptation de `docs/project_specification.md`.

Ces tests passent par ce qu'un utilisateur lance réellement (scripts en sous-processus,
application Streamlit, fichiers publiés) ; les tests unitaires de chaque module sont
dans les autres fichiers. Compte rendu : `docs/rapport_tests.md`.
"""

import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.application import classify_image, get_predictor, read_image
from src.data import load_class_mapping
from src.features.dct_extractor import DCTExtractor
from src.preprocessing import load_and_preprocess
from src.utils import FINAL_MODEL_PATH, METRICS_DIR, PREDICTIONS_DIR, PROJECT_ROOT, RAW_DATASET_DIR, SPLITS_CSV

modele_final = pytest.mark.skipif(not FINAL_MODEL_PATH.is_file(), reason="modèle final absent")
images_brutes = pytest.mark.skipif(not RAW_DATASET_DIR.is_dir(), reason="images brutes absentes")

SCRIPTS = ["prepare_dataset.py", "train_model.py", "evaluate_model.py", "predict_image.py",
           "run_application.py", "run_webcam.py"]


def run_script(name: str, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / name), *args], cwd=PROJECT_ROOT,
                          capture_output=True, text=True, encoding="utf-8", env=env, timeout=timeout)


@pytest.fixture(scope="module")
def test_rows() -> pd.DataFrame:
    """Deux images de test par classe (une bien classée, une erreur si possible), présentes sur le disque."""
    df = pd.read_csv(PREDICTIONS_DIR / "predictions_test.csv")
    df = df[df["path"].map(lambda p: (RAW_DATASET_DIR / p).is_file())]
    if df.empty:
        pytest.skip("images brutes absentes")
    rows = pd.concat([df[df["correct"]].groupby("vraie").head(1), df[~df["correct"]].groupby("vraie").head(1)])
    return rows.reset_index(drop=True)


# ----------------------------------------------------------------------
# Critère 1 : un utilisateur fournit une image et obtient une classe prédite
# ----------------------------------------------------------------------
@modele_final
@images_brutes
def test_critere1_ligne_de_commande(test_rows):
    paths = [str(RAW_DATASET_DIR / p) for p in test_rows["path"]]
    out = run_script("predict_image.py", *paths, "--json")
    assert out.returncode == 0, out.stderr
    lines = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
    assert [d["class_name"] for d in lines] == list(test_rows["predite"])
    for d in lines:
        assert set(d["scores"]) == set(load_class_mapping())
        assert d["probabilities"] is None  # scores SVM, pas des probabilités


@modele_final
def test_critere1_image_quelconque_et_erreur_lisible(tmp_path):
    """Une photo d'une autre taille et d'un autre format donne une classe ; un fichier absent donne un message clair."""
    img = tmp_path / "photo.png"
    Image.fromarray(np.random.default_rng(3).integers(0, 256, (480, 640, 3), dtype=np.uint8)).save(img)
    out = run_script("predict_image.py", str(img))
    assert out.returncode == 0, out.stderr
    assert re.search(r": (" + "|".join(load_class_mapping()) + r") ", out.stdout)
    absent = run_script("predict_image.py", str(tmp_path / "absente.jpg"))
    assert absent.returncode != 0


@modele_final
def test_critere1_application_prete():
    out = run_script("run_application.py", "--check")
    assert out.returncode == 0, out.stdout + out.stderr


# ----------------------------------------------------------------------
# Critère 2 : même prétraitement et même extracteur DCT qu'à l'entraînement
# ----------------------------------------------------------------------
@modele_final
@images_brutes
def test_critere2_meme_vecteur_de_caracteristiques(test_rows):
    predictor = get_predictor(FINAL_MODEL_PATH)
    dct = predictor.pipeline.named_steps["dct"]
    # l'application appelle le module partagé, pas une réimplémentation
    assert type(dct) is DCTExtractor
    reference = DCTExtractor(method=dct.method, n_coeffs=dct.n_coeffs, block_size=dct.block_size)
    for rel in test_rows["path"]:
        path = RAW_DATASET_DIR / rel
        train_input = load_and_preprocess(path)[None]  # chemin de l'entraînement
        app_input = classify_image(read_image(path), predictor).model_input[None, ..., None]  # chemin de l'application
        np.testing.assert_array_equal(app_input, train_input)
        np.testing.assert_array_equal(dct.transform(app_input), reference.fit_transform(train_input))


# ----------------------------------------------------------------------
# Critère 3 : résultats calculés sur un ensemble de test isolé
# ----------------------------------------------------------------------
def test_critere3_test_isole_et_resultats_coherents():
    split = pd.read_csv(SPLITS_CSV)
    by_set = {s: set(g["path"]) for s, g in split.groupby("split")}
    assert set(by_set) == {"train", "val", "test"}
    assert not by_set["test"] & (by_set["train"] | by_set["val"])
    preds = pd.read_csv(PREDICTIONS_DIR / "predictions_test.csv")
    assert set(preds["path"]) == by_set["test"]  # les prédictions publiées portent exactement sur le test
    accuracy = preds["correct"].mean()
    final = pd.read_csv(METRICS_DIR / "resultats_finaux_synthese.csv")
    published = final.loc[final["mesure"] == "test", "précision (%)"].iloc[-1]
    assert round(100 * accuracy, 2) == pytest.approx(published, abs=0.01)


@modele_final
def test_critere3_modele_entraine_sur_train_seulement():
    info = get_predictor(FINAL_MODEL_PATH).info
    n_train = int((pd.read_csv(SPLITS_CSV)["split"] == "train").sum())
    assert f"{n_train:,}".replace(",", " ") in info["entraine_sur"]
    assert get_predictor(FINAL_MODEL_PATH).pipeline.named_steps["svm"].shape_fit_[0] == n_train


# ----------------------------------------------------------------------
# Critère 4 : expériences et paramètres traçables
# ----------------------------------------------------------------------
@modele_final
def test_critere4_tracabilite():
    lines = (PROJECT_ROOT / "results" / "logs" / "experiments.jsonl").read_text(encoding="utf-8").splitlines()
    runs = [json.loads(line) for line in lines if line.strip()]
    assert len(runs) >= 10
    for r in runs:
        assert {"date", "experience", "dct_method", "n_coeffs", "kernel", "C", "gamma", "val_accuracy"} <= set(r)
    info = get_predictor(FINAL_MODEL_PATH).info
    cfg = info["pipeline"]
    final = pd.read_csv(METRICS_DIR / "resultats_finaux_synthese.csv")
    retained = final.loc[final["mesure"] == "test", "configuration"].iloc[-1]
    assert retained == f"{cfg['dct_method']} n={cfg['n_coeffs']}, C={cfg['C']:g}, gamma={cfg['gamma']:g}"
    log = (PROJECT_ROOT / "docs" / "decision_log.md").read_text(encoding="utf-8")
    for decision in info["decisions"]:
        assert f"| {decision} |" in log


# ----------------------------------------------------------------------
# Critère 5 : instructions de reproduction présentes et exécutables
# ----------------------------------------------------------------------
@pytest.mark.parametrize("script", SCRIPTS)
def test_critere5_scripts_documentes(script):
    out = run_script(script, "--help")
    assert out.returncode == 0, out.stderr
    assert "usage" in out.stdout.lower()


def test_critere5_readme_cite_des_commandes_existantes():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    cited = set(re.findall(r"scripts/(\w+\.py)", readme))
    assert {"prepare_dataset.py", "train_model.py", "evaluate_model.py", "predict_image.py",
            "run_application.py"} <= cited
    for name in cited:
        assert (PROJECT_ROOT / "scripts" / name).is_file(), name


def test_critere5_dependances_figees():
    lines = [l.strip() for l in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    packages = [l for l in lines if l and not l.startswith("#")]
    assert packages and all("==" in l for l in packages)
    names = {l.split("==")[0].lower() for l in packages}
    # la version minimale de Python annoncée dans le README est compatible avec les dépendances installées
    from importlib.metadata import PackageNotFoundError, metadata

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    announced = tuple(int(x) for x in re.search(r"Python (3\.\d+) ou plus récent", readme).group(1).split("."))
    for name in names:
        try:
            spec = metadata(name).get("Requires-Python") or ""
        except PackageNotFoundError:
            continue
        m = re.search(r">=\s*(3\.\d+)", spec)
        if m:
            assert announced >= tuple(int(x) for x in m.group(1).split(".")), (name, spec)
    assert {"numpy", "scipy", "scikit-learn", "pillow", "opencv-python", "pandas", "streamlit"} <= names


# ----------------------------------------------------------------------
# Critère 6 : les limites sont dites, la classification n'est pas présentée comme une détection
# ----------------------------------------------------------------------
@modele_final
def test_critere6_application_annonce_ses_limites():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
    text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "pas détection" in text or "ni détection" in text
    assert "pas des probabilités" in text
