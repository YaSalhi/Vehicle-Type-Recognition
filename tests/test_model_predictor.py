"""Tests du module de prédiction (src/models/model_predictor.py)."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV

from src.data import PROJECT_ROOT, load_class_mapping
from src.models import (
    DEFAULT_MODEL_PATH,
    Prediction,
    VehiclePredictor,
    build_pipeline,
    load_predictor,
    predict_image,
    save_pipeline,
)
from src.models.model_predictor import main
from src.preprocessing import preprocess_image

CLASSES = ["haut", "milieu", "bas"]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "Dataset_Vehicles"
PREDICTIONS_TEST = PROJECT_ROOT / "results" / "predictions" / "predictions_test.csv"


def toy_images(n_per_class=12, size=64, seed=0):
    """Images uint8 brutes ; chaque classe a une bande claire à une hauteur différente."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for k in range(len(CLASSES)):
        imgs = (rng.random((n_per_class, size, size)) * 50).astype(np.uint8)
        imgs[:, k * size // 4:(k + 1) * size // 4, :] += 180
        X.append(imgs)
        y += [k] * n_per_class
    return np.concatenate(X), np.array(y)


def fit_toy(calibrated=False):
    raw, y = toy_images()
    X = np.stack([preprocess_image(Image.fromarray(img)) for img in raw])
    pipe = build_pipeline(method="global", n_coeffs=16, C=10.0)
    if calibrated:
        name, svm = pipe.steps[-1]
        pipe.steps[-1] = (name, CalibratedClassifierCV(svm, cv=3, ensemble=False))
    return pipe.fit(X, y)


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("modele") / "toy.joblib"
    return save_pipeline(fit_toy(), path, CLASSES)


@pytest.fixture(scope="module")
def predictor(model_path):
    return load_predictor(model_path)


@pytest.fixture
def sample():
    """Une image brute de la classe « milieu » (indice 1)."""
    raw, _ = toy_images(n_per_class=1, seed=1)
    return raw[1]


# ----------------------------------------------------------------------
# Chargement
# ----------------------------------------------------------------------
def test_charge_les_noms_depuis_la_fiche(predictor):
    assert predictor.class_names == CLASSES
    assert predictor.image_shape == (64, 64)
    assert predictor.info["pipeline"]["n_coeffs"] == 16


def test_noms_de_classes_explicites(model_path):
    p = load_predictor(model_path, class_names=["a", "b", "c"])
    assert p.class_names == ["a", "b", "c"]


def test_sans_fiche_et_nombre_de_classes_different(model_path, tmp_path):
    # Sans fiche, les noms viennent de class_mapping.json (6 classes) : incohérent avec 3 classes.
    copie = tmp_path / "sans_fiche.joblib"
    copie.write_bytes(model_path.read_bytes())
    with pytest.raises(ValueError, match="noms de classes"):
        load_predictor(copie)


def test_modele_absent(tmp_path):
    with pytest.raises(FileNotFoundError, match="05_model_evaluation"):
        load_predictor(tmp_path / "absent.joblib")


def test_pipeline_non_entraine():
    with pytest.raises(ValueError, match="pas entraîné"):
        VehiclePredictor(build_pipeline(), CLASSES)


# ----------------------------------------------------------------------
# Entrées acceptées
# ----------------------------------------------------------------------
def test_memes_entrees_meme_prediction(predictor, sample, tmp_path):
    fichier = tmp_path / "img.png"
    Image.fromarray(sample).save(fichier)
    pretraite = preprocess_image(Image.fromarray(sample))
    entrees = [
        str(fichier),
        fichier,
        Image.fromarray(sample),
        sample,                                   # uint8 (H, W)
        sample[..., None],                        # uint8 (H, W, 1)
        np.repeat(sample[..., None], 3, axis=2),  # uint8 RGB gris
        pretraite,                                # float (H, W, 1)
        pretraite[..., 0],                        # float (H, W)
    ]
    preparees = [predictor.prepare(e) for e in entrees]
    for arr in preparees:
        assert arr.shape == (64, 64, 1) and arr.dtype == np.float32
        np.testing.assert_allclose(arr, pretraite, atol=1e-6)
    resultats = {predictor.predict(e).class_name for e in entrees}
    assert resultats == {"milieu"}


def test_meme_resultat_que_le_pipeline(predictor, sample):
    attendu = predictor.pipeline.predict(preprocess_image(Image.fromarray(sample))[None])[0]
    assert predictor.predict(sample).class_index == attendu


def test_image_couleur_et_ordre_bgr(predictor):
    rng = np.random.default_rng(2)
    rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    bgr = rgb[..., ::-1]
    np.testing.assert_array_equal(predictor.prepare(bgr, bgr=True), predictor.prepare(rgb))
    np.testing.assert_array_equal(predictor.prepare(Image.fromarray(rgb)), predictor.prepare(rgb))
    rgba = np.concatenate([rgb, np.full((64, 64, 1), 255, np.uint8)], axis=2)
    np.testing.assert_array_equal(predictor.prepare(rgba), predictor.prepare(rgb))


def test_image_d_une_autre_taille_est_redimensionnee(predictor, sample):
    grande = Image.fromarray(sample).resize((100, 100))
    assert predictor.prepare(grande).shape == (64, 64, 1)
    assert predictor.prepare(np.asarray(grande)).shape == (64, 64, 1)


@pytest.mark.parametrize(
    "entree, erreur",
    [
        (np.zeros((100, 100), np.float32), ValueError),     # float non prétraité
        (np.full((64, 64, 1), 255.0, np.float32), ValueError),  # float hors de [0, 1]
        (np.zeros((64, 64, 2), np.uint8), ValueError),      # 2 canaux
        (np.zeros((64, 64), np.int64), ValueError),         # type de pixels
        ([[0, 1], [1, 0]], TypeError),                      # liste
    ],
)
def test_entrees_refusees(predictor, entree, erreur):
    with pytest.raises(erreur):
        predictor.predict(entree)


# ----------------------------------------------------------------------
# Résultats
# ----------------------------------------------------------------------
def test_scores_et_resultat(predictor, sample):
    r = predictor.predict(sample)
    assert isinstance(r, Prediction)
    assert list(r.scores) == CLASSES
    assert all(np.isfinite(v) for v in r.scores.values())
    assert r.top(1)[0][0] == r.class_name  # classes bien séparées : le plus haut score est la classe prédite
    assert len(r.top(2)) == 2
    assert r.probabilities is None
    assert json.loads(json.dumps(r.to_dict()))["class_name"] == "milieu"


def test_lot_identique_aux_images_isolees(predictor):
    raw, y = toy_images(n_per_class=3, seed=3)
    lot = predictor.predict_batch(list(raw))
    assert [r.class_index for r in lot] == [predictor.predict(img).class_index for img in raw]
    assert [r.class_index for r in lot] == list(y)
    assert predictor.predict_batch([]) == []


def test_probabilites_si_le_modele_les_fournit(tmp_path, sample):
    path = tmp_path / "proba.joblib"  # pas de fiche : save_pipeline décrit un SVC simple
    joblib.dump(fit_toy(calibrated=True), path)
    r = load_predictor(path, class_names=CLASSES).predict(sample)
    assert r.probabilities is not None
    assert sum(r.probabilities.values()) == pytest.approx(1.0)
    assert r.top(1)[0][0] in CLASSES


def test_raccourci_predict_image(model_path, sample):
    assert predict_image(sample, model_path=model_path).class_name == "milieu"


def test_ligne_de_commande(model_path, sample, tmp_path, capsys):
    fichier = tmp_path / "img.png"
    Image.fromarray(sample).save(fichier)
    assert main([str(fichier), "--model", str(model_path), "--json"]) == 0
    ligne = json.loads(capsys.readouterr().out.strip())
    assert ligne["class_name"] == "milieu" and ligne["image"] == str(fichier)
    assert main([str(fichier), "--model", str(model_path)]) == 0
    assert "milieu" in capsys.readouterr().out


# ----------------------------------------------------------------------
# Modèle final (models/trained/)
# ----------------------------------------------------------------------
modele_final = pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="modèle final absent")


@modele_final
def test_modele_final_coherent_avec_le_contrat():
    p = load_predictor()
    assert p.class_names == load_class_mapping()
    assert p.image_shape == (64, 64)
    assert p.info["pipeline"]["n_coeffs"] == 64


@modele_final
@pytest.mark.skipif(not (RAW_ROOT.is_dir() and PREDICTIONS_TEST.is_file()), reason="images brutes absentes")
def test_modele_final_reproduit_les_predictions_du_notebook_05():
    """Depuis le fichier image brut, on retrouve les prédictions de l'évaluation finale (T11)."""
    df = pd.read_csv(PREDICTIONS_TEST)
    df = df.groupby("vraie", group_keys=False).head(10)  # 60 images, toutes classes
    resultats = load_predictor().predict_batch([RAW_ROOT / p for p in df["path"]])
    assert [r.class_name for r in resultats] == list(df["predite"])
