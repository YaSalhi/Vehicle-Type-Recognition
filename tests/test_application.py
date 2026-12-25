"""Tests de l'application : interface image, application Streamlit et chaîne complète (T12, T13, T14)."""

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.application import (
    CLASS_LABELS,
    HESITATION_MARGIN,
    ImageInputError,
    classify_image,
    crop_roi,
    draw_roi,
    get_predictor,
    model_view,
    read_image,
    roi_from_fractions,
    scores_table,
    validate_roi,
)
from src.data import load_class_mapping
from src.preprocessing import load_and_preprocess
from src.utils import FINAL_MODEL_PATH, PREDICTIONS_DIR, PROJECT_ROOT, RAW_DATASET_DIR

modele_final = pytest.mark.skipif(not FINAL_MODEL_PATH.is_file(), reason="modèle final absent")
images_brutes = pytest.mark.skipif(not RAW_DATASET_DIR.is_dir(), reason="images brutes absentes")


def png_bytes(img: Image.Image, fmt="PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def rgb_image():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8))


@pytest.fixture(scope="module")
def predictor():
    if not FINAL_MODEL_PATH.is_file():
        pytest.skip("modèle final absent")
    return get_predictor(FINAL_MODEL_PATH)


# ----------------------------------------------------------------------
# Lecture de l'image
# ----------------------------------------------------------------------
def test_lecture_depuis_octets_chemin_et_fichier(rgb_image, tmp_path):
    data = png_bytes(rgb_image)
    path = tmp_path / "img.png"
    path.write_bytes(data)
    for source in (data, path, str(path), io.BytesIO(data)):
        img = read_image(source)
        assert img.mode == "RGB" and img.size == (160, 120)


@pytest.mark.parametrize("mode", ["RGBA", "P", "L", "CMYK", "LA"])
def test_modes_convertis(rgb_image, mode):
    img = read_image(png_bytes(rgb_image.convert(mode), fmt="TIFF" if mode == "CMYK" else "PNG"))
    assert img.mode in ("RGB", "L")


def test_orientation_exif_respectee(rgb_image):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotation de 90° demandée par l'appareil photo
    buf = io.BytesIO()
    rgb_image.save(buf, format="JPEG", exif=exif)
    assert read_image(buf.getvalue()).size == (120, 160)


@pytest.mark.parametrize("source, message", [
    (b"", "vide"),
    (b"ceci n'est pas une image", "pas une image"),
    (12, "non prise en charge"),
])
def test_entrees_refusees(source, message):
    with pytest.raises(ImageInputError, match=message):
        read_image(source)


def test_refus_extension_taille_et_fichier_absent(rgb_image, tmp_path):
    with pytest.raises(ImageInputError, match="non pris en charge"):
        read_image(png_bytes(rgb_image), filename="video.mp4")
    with pytest.raises(ImageInputError, match="trop volumineuse"):
        read_image(png_bytes(rgb_image), max_bytes=100)
    with pytest.raises(ImageInputError, match="introuvable"):
        read_image(tmp_path / "absent.png")
    with pytest.raises(ImageInputError, match="trop petite"):
        read_image(png_bytes(Image.new("RGB", (4, 4))))


# ----------------------------------------------------------------------
# Région d'intérêt
# ----------------------------------------------------------------------
def test_roi_en_fractions_et_recadrage(rgb_image):
    box = roi_from_fractions(rgb_image.size, 0.25, 0.5, 0.75, 1.0)
    assert box == (40, 60, 120, 120)
    assert crop_roi(rgb_image, box).size == (80, 60)
    assert crop_roi(rgb_image, None) is rgb_image
    assert draw_roi(rgb_image, box).size == rgb_image.size


@pytest.mark.parametrize("box", [(0, 0, 200, 50), (50, 50, 40, 60), (10, 10, 12, 60), (-1, 0, 50, 50)])
def test_roi_invalide(rgb_image, box):
    with pytest.raises(ImageInputError):
        validate_roi(rgb_image.size, box)


def test_roi_fractions_hors_limites(rgb_image):
    with pytest.raises(ImageInputError, match="0 et 100"):
        roi_from_fractions(rgb_image.size, -0.1, 0, 1, 1)


# ----------------------------------------------------------------------
# Prédiction (modèle final)
# ----------------------------------------------------------------------
@modele_final
def test_classification_et_mise_en_forme(predictor, rgb_image):
    result = classify_image(rgb_image, predictor, top_k=3)
    assert result.class_name in predictor.class_names
    assert result.label == CLASS_LABELS[result.class_name]
    assert result.model_input.shape == (64, 64)
    assert len(result.ranking) == 3 and result.ranking[0][0] == result.class_name or result.hesitant
    assert result.hesitant == (result.margin < HESITATION_MARGIN)
    table = scores_table(result)
    assert list(table.columns) == ["rang", "classe", "libellé", "score"] and len(table) == 6
    assert table["score"].is_monotonic_decreasing
    assert model_view(result).size == (256, 256)
    d = result.to_dict()
    assert d["classe"] == result.class_name and d["roi"] is None


@modele_final
def test_roi_appliquee_avant_le_pretraitement(predictor, rgb_image):
    box = (40, 30, 120, 90)
    attendu = predictor.prepare(rgb_image.crop(box))[..., 0]
    result = classify_image(rgb_image, predictor, roi=box)
    np.testing.assert_array_equal(result.model_input, attendu)
    assert result.roi == box


@modele_final
def test_modele_charge_une_seule_fois():
    assert get_predictor(FINAL_MODEL_PATH) is get_predictor(FINAL_MODEL_PATH)
    with pytest.raises(FileNotFoundError):
        get_predictor(PROJECT_ROOT / "models" / "absent.joblib")


@modele_final
@images_brutes
def test_chaine_complete_fichier_vers_classe(predictor):
    """Critère d'acceptation 1 et 2 : depuis le fichier brut, l'interface donne les prédictions de l'évaluation finale."""
    df = pd.read_csv(PREDICTIONS_DIR / "predictions_test.csv").groupby("vraie", group_keys=False).head(5)
    for row in df.itertuples():
        path = RAW_DATASET_DIR / row.path
        result = classify_image(read_image(path), predictor)
        assert result.class_name == row.predite
        # même entrée que le prétraitement de l'entraînement
        np.testing.assert_array_equal(result.model_input, load_and_preprocess(path)[..., 0])
    assert set(df["vraie"]) == set(load_class_mapping())


# ----------------------------------------------------------------------
# Application Streamlit (exécutée sans navigateur)
# ----------------------------------------------------------------------
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)


@modele_final
def test_application_demarre_sans_erreur():
    at = _app().run()
    assert not at.exception
    assert any("Reconnaissance" in t.value for t in at.title)
    assert len(at.tabs) >= 2
    assert any("Précision sur test" in m.label for m in at.sidebar.metric)


@modele_final
@images_brutes
def test_application_classe_un_exemple():
    at = _app().run()
    at.radio[0].set_value("Exemple du jeu de test").run()
    assert not at.exception
    metric = next(m for m in at.metric if m.label == "Classe prédite")
    assert metric.value in load_class_mapping()
    assert len(at.dataframe) >= 1


@modele_final
def test_application_modele_absent(monkeypatch, tmp_path):
    monkeypatch.setenv("VTR_MODEL_PATH", str(tmp_path / "absent.joblib"))
    at = _app().run()
    assert any("introuvable" in e.value for e in at.error)
