"""Tests de l'application : interface image, vidéo, webcam, application Streamlit et chaîne complète (T12–T15)."""

import io
from types import SimpleNamespace

import cv2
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
from src.application.video_processor import (
    VideoInputError,
    annotate_frame,
    box_from_fractions,
    build_demo_video,
    classify_video,
    iter_frames,
    read_frame,
    smooth_labels,
    validate_box,
    video_info,
    write_annotated_video,
)
from src.application.webcam_processor import WebcamClassifier, centered_box, run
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


def test_image_demesuree_refusee(rgb_image, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # 160 × 120 dépasse alors 2 × la limite de Pillow
    with pytest.raises(ImageInputError, match="trop grande"):
        read_image(png_bytes(rgb_image))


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


# ----------------------------------------------------------------------
# Vidéo (extension facultative, T15)
# ----------------------------------------------------------------------
@pytest.fixture
def synthetic_video(tmp_path):
    """Vidéo de 3 images synthétiques × 5 trames (fps 10), et la ROI où elles se trouvent."""
    rng = np.random.default_rng(1)
    paths = []
    for i in range(3):
        p = tmp_path / f"img{i}.png"
        Image.fromarray(rng.integers(0, 256, (80, 100, 3), dtype=np.uint8)).save(p)
        paths.append(p)
    out = tmp_path / "demo.mp4"
    box = build_demo_video(paths, out, frame_size=(160, 120), vehicle_size=96, seconds_per_image=0.5, fps=10)
    return out, box


def test_lissage_par_vote_majoritaire():
    labels = ["car", "car", "truck", "car", "truck", "truck", "truck"]
    assert smooth_labels(labels, 1) == labels
    assert smooth_labels(labels, 3) == ["car", "car", "car", "car", "truck", "truck", "truck"]
    # égalité : la prédiction la plus récente l'emporte
    assert smooth_labels(["car", "truck"], 2) == ["car", "truck"]
    assert smooth_labels([], 5) == []


def test_lecture_video_synthetique(synthetic_video):
    path, box = synthetic_video
    info = video_info(path)
    assert (info.width, info.height, info.n_frames) == (160, 120, 15)
    assert info.duration_s == pytest.approx(1.5, abs=0.1)
    assert box == (32, 12, 128, 108)
    assert read_frame(path, 0).shape == (120, 160, 3)
    indices = [i for i, _ in iter_frames(path, step=4)]
    assert indices == [0, 4, 8, 12]
    assert [i for i, _ in iter_frames(path, step=1, max_frames=3)] == [0, 1, 2]


def test_video_entrees_refusees(tmp_path, synthetic_video):
    with pytest.raises(VideoInputError, match="introuvable"):
        video_info(tmp_path / "absente.mp4")
    bad = tmp_path / "pas_une_video.mp4"
    bad.write_bytes(b"ceci n'est pas une video")
    with pytest.raises(VideoInputError):
        video_info(bad)
    with pytest.raises(VideoInputError):
        build_demo_video([], tmp_path / "x.mp4")
    for box in [(0, 0, 200, 50), (50, 50, 40, 60), (10, 10, 12, 60)]:
        with pytest.raises(VideoInputError):
            validate_box(box, 160, 120)
    assert box_from_fractions(160, 120, 0.25, 0.5, 0.75, 1.0) == (40, 60, 120, 120)


@modele_final
def test_classification_video_et_export(predictor, synthetic_video, tmp_path):
    path, box = synthetic_video
    result = classify_video(path, predictor, roi=box, step=2, smoothing_window=3)
    assert [f.index for f in result.frames] == list(range(0, 15, 2))
    classes = set(load_class_mapping())
    assert {f.class_name for f in result.frames} <= classes and {f.smoothed for f in result.frames} <= classes
    assert result.majority in classes and 0 < result.agreement <= 1
    assert sum(result.counts.values()) == len(result.frames) == len(result.to_rows())
    # la même trame, classée seule, donne la même classe
    alone = predictor.predict(np.ascontiguousarray(read_frame(path, 4)[box[1]:box[3], box[0]:box[2]]), bgr=True)
    assert result.frames[2].class_name == alone.class_name
    out = write_annotated_video(path, tmp_path / "annotee.mp4", result)
    assert video_info(out).n_frames == 15
    assert annotate_frame(read_frame(path), box, "car").shape == (120, 160, 3)


@modele_final
@images_brutes
def test_video_de_demonstration_bien_classee(predictor, tmp_path):
    """Une image de test bien classée par classe : chaque segment de la vidéo garde sa classe malgré la compression."""
    df = pd.read_csv(PREDICTIONS_DIR / "predictions_test.csv")
    chosen = df[df["correct"]].groupby("vraie").head(1)
    out = tmp_path / "demo.mp4"
    box = build_demo_video([RAW_DATASET_DIR / p for p in chosen["path"]], out, seconds_per_image=1.0, fps=10)
    result = classify_video(out, predictor, roi=box, step=5, smoothing_window=1)
    expected = [c for c in chosen["vraie"] for _ in range(2)]
    assert [f.class_name for f in result.frames] == expected


# ----------------------------------------------------------------------
# Webcam (sans caméra : trames fournies par le test)
# ----------------------------------------------------------------------
class FakePredictor:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def predict(self, image, bgr=False):
        self.calls += 1
        return SimpleNamespace(class_name=self.answers.pop(0))


def test_webcam_cadence_et_lissage():
    frame = np.zeros((120, 160, 3), np.uint8)
    fake = FakePredictor(["car", "truck", "truck", "car"])
    clf = WebcamClassifier(fake, every=2, smoothing_window=3)
    outputs = [clf.process_frame(frame) for _ in range(8)]
    assert fake.calls == 4
    assert clf.roi == centered_box(160, 120) == (44, 24, 116, 96)
    # une égalité (car, truck) donne la plus récente ; le dernier « car » est mis en minorité
    assert [label for _, label in outputs] == ["car", "car", "truck", "truck", "truck", "truck", "truck", "truck"]
    assert all(shown.shape == frame.shape for shown, _ in outputs)
    assert not frame.any()  # la trame d'origine n'est pas modifiée par l'annotation
    clf.set_roi((0, 0, 80, 80), frame.shape)
    assert clf.roi == (0, 0, 80, 80) and clf.label == "" and not clf.history
    with pytest.raises(ValueError):
        WebcamClassifier(fake, every=0)


@modele_final
def test_webcam_avec_le_vrai_modele(predictor):
    rng = np.random.default_rng(2)
    clf = WebcamClassifier(predictor, every=1)
    shown, label = clf.process_frame(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8))
    assert label in load_class_mapping() and shown.shape == (240, 320, 3)


def test_webcam_camera_indisponible(capsys):
    class Closed:
        def isOpened(self):
            return False

    assert run(FakePredictor([]), camera=7, capture_factory=lambda i: Closed()) == 1
    assert "indisponible" in capsys.readouterr().out


@modele_final
@images_brutes
def test_application_onglet_video_demonstration():
    at = _app()
    at.default_timeout = 180
    at.run()
    next(r for r in at.radio if r.key == "video_source").set_value("Vidéo de démonstration").run()
    assert not at.exception
    next(b for b in at.button if "Analyser" in b.label).click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Classe majoritaire"] in load_class_mapping()
    assert int(metrics["Trames analysées"]) > 0
