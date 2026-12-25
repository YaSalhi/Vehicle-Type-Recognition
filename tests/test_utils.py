"""Tests des utilitaires (src/utils/)."""

import logging

import pytest

import src.data as data
import src.models as models
from src.utils import (
    AppConfig,
    CLASS_MAPPING_JSON,
    FINAL_MODEL_PATH,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DATASET_DIR,
    SPLITS_CSV,
    ensure_dir,
    get_logger,
    load_config,
    relative_to_root,
)


def test_chemins_identiques_aux_constantes_des_modules():
    assert PROJECT_ROOT == data.PROJECT_ROOT
    assert PROCESSED_DIR == data.PROCESSED_ROOT
    assert SPLITS_CSV == data.SPLITS_CSV
    assert CLASS_MAPPING_JSON == data.CLASS_MAPPING_JSON
    assert FINAL_MODEL_PATH == models.DEFAULT_MODEL_PATH
    assert RAW_DATASET_DIR == PROJECT_ROOT / "data" / "raw" / "Dataset_Vehicles"
    assert (PROJECT_ROOT / "src" / "utils" / "paths.py").is_file()


def test_ensure_dir_et_chemin_relatif(tmp_path):
    d = ensure_dir(tmp_path / "a" / "b")
    assert d.is_dir()
    assert relative_to_root(PROJECT_ROOT / "src" / "utils") == "src/utils"
    assert relative_to_root(tmp_path) == str(tmp_path.resolve())


def test_configuration_par_defaut():
    cfg = load_config(environ={})
    assert cfg == AppConfig()
    assert cfg.model_path == FINAL_MODEL_PATH
    assert cfg.top_k == 3 and cfg.max_upload_bytes == 10 * 1024 * 1024
    assert ".jpg" in cfg.image_extensions and ".mp4" in cfg.video_extensions


def test_variables_d_environnement_et_surcharges(tmp_path):
    env = {"VTR_MODEL_PATH": str(tmp_path / "m.joblib"), "VTR_TOP_K": "2", "VTR_VIDEO_FRAME_STEP": " 10 ",
           "VTR_MAX_UPLOAD_MB": "", "VTR_CAMERA_INDEX": "1"}
    cfg = load_config(environ=env, smoothing_window=7)
    assert cfg.model_path == tmp_path / "m.joblib"
    assert cfg.top_k == 2 and cfg.video_frame_step == 10 and cfg.camera_index == 1
    assert cfg.max_upload_mb == 10.0          # variable vide : valeur par défaut
    assert cfg.smoothing_window == 7


@pytest.mark.parametrize("env, erreur", [
    ({"VTR_TOP_K": "trois"}, "VTR_TOP_K"),
    ({"VTR_TOP_K": "0"}, "top_k"),
    ({"VTR_MAX_UPLOAD_MB": "-1"}, "max_upload_mb"),
    ({"VTR_CAMERA_INDEX": "-2"}, "camera_index"),
])
def test_configuration_invalide(env, erreur):
    with pytest.raises(ValueError, match=erreur):
        load_config(environ=env)


def test_logger_sans_doublon(tmp_path, capsys):
    log = get_logger("test_utils", level="DEBUG")
    assert log.name == "vtr.test_utils"
    get_logger("test_utils")                   # deuxième appel : pas de second handler
    root = logging.getLogger("vtr")
    n_stream = sum(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers)
    assert n_stream == 1
    fichier = tmp_path / "app.log"
    log = get_logger("test_utils", log_file=fichier)
    get_logger("test_utils", log_file=fichier)
    log.warning("message de test")
    for h in root.handlers:
        h.flush()
    assert fichier.read_text(encoding="utf-8").count("message de test") == 1
    for h in [h for h in root.handlers if isinstance(h, logging.FileHandler)]:
        root.removeHandler(h)
        h.close()
