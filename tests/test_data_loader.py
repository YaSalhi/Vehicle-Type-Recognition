"""Tests du chargement des données et des étiquettes (src/data/).

1. Tests unitaires sur un petit dataset généré dans un dossier temporaire :
   ils tournent partout, sans le vrai dataset.
2. Tests des métadonnées versionnées (dataset_split.csv, class_mapping.json).
3. Tests sur le vrai dataset, ignorés s'il n'est pas dans data/raw/Dataset_Vehicles.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data import (
    CLASS_MAPPING_JSON,
    PROJECT_ROOT,
    SPLITS_CSV,
    average_hash,
    class_distribution,
    clean_dataset,
    file_md5,
    get_data,
    is_corrupted,
    list_images,
    load_arrays,
    load_class_mapping,
    load_processed,
    load_splits,
    save_class_mapping,
    save_processed,
    save_splits,
    split_dataset,
)

CLASSES = ["bike", "car", "truck"]
N_PAR_CLASSE = 20
EXPECTED_CLASSES = ["bike", "car", "juggernaut", "minibus", "pickup", "truck"]
REAL_ROOT = PROJECT_ROOT / "data" / "raw" / "Dataset_Vehicles"


def _save_random_image(path, seed, size=(100, 100)):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(path)


@pytest.fixture
def dataset(tmp_path):
    """3 classes x 20 images PNG distinctes, un dossier par classe."""
    root = tmp_path / "raw"
    for c, label in enumerate(CLASSES):
        (root / label).mkdir(parents=True)
        for i in range(N_PAR_CLASSE):
            _save_random_image(root / label / f"{label}{i}.png", seed=100 * c + i)
    return root


@pytest.fixture
def meta(tmp_path):
    """Chemins temporaires du split et du mapping (pour ne pas toucher data/metadata/)."""
    return {"splits_csv": tmp_path / "split.csv", "class_mapping_json": tmp_path / "mapping.json"}


# ==========================================================================
# 1. Tests unitaires
# ==========================================================================
# --- list_images -----------------------------------------------------------
def test_list_images_label_est_le_dossier_parent(dataset):
    df = list_images(dataset)
    assert list(df.columns) == ["path", "label"]
    assert len(df) == len(CLASSES) * N_PAR_CLASSE
    assert sorted(df["label"].unique()) == CLASSES
    for p, label in zip(df["path"], df["label"]):
        assert p.replace("\\", "/").split("/")[-2] == label


def test_list_images_ignore_les_fichiers_non_image(dataset):
    (dataset / "car" / "notes.txt").write_text("pas une image")
    (dataset / "README.md").write_text("doc")
    assert len(list_images(dataset)) == len(CLASSES) * N_PAR_CLASSE


def test_list_images_extension_insensible_a_la_casse(dataset):
    _save_random_image(dataset / "car" / "MAJ.JPG", seed=999)
    assert any(p.endswith("MAJ.JPG") for p in list_images(dataset)["path"])


def test_list_images_dossier_vide_leve_une_erreur(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_images(tmp_path)


# --- nettoyage (data_cleaner) ----------------------------------------------
def test_is_corrupted(dataset, tmp_path):
    assert not is_corrupted(dataset / "car" / "car0.png")
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"ceci n'est pas un jpeg")
    assert is_corrupted(bad)
    tronquee = tmp_path / "tronquee.png"
    tronquee.write_bytes((dataset / "car" / "car1.png").read_bytes()[:200])
    assert is_corrupted(tronquee)


def test_file_md5_et_average_hash(dataset, tmp_path):
    src = dataset / "car" / "car0.png"
    copie = tmp_path / "copie.png"
    shutil.copy(src, copie)
    assert file_md5(src) == file_md5(copie)
    assert file_md5(src) != file_md5(dataset / "car" / "car1.png")
    assert average_hash(src) == average_hash(copie)
    assert len(average_hash(src)) == 64 and set(average_hash(src)) <= {"0", "1"}


def test_clean_dataset_retire_corrompues_et_doublons(dataset):
    (dataset / "bike" / "cassee.jpg").write_bytes(b"\x00\x01\x02")
    shutil.copy(dataset / "truck" / "truck0.png", dataset / "truck" / "truck_copie.png")
    shutil.copy(dataset / "truck" / "truck1.png", dataset / "car" / "mal_range.png")

    df, report = clean_dataset(list_images(dataset))

    assert report["total"] == 60 + 3
    assert report["corrompues"] == 1
    assert report["doublons_exacts"] == 2
    assert report["md5_avec_labels_differents"] == 1
    assert report["restantes"] == len(df) == 60
    assert df["path"].map(file_md5).is_unique
    assert not df["path"].str.endswith("cassee.jpg").any()


def test_clean_dataset_sans_probleme_ne_retire_rien(dataset):
    df, report = clean_dataset(list_images(dataset))
    assert len(df) == report["restantes"] == 60
    assert report["corrompues"] == report["doublons_exacts"] == 0


# --- découpage (data_splitter) ---------------------------------------------
def test_split_dataset_proportions_et_stratification(dataset):
    df = split_dataset(list_images(dataset), val_size=0.15, test_size=0.15)
    assert set(df["split"]) == {"train", "val", "test"}
    assert len(df) == 60
    counts = pd.crosstab(df["label"], df["split"])
    # 20 images par classe : 3 en test, 3 en val, 14 en train pour chacune
    assert (counts["test"] == 3).all() and (counts["val"] == 3).all() and (counts["train"] == 14).all()


def test_split_dataset_sans_recouvrement(dataset):
    df = split_dataset(list_images(dataset))
    assert df["path"].is_unique  # chaque image dans un seul ensemble


def test_split_dataset_reproductible(dataset):
    df = list_images(dataset)
    a, b = split_dataset(df, seed=42), split_dataset(df, seed=42)
    pd.testing.assert_frame_equal(a, b)
    c = split_dataset(df, seed=7)
    assert not a["split"].equals(c["split"])


def test_save_et_load_splits_chemins_relatifs(dataset, tmp_path):
    df = split_dataset(list_images(dataset))
    csv = tmp_path / "sub" / "split.csv"
    save_splits(df, dataset, csv)

    brut = pd.read_csv(csv)
    assert list(brut.columns) == ["path", "label", "split"]
    assert not brut["path"].str.contains(r"\\").any()  # format posix
    assert brut["path"].str.match(r"^(bike|car|truck)/").all()  # relatif à root

    relu = load_splits(csv, dataset)  # chemins de nouveau préfixés par root
    assert relu["path"].map(lambda p: Path(p).exists()).all()
    pd.testing.assert_series_equal(relu["split"], df["split"])


# --- mapping des classes ---------------------------------------------------
def test_class_mapping_aller_retour(tmp_path):
    path = tmp_path / "m.json"
    save_class_mapping(CLASSES, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "classes": {"0": "bike", "1": "car", "2": "truck"}
    }
    assert load_class_mapping(path) == CLASSES


def test_class_mapping_ordonne_par_indice_pas_par_cle(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"classes": {"1": "car", "2": "truck", "0": "bike"}}))
    assert load_class_mapping(path) == CLASSES


def test_class_mapping_indices_non_contigus_refuses(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"classes": {"0": "bike", "2": "car"}}))
    with pytest.raises(ValueError):
        load_class_mapping(path)


# --- load_arrays et get_data -----------------------------------------------
def test_load_arrays_formes_et_etiquettes(dataset):
    df = list_images(dataset)
    X, y = load_arrays(df, CLASSES)
    assert X.shape == (60, 64, 64, 1) and X.dtype == np.float32
    assert y.dtype == np.int64
    np.testing.assert_array_equal(y, df["label"].map(CLASSES.index).to_numpy())


def test_load_arrays_suit_l_ordre_de_class_names(dataset):
    df = list_images(dataset)
    _, y = load_arrays(df, ["truck", "car", "bike"])
    assert set(y[df["label"] == "truck"]) == {0}
    assert set(y[df["label"] == "bike"]) == {2}


def test_get_data_cree_split_et_mapping(dataset, meta):
    data = get_data(dataset, **meta)

    assert meta["splits_csv"].exists() and meta["class_mapping_json"].exists()
    assert data["class_names"] == CLASSES
    assert data["report"]["restantes"] == 60
    total = 0
    for name in ("train", "val", "test"):
        X, y = data[name]
        assert X.shape[1:] == (64, 64, 1) and X.dtype == np.float32
        assert len(X) == len(y)
        assert set(np.unique(y)) == {0, 1, 2}  # chaque classe dans chaque ensemble
        total += len(y)
    assert total == 60


def test_get_data_relit_le_split_existant(dataset, meta):
    premier = get_data(dataset, **meta)
    _save_random_image(dataset / "car" / "ajoutee_apres.png", seed=12345)
    second = get_data(dataset, **meta)

    assert "info" in second["report"]  # split relu, pas recalculé
    for name in ("train", "val", "test"):
        np.testing.assert_array_equal(premier[name][0], second[name][0])
        np.testing.assert_array_equal(premier[name][1], second[name][1])


def test_get_data_utilise_l_ordre_du_mapping(dataset, meta):
    save_class_mapping(["truck", "car", "bike"], meta["class_mapping_json"])
    data = get_data(dataset, **meta)
    assert data["class_names"] == ["truck", "car", "bike"]


def test_get_data_refuse_un_label_absent_du_mapping(dataset, meta):
    save_class_mapping(["bike", "car"], meta["class_mapping_json"])
    with pytest.raises(ValueError, match="truck"):
        get_data(dataset, **meta)


def test_get_data_options_transmises(dataset, meta):
    data = get_data(dataset, size=(32, 32), grayscale=False, do_normalize=False, **meta)
    X, _ = data["train"]
    assert X.shape[1:] == (32, 32, 3) and X.dtype == np.uint8


def test_save_et_load_processed_aller_retour(dataset, tmp_path):
    mapping = tmp_path / "mapping.json"
    save_class_mapping(CLASSES, mapping)
    df = list_images(dataset)
    X, y = load_arrays(df, CLASSES)
    out = save_processed("val", X, y, list(df["path"]), CLASSES, tmp_path / "processed")

    assert out == tmp_path / "processed" / "validation" / "arrays.npz"
    for nom in ("val", "validation"):  # les deux noms sont acceptés
        X2, y2 = load_processed(nom, tmp_path / "processed", mapping)
        np.testing.assert_array_equal(X2, X)
        np.testing.assert_array_equal(y2, y)
        assert X2.dtype == np.float32 and y2.dtype == np.int64


def test_load_processed_fichier_absent_indique_la_commande(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_dataset.py --export"):
        load_processed("train", tmp_path)


def test_load_processed_split_inconnu(tmp_path):
    with pytest.raises(ValueError):
        load_processed("entrainement", tmp_path)


def test_load_processed_refuse_un_export_obsolete(dataset, tmp_path):
    df = list_images(dataset)
    X, y = load_arrays(df, CLASSES)
    save_processed("train", X, y, list(df["path"]), CLASSES, tmp_path / "processed")
    mapping = tmp_path / "mapping.json"
    save_class_mapping(["truck", "car", "bike"], mapping)  # le mapping a changé depuis l'export
    with pytest.raises(ValueError, match="relancer l'export"):
        load_processed("train", tmp_path / "processed", mapping)


def test_class_distribution(dataset):
    dist = class_distribution(list_images(dataset))
    assert list(dist.index) == CLASSES
    assert (dist["images"] == N_PAR_CLASSE).all()
    assert dist["%"].sum() == pytest.approx(100, abs=0.1)


# ==========================================================================
# 2. Métadonnées versionnées dans data/metadata/
# ==========================================================================
@pytest.fixture(scope="module")
def split_officiel():
    return pd.read_csv(SPLITS_CSV)


def test_class_mapping_officiel():
    assert load_class_mapping(CLASS_MAPPING_JSON) == EXPECTED_CLASSES


def test_split_officiel_structure(split_officiel):
    assert list(split_officiel.columns) == ["path", "label", "split"]
    assert len(split_officiel) == 4795
    assert split_officiel["split"].value_counts().to_dict() == {"train": 3355, "val": 720, "test": 720}


def test_split_officiel_sans_recouvrement(split_officiel):
    assert split_officiel["path"].is_unique


def test_split_officiel_labels_coherents(split_officiel):
    assert set(split_officiel["label"]) == set(load_class_mapping(CLASS_MAPPING_JSON))
    dossier = split_officiel["path"].str.split("/").str[0]
    assert (dossier == split_officiel["label"]).all()


def test_split_officiel_stratifie(split_officiel):
    counts = pd.crosstab(split_officiel["label"], split_officiel["split"])
    assert (counts["val"] == 120).all() and (counts["test"] == 120).all()


@pytest.fixture(scope="module")
def dataset_info():
    path = PROJECT_ROOT / "data" / "metadata" / "dataset_info.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_dataset_info_coherent_avec_le_split(dataset_info, split_officiel):
    split = dataset_info["split"]
    assert dataset_info["nettoyage"]["images_conservees"] == len(split_officiel)
    assert split["effectifs"] == split_officiel["split"].value_counts().to_dict()
    par_classe = pd.crosstab(split_officiel["label"], split_officiel["split"])
    for label, effectifs in split["effectifs_par_classe"].items():
        assert effectifs == {s: int(par_classe.loc[label, s]) for s in ("train", "val", "test")}


def test_dataset_info_coherent_avec_le_mapping(dataset_info):
    classes = dataset_info["classes"]
    assert classes["nombre"] == len(load_class_mapping(CLASS_MAPPING_JSON))
    assert sorted(classes["images_par_classe_brutes"]) == sorted(load_class_mapping(CLASS_MAPPING_JSON))


def test_dataset_info_doublons_retires_absents_du_split(dataset_info, split_officiel):
    detail = dataset_info["nettoyage"]["detail_doublons"]
    assert len(detail) == dataset_info["nettoyage"]["doublons_exacts_retires"]
    chemins = set(split_officiel["path"])
    for paire in detail:
        assert paire["garde"] in chemins and paire["retire"] not in chemins


# ==========================================================================
# 3. Vrai dataset (ignoré s'il est absent)
# ==========================================================================
needs_real_data = pytest.mark.skipif(
    not REAL_ROOT.exists(), reason="dataset absent de data/raw/Dataset_Vehicles"
)


@needs_real_data
def test_vrai_dataset_toutes_les_images_du_split_existent(split_officiel):
    manquantes = [p for p in split_officiel["path"] if not (REAL_ROOT / p).exists()]
    assert manquantes == []


@needs_real_data
def test_vrai_dataset_aucun_doublon_entre_ensembles(split_officiel):
    md5 = split_officiel["path"].map(lambda p: file_md5(REAL_ROOT / p))
    assert md5.is_unique, "deux images identiques dans le split : mauvaise version du dataset ?"


@needs_real_data
def test_vrai_dataset_get_data():
    data = get_data(REAL_ROOT)
    assert data["class_names"] == EXPECTED_CLASSES
    assert data["train"][0].shape == (3355, 64, 64, 1)
    assert data["val"][0].shape == (720, 64, 64, 1)
    assert data["test"][0].shape == (720, 64, 64, 1)


@pytest.mark.skipif(
    not (PROJECT_ROOT / "data" / "processed" / "test" / "arrays.npz").exists(),
    reason="export absent (python scripts/prepare_dataset.py --export)",
)
@needs_real_data
def test_vrai_export_identique_a_get_data():
    data = get_data(REAL_ROOT)
    for split in ("train", "val", "test"):
        X, y = load_processed(split)
        np.testing.assert_array_equal(X, data[split][0])
        np.testing.assert_array_equal(y, data[split][1])
