"""Tests du prétraitement commun (src/preprocessing/image_preprocessor.py).

Vérifient dimensions, type et cohérence de la sortie : ce que reçoit
l'extracteur DCT doit être identique à l'entraînement et en prédiction.
Aucun besoin du dataset : les images sont générées.
"""
import numpy as np
import pytest
from PIL import Image

from src.preprocessing import (
    IMG_SIZE,
    load_and_preprocess,
    normalize,
    preprocess_image,
    resize,
    to_grayscale,
)


@pytest.fixture
def rgb_image():
    """Image RGB 100x100 (taille du dataset) au contenu aléatoire reproductible."""
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (100, 100, 3), dtype=np.uint8), "RGB")


# --------------------------------------------------------------------------
# Paramètres du contrat d'intégration
# --------------------------------------------------------------------------
def test_taille_par_defaut_est_64x64():
    # Changer cette valeur change toutes les caractéristiques DCT :
    # décision d'équipe à tracer dans docs/decision_log.md (D003).
    assert IMG_SIZE == (64, 64)


# --------------------------------------------------------------------------
# Forme, type et plage de la sortie
# --------------------------------------------------------------------------
def test_sortie_par_defaut_gris_normalisee(rgb_image):
    out = preprocess_image(rgb_image)
    assert out.shape == (64, 64, 1)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_option_rgb_garde_trois_canaux(rgb_image):
    out = preprocess_image(rgb_image, grayscale=False)
    assert out.shape == (64, 64, 3)
    assert out.dtype == np.float32


def test_sans_normalisation_sortie_uint8(rgb_image):
    out = preprocess_image(rgb_image, do_normalize=False)
    assert out.dtype == np.uint8
    assert out.shape == (64, 64, 1)
    assert out.max() > 1  # vraies valeurs de pixels, pas [0, 1]


def test_size_est_largeur_hauteur(rgb_image):
    # size = (largeur, hauteur) comme PIL ; la sortie numpy est (H, W, C).
    out = preprocess_image(rgb_image, size=(32, 48))
    assert out.shape == (48, 32, 1)


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA", "P"])
def test_accepte_les_modes_couleur_courants(mode, rgb_image):
    img = rgb_image.convert(mode)
    out = preprocess_image(img)
    assert out.shape == (64, 64, 1)
    assert out.dtype == np.float32


# --------------------------------------------------------------------------
# Valeurs exactes : la méthode doit rester celle de l'entraînement
# --------------------------------------------------------------------------
def test_identique_a_pil_gris_bilineaire_divise_par_255(rgb_image):
    attendu = np.asarray(
        rgb_image.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32
    ) / 255.0
    np.testing.assert_array_equal(preprocess_image(rgb_image)[..., 0], attendu)


def test_pas_de_redimensionnement_si_deja_a_la_bonne_taille():
    rng = np.random.default_rng(1)
    gray = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    out = preprocess_image(Image.fromarray(gray, "L"), do_normalize=False)
    np.testing.assert_array_equal(out[..., 0], gray)


def test_normalize_bornes():
    out = normalize(np.array([0, 51, 255], dtype=np.uint8))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [0.0, 0.2, 1.0])


def test_deterministe(rgb_image):
    np.testing.assert_array_equal(preprocess_image(rgb_image), preprocess_image(rgb_image))


def test_ne_modifie_pas_l_image_source(rgb_image):
    avant = np.asarray(rgb_image).copy()
    preprocess_image(rgb_image)
    assert rgb_image.size == (100, 100) and rgb_image.mode == "RGB"
    np.testing.assert_array_equal(np.asarray(rgb_image), avant)


def test_fonctions_elementaires(rgb_image):
    assert to_grayscale(rgb_image).mode == "L"
    assert resize(rgb_image).size == IMG_SIZE
    assert resize(rgb_image, (20, 10)).size == (20, 10)


# --------------------------------------------------------------------------
# Lecture depuis un fichier
# --------------------------------------------------------------------------
def test_load_and_preprocess_equivaut_a_preprocess_image(tmp_path, rgb_image):
    path = tmp_path / "vehicule.png"  # PNG : sans perte, comparaison exacte
    rgb_image.save(path)
    np.testing.assert_array_equal(load_and_preprocess(path), preprocess_image(rgb_image))


def test_load_and_preprocess_transmet_les_options(tmp_path, rgb_image):
    path = tmp_path / "vehicule.png"
    rgb_image.save(path)
    out = load_and_preprocess(path, size=(32, 32), grayscale=False, do_normalize=False)
    assert out.shape == (32, 32, 3) and out.dtype == np.uint8


def test_load_and_preprocess_ferme_le_fichier(tmp_path, rgb_image):
    path = tmp_path / "vehicule.jpg"
    rgb_image.save(path)
    load_and_preprocess(path)
    path.unlink()  # échoue sous Windows si le fichier est resté ouvert
    assert not path.exists()
