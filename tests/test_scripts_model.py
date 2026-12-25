"""Tests des commandes scripts/train_model.py et scripts/evaluate_model.py."""

import argparse
import importlib.util
import json

import pandas as pd
import pytest

from src.data import PROCESSED_ROOT, PROJECT_ROOT
from src.models import DEFAULT_MODEL_PATH, RETAINED_CONFIG


def _load(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_model = _load("train_model")
evaluate_model = _load("evaluate_model")

donnees = pytest.mark.skipif(not (PROCESSED_ROOT / "train" / "arrays.npz").is_file(),
                             reason="données préparées absentes (prepare_dataset.py --export)")
modele_final = pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="modèle final absent")


# ----------------------------------------------------------------------
# train_model.py : arguments et garde-fous (sans entraînement)
# ----------------------------------------------------------------------
def test_configuration_par_defaut_est_la_configuration_retenue():
    config = train_model.config_from_args(train_model.parse_args([]))
    assert config == RETAINED_CONFIG
    assert train_model.default_output(config).name == "dct_svm_global_n64_rbf_C3_g0.02.joblib"
    assert train_model.default_output(config).parent.name == "experiments"


def test_nom_par_defaut_blocs_et_options():
    args = train_model.parse_args(["--method", "block", "--n-coeffs", "2", "--gamma", "scale", "--no-standardize"])
    config = train_model.config_from_args(args)
    assert config["block_size"] == 8 and config["standardize"] is False and config["gamma"] == "scale"
    assert train_model.default_output(config).name == "dct_svm_block_n2_b8_rbf_C3_gscale_sans-std.joblib"


@pytest.mark.parametrize("valeur", ["abc", "0", "-1"])
def test_gamma_invalide(valeur):
    with pytest.raises(argparse.ArgumentTypeError):
        train_model._gamma(valeur)


def test_refuse_d_ecrire_dans_models_trained(capsys):
    cible = PROJECT_ROOT / "models" / "trained" / "autre.joblib"
    assert train_model.main(["--output", str(cible)], log_dir=None) == 2
    assert "models/trained" in capsys.readouterr().err
    assert not cible.exists()


def test_refuse_d_ecraser_un_modele(tmp_path, capsys):
    cible = tmp_path / "existe.joblib"
    cible.write_bytes(b"")
    assert train_model.main(["--output", str(cible)], log_dir=None) == 2
    assert "--overwrite" in capsys.readouterr().err


# ----------------------------------------------------------------------
# evaluate_model.py : garde-fous (sans données)
# ----------------------------------------------------------------------
def test_modele_absent(tmp_path, capsys):
    assert evaluate_model.main(["--model", str(tmp_path / "absent.joblib")]) == 1
    assert "introuvable" in capsys.readouterr().err


# ----------------------------------------------------------------------
# Enchaînement réel : entraînement, puis évaluation (données préparées)
# ----------------------------------------------------------------------
@donnees
def test_entrainement_puis_evaluation(tmp_path, capsys):
    modele = tmp_path / "essai.joblib"
    logs = tmp_path / "logs"
    assert train_model.main(["--n-coeffs", "16", "--C", "10", "--gamma", "0.05", "--output", str(modele)], log_dir=logs) == 0
    out = capsys.readouterr().out
    assert "Précision val" in out and "Modèle enregistré" in out

    fiche = json.loads(modele.with_suffix(".json").read_text(encoding="utf-8"))
    assert fiche["pipeline"]["n_coeffs"] == 16 and fiche["configuration_retenue"] is False
    assert 0.5 < fiche["resultats"]["val_accuracy"] <= 1
    record = json.loads((logs / "experiments.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert record["experience"] == "scripts/train_model.py" and record["n_coeffs"] == 16

    sortie = tmp_path / "eval"
    assert evaluate_model.main(["--model", str(modele), "--split", "val", "--output", str(sortie)]) == 0
    metriques = pd.read_csv(sortie / "metriques.csv")
    # Même précision val que celle mesurée à l'entraînement.
    assert metriques.loc[0, "accuracy"] == pytest.approx(fiche["resultats"]["val_accuracy"], abs=1e-4)
    assert {p.name for p in sortie.iterdir()} == {"metriques.csv", "par_classe_val.csv", "confusion_val.csv", "confusion_val.png"}

    # Pas d'écrasement sans --overwrite.
    assert evaluate_model.main(["--model", str(modele), "--output", str(sortie)]) == 2
    assert evaluate_model.main(["--model", str(modele), "--output", str(sortie), "--overwrite"]) == 0


@donnees
@modele_final
def test_evaluation_du_modele_final_reproduit_les_resultats(capsys):
    assert evaluate_model.main(["--split", "val", "test"]) == 0
    out = capsys.readouterr().out
    assert "Attention" in out                          # avertissement sur l'ensemble test
    assert "667/720" in out and "670/720" in out        # val 92,6 % et test 93,1 % (notebook 05)


@donnees
def test_configuration_retenue_redonne_le_modele_final(tmp_path, capsys):
    modele = tmp_path / "retenu.joblib"
    assert train_model.main(["--output", str(modele)], log_dir=None) == 0
    assert "(retenue, D004/D005)" in capsys.readouterr().out
    fiche = json.loads(modele.with_suffix(".json").read_text(encoding="utf-8"))
    assert fiche["configuration_retenue"] is True
    assert fiche["resultats"]["val_accuracy"] == pytest.approx(0.9264, abs=1e-4)
