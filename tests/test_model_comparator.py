"""Tests de la comparaison des configurations (src/evaluation/model_comparator.py)."""

import pandas as pd
import pytest

from src.evaluation import best_per, one_se_choice, score_table


def results():
    return pd.DataFrame({
        "n_coeffs": [64, 32, 64, 128, 32],
        "C": [10, 10, 3, 10, 3],
        "gamma": [0.01, 0.01, 0.01, 0.005, 0.02],
        "cv_accuracy": [0.920, 0.915, 0.918, 0.921, 0.880],
        "cv_sem": [0.008, 0.008, 0.008, 0.008, 0.008],
    })


def test_un_ecart_type_choisit_le_plus_simple():
    # meilleure : 0,921 (n = 128) ; seuil 0,913 → candidats n = 128, 64, 64, 32 ; le plus simple : n = 32
    choix = one_se_choice(results())
    assert choix["n_coeffs"] == 32 and choix["C"] == 10


def test_un_ecart_type_sans_ex_aequo_garde_le_meilleur():
    df = results().assign(cv_sem=0.0)
    assert one_se_choice(df)["n_coeffs"] == 128


def test_un_ecart_type_departage_par_c():
    df = results().assign(cv_sem=0.0035)  # seuil 0,9175 → n = 64 avec C = 3 ou 10
    choix = one_se_choice(df)
    assert (choix["n_coeffs"], choix["C"]) == (64, 3)


def test_tableau_vide():
    with pytest.raises(ValueError):
        one_se_choice(results().iloc[0:0])


def test_best_per():
    b = best_per(results(), "n_coeffs")
    assert b["n_coeffs"].tolist() == [32, 64, 128]
    assert b["cv_accuracy"].tolist() == [0.915, 0.920, 0.921]


def test_score_table():
    t = score_table(results(), "C", "gamma", where={"n_coeffs": 64})
    assert t.loc[10, 0.01] == 0.920 and t.loc[3, 0.01] == 0.918
