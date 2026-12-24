"""Comparaison des configurations et choix de la configuration retenue (Membre 2)."""

from __future__ import annotations

import pandas as pd

# Ordre de « simplicité » : moins de coefficients, puis C plus petit (marge plus
# souple), puis gamma plus petit (frontière plus lisse).
DEFAULT_SIMPLICITY = ("n_coeffs", "C", "gamma")


def one_se_choice(results: pd.DataFrame, score: str = "cv_accuracy", sem: str = "cv_sem",
                  simplicity: tuple[str, ...] = DEFAULT_SIMPLICITY) -> pd.Series:
    """Règle « un écart-type » : la configuration la plus simple parmi celles
    dont le score est à moins d'une erreur standard de la meilleure.

    Les écarts plus petits que l'erreur standard ne sont pas significatifs ;
    à score équivalent, une configuration plus simple généralise mieux.
    """
    if results.empty:
        raise ValueError("Tableau de résultats vide.")
    best = results.loc[results[score].idxmax()]
    threshold = best[score] - best[sem]
    candidates = results[results[score] >= threshold]
    keys = [c for c in simplicity if c in candidates.columns]
    numeric = candidates.assign(**{k: pd.to_numeric(candidates[k], errors="coerce") for k in keys})
    chosen = numeric.sort_values(keys + [score], ascending=[True] * len(keys) + [False]).index[0]
    return results.loc[chosen]


def best_per(results: pd.DataFrame, by: str, score: str = "cv_accuracy") -> pd.DataFrame:
    """Meilleure ligne pour chaque valeur de `by` (ex. le meilleur réglage pour chaque n_coeffs)."""
    idx = results.groupby(by)[score].idxmax()
    return results.loc[idx].sort_values(by).reset_index(drop=True)


def score_table(results: pd.DataFrame, index: str, columns: str, score: str = "cv_accuracy",
                where: dict | None = None) -> pd.DataFrame:
    """Tableau croisé du score (ex. C en lignes, gamma en colonnes) pour une carte de chaleur.

    `where` filtre les autres paramètres, ex. {"n_coeffs": 64}.
    """
    df = results
    for k, v in (where or {}).items():
        df = df[df[k] == v]
    return df.pivot_table(index=index, columns=columns, values=score, aggfunc="max")
