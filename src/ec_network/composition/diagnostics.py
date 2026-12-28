"""Correlate the PCA axes with sequencing depth."""

from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr

__all__ = ["depth_correlation_table", "leading_axes"]


def leading_axes(coordinates: pd.DataFrame, n_axes: int) -> list[str]:
    """Return the names of the first `n_axes` axes."""
    return coordinates.columns[:n_axes].tolist()


def depth_correlation_table(
    coordinates: pd.DataFrame, log_depth: pd.Series, n_axes: int
) -> pd.DataFrame:
    """Return the Spearman correlation of every axis with the log10 of the total EC counts."""
    rows = []
    for axis in leading_axes(coordinates, n_axes):
        rho, p_value = spearmanr(coordinates[axis], log_depth, nan_policy="omit")
        rows.append(
            {
                "axis": axis,
                "spearman_rho": float(rho),
                "abs_rho": abs(float(rho)),
                "p_value": float(p_value),
            }
        )
    return pd.DataFrame(rows)
