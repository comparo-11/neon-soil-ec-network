"""Transform the EC counts to relative abundances and centered log-ratios (CLR)."""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

__all__ = [
    "DEFAULT_PREVALENCE_THRESHOLDS",
    "to_relative_abundance",
    "clr_transform",
    "prevalence",
    "prevalence_threshold_table",
    "summarize_transformed_matrices",
]

DEFAULT_PREVALENCE_THRESHOLDS = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90]


def to_relative_abundance(counts: pd.DataFrame) -> pd.DataFrame:
    """Return every row divided by its total."""
    totals = counts.sum(axis=1)
    safe_totals = totals.replace(0, np.nan)
    return counts.div(safe_totals, axis=0).fillna(0.0)


def clr_transform(
    counts: pd.DataFrame,
    pseudocount: float,
    min_prevalence: float,
) -> pd.DataFrame:
    """Return the CLR matrix of the ECs that pass the prevalence filter."""
    feature_prevalence = (counts > 0).mean(axis=0)
    kept_columns = feature_prevalence.index[feature_prevalence >= min_prevalence]
    if len(kept_columns) == 0:
        raise ValueError(f"No EC reaches the prevalence threshold {min_prevalence}")
    filtered = counts[kept_columns].astype(float) + pseudocount
    relative = filtered.div(filtered.sum(axis=1), axis=0)
    log_relative = np.log(relative)
    return log_relative.sub(log_relative.mean(axis=1), axis=0)


def prevalence(counts: pd.DataFrame) -> pd.Series:
    """Return the share of samples in which every EC was detected."""
    return (counts > 0).mean(axis=0)


def prevalence_threshold_table(
    counts: pd.DataFrame, thresholds: Iterable[float] = DEFAULT_PREVALENCE_THRESHOLDS
) -> pd.DataFrame:
    """Return the number of ECs that pass every prevalence threshold."""
    feature_prevalence = prevalence(counts)
    threshold_list = list(thresholds)
    return pd.DataFrame(
        {
            "min_prevalence": threshold_list,
            "n_ec_retained": [
                int((feature_prevalence >= threshold).sum()) for threshold in threshold_list
            ],
        }
    )


def summarize_transformed_matrices(matrices: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the shape and value range of every matrix."""
    return pd.DataFrame(
        [
            {
                "matrix": name,
                "n_samples": matrix.shape[0],
                "n_features": matrix.shape[1],
                "min": float(matrix.to_numpy().min()),
                "max": float(matrix.to_numpy().max()),
            }
            for name, matrix in matrices.items()
        ]
    )
