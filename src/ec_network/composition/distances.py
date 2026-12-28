"""Compute and summarize the distances between samples."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

__all__ = [
    "build_distance_matrices",
    "validate_distance_matrix",
    "upper_triangle_pairs",
    "distance_summary_table",
    "within_between_distance_table",
    "group_distance_summary",
    "metric_rank_correlation",
    "save_distance_matrix",
    "load_distance_matrix",
    "pca_subspace_distance_matrix",
    "subspace_variance_table",
]


def build_distance_matrices(
    clr_matrix: pd.DataFrame, relative_abundance: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Return the Aitchison and Bray-Curtis distance matrices."""
    if not clr_matrix.index.equals(relative_abundance.index):
        raise ValueError("CLR and relative-abundance matrices have different sample order")

    sample_ids = clr_matrix.index
    return {
        "aitchison": pd.DataFrame(
            squareform(pdist(clr_matrix.to_numpy(dtype=float), metric="euclidean")),
            index=sample_ids,
            columns=sample_ids,
        ),
        "bray_curtis": pd.DataFrame(
            squareform(pdist(relative_abundance.to_numpy(dtype=float), metric="braycurtis")),
            index=sample_ids,
            columns=sample_ids,
        ),
    }


def validate_distance_matrix(
    distance_matrix: pd.DataFrame, name: str, tolerance: float = 1e-10
) -> pd.DataFrame:
    """Raise unless the matrix is square, symmetric, and complete; return the checks."""
    values = distance_matrix.to_numpy(dtype=float)
    if values.shape[0] != values.shape[1]:
        raise ValueError(f"{name} distance matrix is not square: {values.shape}")
    if not distance_matrix.index.equals(distance_matrix.columns):
        raise ValueError(f"{name} distance matrix row and column labels differ")

    n_non_finite = int((~np.isfinite(values)).sum())
    max_diagonal = float(np.abs(np.diag(values)).max())
    max_asymmetry = float(np.abs(values - values.T).max())
    n_negative = int((values < -tolerance).sum())

    if n_non_finite:
        raise ValueError(f"{name} distance matrix has {n_non_finite} non-finite entries")
    if max_diagonal > tolerance:
        raise ValueError(f"{name} distance matrix diagonal is not zero: {max_diagonal:.2e}")
    if max_asymmetry > tolerance:
        raise ValueError(f"{name} distance matrix is not symmetric: {max_asymmetry:.2e}")
    if n_negative:
        raise ValueError(f"{name} distance matrix has {n_negative} negative entries")

    return pd.DataFrame(
        [
            {
                "metric": name,
                "n_samples": values.shape[0],
                "n_unique_pairs": values.shape[0] * (values.shape[0] - 1) // 2,
                "max_abs_diagonal": max_diagonal,
                "max_asymmetry": max_asymmetry,
                "n_non_finite": n_non_finite,
                "n_negative": n_negative,
            }
        ]
    )


def upper_triangle_pairs(
    distance_matrices: Mapping[str, pd.DataFrame],
    metadata: pd.DataFrame,
    group_cols: Sequence[str],
) -> pd.DataFrame:
    """Return every pair of samples once, with its distances and shared groups."""
    frames = []
    for name, distance_matrix in distance_matrices.items():
        values = distance_matrix.to_numpy(dtype=float)
        row_index, col_index = np.triu_indices_from(values, k=1)
        ids = distance_matrix.index.to_numpy()
        frame = pd.DataFrame(
            {
                "metric": name,
                "sample_i": ids[row_index],
                "sample_j": ids[col_index],
                "distance": values[row_index, col_index],
            }
        )
        for group_col in group_cols:
            levels = metadata[group_col].reindex(distance_matrix.index).to_numpy()
            left, right = levels[row_index], levels[col_index]
            both_present = pd.notna(left) & pd.notna(right)
            frame[f"{group_col}_i"] = left
            frame[f"{group_col}_j"] = right
            frame[f"same_{group_col}"] = np.where(both_present, left == right, np.nan)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def distance_summary_table(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """Return the distribution of the distances of every metric."""
    summary = (
        pairs_df.groupby("metric")["distance"]
        .describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        .reset_index()
    )
    skew = pairs_df.groupby("metric")["distance"].skew().rename("skew").reset_index()
    return summary.merge(skew, on="metric")


def within_between_distance_table(
    pairs_df: pd.DataFrame, group_col: str
) -> pd.DataFrame:
    """Return the distances split into within and between groups."""
    same_col = f"same_{group_col}"
    labelled = pairs_df[pairs_df[same_col].notna()].copy()
    labelled["pair_type"] = np.where(
        labelled[same_col].astype(bool), "within", "between"
    )
    labelled["group_col"] = group_col
    return labelled[["metric", "group_col", "pair_type", "distance"]]


def group_distance_summary(within_between_df: pd.DataFrame) -> pd.DataFrame:
    """Return the median distances within and between groups, and their separation."""
    rows = []
    grouped = within_between_df.groupby(["metric", "group_col"])
    for (metric, group_col), frame in grouped:
        within = frame.loc[frame["pair_type"] == "within", "distance"]
        between = frame.loc[frame["pair_type"] == "between", "distance"]
        overall_median = float(frame["distance"].median())
        within_median = float(within.median()) if len(within) else np.nan
        between_median = float(between.median()) if len(between) else np.nan
        rows.append(
            {
                "metric": metric,
                "group_col": group_col,
                "n_within_pairs": int(len(within)),
                "n_between_pairs": int(len(between)),
                "within_median": within_median,
                "between_median": between_median,
                "within_mean": float(within.mean()) if len(within) else np.nan,
                "between_mean": float(between.mean()) if len(between) else np.nan,
                "separation": (between_median - within_median) / overall_median,
            }
        )
    return pd.DataFrame(rows)


def metric_rank_correlation(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """Return the Spearman correlation between the two metrics."""
    wide = pairs_df.pivot_table(
        index=["sample_i", "sample_j"], columns="metric", values="distance"
    )
    metrics = list(wide.columns)
    rows = []
    for i, left in enumerate(metrics):
        for right in metrics[i + 1 :]:
            pair = wide[[left, right]].dropna()
            rho, p_value = spearmanr(pair[left], pair[right])
            rows.append(
                {
                    "metric_x": left,
                    "metric_y": right,
                    "spearman_rho": float(rho),
                    "p_value": float(p_value),
                    "n_pairs": len(pair),
                }
            )
    return pd.DataFrame(rows)


def save_distance_matrix(
    distance_matrix: pd.DataFrame, path: Path, id_col: str
) -> Path:
    """Write a distance matrix as a labelled CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = distance_matrix.copy()
    frame.index.name = id_col
    frame.to_csv(path)
    return path


def load_distance_matrix(path: Path, id_col: str) -> pd.DataFrame:
    """Return a distance matrix written by `save_distance_matrix`."""
    if not path.exists():
        raise FileNotFoundError(f"Missing distance matrix CSV: {path}")
    frame = pd.read_csv(path, index_col=0)
    if frame.index.name != id_col:
        raise ValueError(f"{path} index is {frame.index.name!r}, expected {id_col!r}")
    if not frame.index.equals(pd.Index(frame.columns)):
        raise ValueError(f"{path} row and column labels differ")
    return frame


def pca_subspace_distance_matrix(coordinates: pd.DataFrame, n_axes: int) -> pd.DataFrame:
    """Return the Euclidean distances on the leading `n_axes` PCA axes."""
    if n_axes < 1:
        raise ValueError("n_axes must be at least 1")
    if n_axes > coordinates.shape[1]:
        raise ValueError(
            f"n_axes={n_axes} exceeds the {coordinates.shape[1]} available components"
        )
    subspace = coordinates.iloc[:, :n_axes].to_numpy(dtype=float)
    return pd.DataFrame(
        squareform(pdist(subspace, metric="euclidean")),
        index=coordinates.index,
        columns=coordinates.index,
    )


def subspace_variance_table(
    proportion_explained: pd.Series, axis_counts: Sequence[int]
) -> pd.DataFrame:
    """Return the share of the variance retained by the leading axes."""
    cumulative = proportion_explained.cumsum()
    return pd.DataFrame(
        [
            {
                "n_axes": n_axes,
                "variance_retained": float(cumulative.iloc[n_axes - 1]),
                "variance_discarded": float(1.0 - cumulative.iloc[n_axes - 1]),
            }
            for n_axes in axis_counts
        ]
    )
