"""Run the PCA of the CLR-transformed EC composition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ec_network.composition.workflow import CompositionWorkflowConfig

__all__ = [
    "PcaResult",
    "axis_labels",
    "run_pca",
    "scree_frame",
    "top_loadings",
]


@dataclass(frozen=True)
class PcaResult:
    """Hold the coordinates, loadings, and explained variance of a PCA."""

    coordinates: pd.DataFrame
    loadings: pd.DataFrame
    proportion_explained: pd.Series
    eigenvalues: pd.Series


def axis_labels(n_axes: int, prefix: str) -> list[str]:
    """Return the axis names, such as `PC1`."""
    return [f"{prefix}{i}" for i in range(1, n_axes + 1)]


def run_pca(matrix: pd.DataFrame, config: CompositionWorkflowConfig) -> PcaResult:
    """Return the PCA of the CLR matrix, without standardizing the columns."""
    n_components = min(config.n_components, min(matrix.shape) - 1)
    model = PCA(
        n_components=n_components, svd_solver="randomized", random_state=config.random_state
    )
    scores = model.fit_transform(matrix.to_numpy(dtype=float))
    labels = axis_labels(n_components, config.axis_label_prefix)
    return PcaResult(
        coordinates=pd.DataFrame(scores, index=matrix.index, columns=labels),
        loadings=pd.DataFrame(model.components_.T, index=matrix.columns, columns=labels),
        proportion_explained=pd.Series(
            model.explained_variance_ratio_, index=labels, name="proportion_explained"
        ),
        eigenvalues=pd.Series(model.explained_variance_, index=labels, name="eigenvalue"),
    )


def scree_frame(proportion: pd.Series) -> pd.DataFrame:
    """Return the explained variance per axis and cumulatively."""
    frame = proportion.to_frame().reset_index()
    frame.columns = ["axis", "proportion_explained"]
    frame["cumulative"] = frame["proportion_explained"].cumsum()
    return frame


def top_loadings(loadings: pd.DataFrame, axis: str, n_top: int) -> pd.DataFrame:
    """Return the ECs with the largest absolute loadings on one axis."""
    series = loadings[axis]
    ordered = series.reindex(series.abs().sort_values(ascending=False).index).head(n_top)
    frame = ordered.to_frame("loading").reset_index()
    frame.columns = ["ec", "loading"]
    frame["direction"] = np.where(frame["loading"] >= 0, "positive", "negative")
    return frame
