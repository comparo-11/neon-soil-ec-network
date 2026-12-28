"""Load what the DPClusO scripts and notebooks read."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from ec_network.composition.distances import load_distance_matrix
from ec_network.composition.network import build_mutual_knn_graph
from ec_network.composition.workflow import (
    CompositionWorkflowConfig,
    attach_group_metadata,
    load_csv,
    validate_required_columns,
    validate_unique_keys,
)
from ec_network.config import (
    VARIABLES,
    DpclusoConfig,
    load_config,
    metadata_path,
    predictors_path,
)

from .cover_io import graph_fingerprint, load_cover

__all__ = [
    "DpclusoContext",
    "load_config",
    "load_config_from_args",
    "load_context",
]

DIAGNOSTIC_COLS = ["collect_year"]

LOADABLE = ("graph", "metadata", "predictors", "cover")


def load_config_from_args(description: str | None = None) -> DpclusoConfig:
    """Return the settings of `config.yaml`, with `k` from `--k` if it is given."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--k", type=int, help="k of the mutual k-NN network, instead of the one in config.yaml")
    return load_config(parser.parse_args().k)


@dataclass
class DpclusoContext:
    """Hold the network, metadata, variables, and clusters; raise if a missing one is used."""

    config: DpclusoConfig
    workflow: CompositionWorkflowConfig
    predictor_cols: list[str] = field(default_factory=list)
    diagnostic_cols: list[str] = field(default_factory=list)
    _graph: nx.Graph | None = None
    _graph_hash: str | None = None
    _nodes: list[str] | None = None
    _metadata: pd.DataFrame | None = None
    _predictors: pd.DataFrame | None = None
    _reference_cover: list[set[str]] | None = None

    def _require(self, value: Any, attribute: str, need: str) -> Any:
        """Return a loaded value; raise if it was not loaded."""
        if value is None:
            raise AttributeError(
                f"`{attribute}` was not loaded: pass {need!r} in `need=` to `load_context`."
            )
        return value

    @property
    def graph(self) -> nx.Graph:
        """Return the network."""
        return self._require(self._graph, "graph", "graph")

    @property
    def graph_hash(self) -> str:
        """Return the hash of the network."""
        return self._require(self._graph_hash, "graph_hash", "graph")

    @property
    def nodes(self) -> list[str]:
        """Return the samples in the order of every matrix and table."""
        return self._require(self._nodes, "nodes", "graph")

    @property
    def metadata(self) -> pd.DataFrame:
        """Return the metadata of the samples."""
        return self._require(self._metadata, "metadata", "metadata")

    @property
    def predictors(self) -> pd.DataFrame:
        """Return the variables of the samples, with `collect_year`."""
        return self._require(self._predictors, "predictors", "predictors")

    @property
    def reference_cover(self) -> list[set[str]]:
        """Return the clusters."""
        return self._require(self._reference_cover, "reference_cover", "cover")

    @property
    def group_cols(self) -> list[str]:
        """Return the domain and site columns."""
        return [self.workflow.domain_col, self.workflow.site_col]

    @property
    def null_cols(self) -> list[str]:
        """Return the columns of the permutation tests, predictors first."""
        return list(self.predictor_cols) + list(self.diagnostic_cols)

    @property
    def site_of_sample(self) -> pd.Series:
        """Return the site of every sample."""
        sites = self.metadata.reindex(self.nodes)[self.workflow.site_col]
        if sites.isna().any():
            raise ValueError(
                f"{int(sites.isna().sum())} network samples have no {self.workflow.site_col}"
            )
        return sites

    @property
    def reference_label(self) -> str:
        """Return the label of the thresholds in the tables."""
        return self.config.reference_label

    def read_table(self, step: str, filename: str) -> pd.DataFrame:
        """Return a table written by the script `step`."""
        path = self.config.table_dir(step) / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run `{step}` first.")
        return pd.read_csv(path, float_precision="round_trip")

    def values_matrix(self) -> np.ndarray:
        """Return the matrix of samples by columns of the permutation tests."""
        return self.predictors.loc[self.nodes, self.null_cols].to_numpy(dtype=float)


def _expand_needs(need: Iterable[str]) -> set[str]:
    """Return the requested pieces, with the network they depend on."""
    requested = set(need)
    unknown = sorted(requested - set(LOADABLE))
    if unknown:
        raise ValueError(f"Unknown `need` entries {unknown}; available: {list(LOADABLE)}.")
    return requested | {"graph"} if requested else requested


def load_context(
    config: DpclusoConfig,
    need: Sequence[str] = ("graph", "metadata", "predictors", "cover"),
) -> DpclusoContext:
    """Return a context with the pieces named in `need`."""
    loaded = _expand_needs(need)
    workflow = CompositionWorkflowConfig(random_state=config.random_state)
    context = DpclusoContext(config=config, workflow=workflow)

    if "graph" in loaded:
        distance_matrix = load_distance_matrix(config.distance_matrix_path, workflow.id_col)
        distance_matrix.index = distance_matrix.index.astype(str)
        distance_matrix.columns = distance_matrix.index
        context._graph = build_mutual_knn_graph(distance_matrix, config.k)
        context._nodes = [str(node) for node in context._graph.nodes()]
        context._graph_hash = graph_fingerprint(context._graph)

    if "metadata" in loaded:
        metadata_df = load_csv(metadata_path, "metagenome metadata")
        metadata = attach_group_metadata(context.nodes, metadata_df, workflow)
        metadata.index = metadata.index.astype(str)
        context._metadata = metadata

    if "predictors" in loaded:
        context.predictor_cols, context._predictors = _load_predictors(context)
        context.diagnostic_cols = list(DIAGNOSTIC_COLS)

    if "cover" in loaded:
        context._reference_cover = load_cover(config.cover_reference_path, context.graph_hash)

    return context


def _load_predictors(context: DpclusoContext) -> tuple[list[str], pd.DataFrame]:
    """Return the variable names, and their table with `collect_year`."""
    workflow, nodes = context.workflow, context.nodes
    predictors_df = load_csv(predictors_path, "predictor table")
    validate_required_columns(predictors_df, [workflow.id_col] + VARIABLES, "predictors.csv")
    validate_unique_keys(predictors_df, [workflow.id_col], "predictors.csv")
    predictors = predictors_df.assign(
        **{workflow.id_col: predictors_df[workflow.id_col].astype(str)}
    ).set_index(workflow.id_col)
    unmatched = [node for node in nodes if node not in predictors.index]
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} network samples are absent from predictors.csv: {unmatched[:5]}"
        )

    metadata_df = load_csv(metadata_path, "metagenome metadata")
    date_col = workflow.collect_date_col
    validate_required_columns(metadata_df, [workflow.id_col, date_col], metadata_path.name)
    collect_year = (
        metadata_df.assign(
            **{workflow.id_col: metadata_df[workflow.id_col].astype(str)},
            collect_year=pd.to_datetime(metadata_df[date_col], errors="coerce", utc=True).dt.year,
        )
        .drop_duplicates(workflow.id_col)
        .set_index(workflow.id_col)["collect_year"]
        .reindex(nodes)
    )
    if collect_year.isna().any():
        unparsed = collect_year.index[collect_year.isna()].tolist()
        raise ValueError(
            f"{len(unparsed)} network samples have no parsable {date_col}: {unparsed[:5]}"
        )
    predictors["collect_year"] = collect_year.astype(float)
    return list(VARIABLES), predictors
