"""Find the clusters with DPClusO, and describe them."""

from __future__ import annotations

from typing import Sequence

import networkx as nx
import numpy as np
import pandas as pd

__all__ = [
    "cluster_density",
    "cluster_predictor_table",
    "cluster_table",
    "cover_summary_table",
    "dpcluso_clusters",
    "filter_cover",
    "format_mean_sd_table",
    "membership_matrix",
    "membership_table",
]


def cluster_density(graph: nx.Graph, nodes: set[str]) -> float:
    """Return the density of the subgraph of `nodes`; 1 for fewer than two nodes."""
    node_count = len(nodes)
    if node_count < 2:
        return 1.0
    edge_count = graph.subgraph(nodes).number_of_edges()
    return 2.0 * edge_count / (node_count * (node_count - 1))


def _edge_common_neighbour_weights(graph: nx.Graph) -> dict[tuple[str, str], int]:
    """Return the number of neighbours shared by the endpoints of every edge."""
    return {
        tuple(sorted((str(node_1), str(node_2)))): len(
            list(nx.common_neighbors(graph, node_1, node_2))
        )
        for node_1, node_2 in graph.edges()
    }


def _node_weight(
    graph: nx.Graph, node: str, edge_weights: dict[tuple[str, str], int]
) -> int:
    """Return the sum of the edge weights of a node."""
    return sum(
        edge_weights[tuple(sorted((str(node), str(neighbour))))]
        for neighbour in graph.neighbors(node)
    )


def _select_seed(graph: nx.Graph, edge_weights: dict[tuple[str, str], int]) -> str:
    """Return the node with the highest weight, or the highest degree if all weights are zero."""
    node_weights = {
        str(node): _node_weight(graph, str(node), edge_weights) for node in graph.nodes()
    }
    if max(node_weights.values(), default=0) > 0:
        return sorted(
            node_weights,
            key=lambda node: (-node_weights[node], -graph.degree(node), node),
        )[0]
    return sorted(
        (str(node) for node in graph.nodes()),
        key=lambda node: (-graph.degree(node), node),
    )[0]


def _edges_into_cluster(graph: nx.Graph, candidate: str, nodes: set[str]) -> int:
    """Return the number of edges from a node into a cluster."""
    return sum(1 for member in nodes if graph.has_edge(candidate, member))


def _cluster_property(graph: nx.Graph, candidate: str, nodes: set[str]) -> float:
    """Return how well a node is attached to a cluster, relative to the cluster density."""
    density = cluster_density(graph, nodes)
    if density <= 0 or not nodes:
        return 0.0
    return _edges_into_cluster(graph, candidate, nodes) / (density * len(nodes))


def _priority_nodes(
    graph: nx.Graph, nodes: set[str], edge_weights: dict[tuple[str, str], int]
) -> list[str]:
    """Return the neighbours of a cluster in order of priority."""
    neighbours: set[str] = set()
    for member in nodes:
        neighbours.update(str(node) for node in graph.neighbors(member))
    neighbours -= nodes

    rows = []
    for candidate in neighbours:
        weight_sum = sum(
            edge_weights.get(tuple(sorted((candidate, member))), 0)
            for member in nodes
            if graph.has_edge(candidate, member)
        )
        rows.append((-weight_sum, -_edges_into_cluster(graph, candidate, nodes), candidate))
    return [candidate for _, _, candidate in sorted(rows)]


def _grow_cluster(
    graph: nx.Graph,
    nodes: set[str],
    edge_weights: dict[tuple[str, str], int],
    density_threshold: float,
    cp_threshold: float,
) -> set[str]:
    """Return the cluster grown while both thresholds hold."""
    cluster = set(nodes)
    while True:
        added = None
        for candidate in _priority_nodes(graph, cluster, edge_weights):
            expanded = cluster | {candidate}
            if (
                cluster_density(graph, expanded) >= density_threshold
                and _cluster_property(graph, candidate, cluster) >= cp_threshold
            ):
                added = candidate
                break
        if added is None:
            return cluster
        cluster.add(added)


def dpcluso_clusters(
    graph: nx.Graph, density_threshold: float = 0.6, cp_threshold: float = 0.5
) -> list[set[str]]:
    """Return the DPClusO clusters, largest first."""
    remaining = nx.Graph(graph)
    seeds: list[set[str]] = []
    while remaining.number_of_edges() > 0:
        edge_weights = _edge_common_neighbour_weights(remaining)
        seed = _select_seed(remaining, edge_weights)
        cluster = _grow_cluster(
            remaining, {seed}, edge_weights, density_threshold, cp_threshold
        )
        seeds.append(cluster)
        remaining.remove_nodes_from(cluster)

    edge_weights = _edge_common_neighbour_weights(graph)
    expanded = [
        _grow_cluster(graph, cluster, edge_weights, density_threshold, cp_threshold)
        for cluster in seeds
    ]
    return sorted(expanded, key=lambda cluster: (-len(cluster), sorted(cluster)[0]))


def filter_cover(cover: Sequence[set[str]], min_size: int) -> list[set[str]]:
    """Return the clusters with at least `min_size` samples."""
    return [set(cluster) for cluster in cover if len(cluster) >= min_size]


def membership_matrix(cover: Sequence[set[str]], nodes: Sequence[str]) -> np.ndarray:
    """Return the boolean matrix of clusters by samples."""
    index_by_node = {str(node): index for index, node in enumerate(nodes)}
    matrix = np.zeros((len(cover), len(nodes)), dtype=bool)
    for cluster_index, cluster in enumerate(cover):
        for node in cluster:
            node_index = index_by_node.get(str(node))
            if node_index is not None:
                matrix[cluster_index, node_index] = True
    return matrix


def _comembership_counts(cover: Sequence[set[str]], nodes: Sequence[str]) -> np.ndarray:
    """Return the number of clusters shared by every pair of samples."""
    matrix = membership_matrix(cover, nodes).astype(np.int32)
    return matrix.T @ matrix


def _conductance(graph: nx.Graph, nodes: set[str]) -> float:
    """Return the conductance of a cluster; NaN when one side is empty."""
    complement = set(graph.nodes()) - set(nodes)
    if not nodes or not complement:
        return float("nan")
    return float(nx.conductance(graph, nodes, complement))


def cover_summary_table(graph: nx.Graph, cover: Sequence[set[str]], method: str) -> pd.DataFrame:
    """Return a one-row summary of the clusters."""
    nodes = [str(node) for node in graph.nodes()]
    memberships = membership_matrix(cover, nodes).sum(axis=0)
    covered = memberships > 0
    sizes = np.array([len(cluster) for cluster in cover], dtype=float)

    comembership = _comembership_counts(cover, nodes)
    index_by_node = {node: index for index, node in enumerate(nodes)}
    internal_edges = sum(
        1
        for u, v in graph.edges()
        if comembership[index_by_node[str(u)], index_by_node[str(v)]] > 0
    )

    densities = np.array([cluster_density(graph, cluster) for cluster in cover])
    conductances = np.array([_conductance(graph, cluster) for cluster in cover])

    return pd.DataFrame(
        [
            {
                "method": method,
                "n_clusters": len(cover),
                "n_nodes": len(nodes),
                "n_nodes_covered": int(covered.sum()),
                "node_coverage": float(covered.mean()) if len(nodes) else np.nan,
                "n_nodes_unclustered": int((~covered).sum()),
                "mean_memberships_per_covered_node": (
                    float(memberships[covered].mean()) if covered.any() else np.nan
                ),
                "max_memberships": int(memberships.max()) if len(nodes) else 0,
                "overlap_fraction": (
                    float((memberships[covered] > 1).mean()) if covered.any() else np.nan
                ),
                "size_min": float(sizes.min()) if len(cover) else np.nan,
                "size_median": float(np.median(sizes)) if len(cover) else np.nan,
                "size_max": float(sizes.max()) if len(cover) else np.nan,
                "mean_density": float(densities.mean()) if len(cover) else np.nan,
                "size_weighted_mean_density": (
                    float(np.average(densities, weights=sizes)) if len(cover) else np.nan
                ),
                "mean_conductance": (
                    float(np.nanmean(conductances)) if len(cover) else np.nan
                ),
                "intra_cluster_edge_fraction": (
                    internal_edges / graph.number_of_edges()
                    if graph.number_of_edges()
                    else np.nan
                ),
            }
        ]
    )


def cluster_table(
    graph: nx.Graph,
    cover: Sequence[set[str]],
    metadata: pd.DataFrame,
    group_cols: Sequence[str],
    method: str,
) -> pd.DataFrame:
    """Return the size, structure, overlap, and dominant groups of every cluster."""
    nodes = [str(node) for node in graph.nodes()]
    memberships = membership_matrix(cover, nodes).sum(axis=0)
    membership_by_node = dict(zip(nodes, memberships))

    rows = []
    for cluster_index, cluster in enumerate(cover, start=1):
        members = sorted(cluster)
        row = {
            "method": method,
            "cluster_id": cluster_index,
            "size": len(members),
            "n_internal_edges": graph.subgraph(members).number_of_edges(),
            "density": cluster_density(graph, cluster),
            "conductance": _conductance(graph, cluster),
            "exclusive_fraction": float(
                np.mean([membership_by_node[node] == 1 for node in members])
            ),
        }
        for group_col in group_cols:
            counts = metadata.loc[members, group_col].value_counts()
            row[f"{group_col}_dominant"] = counts.index[0] if len(counts) else None
            row[f"{group_col}_purity"] = (
                float(counts.iloc[0] / len(members)) if len(counts) else np.nan
            )
            row[f"{group_col}_n_levels"] = int(counts.size)
        rows.append(row)
    return pd.DataFrame(rows)


def membership_table(
    graph: nx.Graph,
    cover: Sequence[set[str]],
    metadata: pd.DataFrame,
    group_cols: Sequence[str],
    method: str,
) -> pd.DataFrame:
    """Return the clusters of every sample."""
    nodes = [str(node) for node in graph.nodes()]
    cluster_ids: dict[str, list[int]] = {node: [] for node in nodes}
    for cluster_index, cluster in enumerate(cover, start=1):
        for node in cluster:
            if str(node) in cluster_ids:
                cluster_ids[str(node)].append(cluster_index)

    rows = []
    for node in nodes:
        row = {
            "method": method,
            "sample_id": node,
            "degree": graph.degree(node),
            "n_memberships": len(cluster_ids[node]),
            "cluster_ids": ";".join(str(value) for value in cluster_ids[node]),
        }
        for group_col in group_cols:
            row[group_col] = metadata.at[node, group_col]
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_predictor_table(
    cover: Sequence[set[str]],
    predictors: pd.DataFrame,
    predictor_cols: Sequence[str],
    method: str,
    nodes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return the mean and SD of every variable in every cluster and in the reference groups."""
    columns = list(predictor_cols)
    missing = [column for column in columns if column not in predictors.columns]
    if missing:
        raise KeyError(f"The predictor table has no column(s): {missing}")

    universe = [str(node) for node in (nodes if nodes is not None else predictors.index)]
    covered = {str(node) for cluster in cover for node in cluster}
    groups: list[tuple[str, object, set[str]]] = [
        (f"cluster {index}", index, {str(node) for node in cluster})
        for index, cluster in enumerate(cover, start=1)
    ]
    groups.append(("unclustered", None, {node for node in universe if node not in covered}))
    groups.append(("all samples", None, set(universe)))

    rows = []
    for group, cluster_id, members in groups:
        values = predictors.reindex(sorted(members))[columns]
        for column in columns:
            series = values[column].dropna()
            rows.append(
                {
                    "method": method,
                    "group": group,
                    "cluster_id": cluster_id,
                    "size": len(members),
                    "predictor": column,
                    "n_observed": int(series.size),
                    "mean": float(series.mean()) if series.size else np.nan,
                    "sd": float(series.std(ddof=1)) if series.size > 1 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _column_decimals(means: pd.Series, sds: pd.Series, max_decimals: int) -> int:
    """Return the number of decimals for one variable."""

    def places(value: float, significant: int) -> int:
        if not np.isfinite(value) or value <= 0:
            return 2
        return int(max(0, significant - 1 - np.floor(np.log10(value))))

    finite_means = means.abs().replace(0.0, np.nan).dropna()
    finite_sds = sds.abs().replace(0.0, np.nan).dropna()
    mean_places = places(float(finite_means.median()), 3) if len(finite_means) else 2
    sd_places = places(float(finite_sds.median()), 2) if len(finite_sds) else 2
    return int(min(max(mean_places, sd_places), max_decimals))


def format_mean_sd_table(
    predictor_df: pd.DataFrame,
    predictor_cols: Sequence[str],
    max_decimals: int = 4,
) -> pd.DataFrame:
    """Return the means and SDs as text, one row per cluster."""
    decimals = {
        column: _column_decimals(
            predictor_df.loc[predictor_df["predictor"] == column, "mean"],
            predictor_df.loc[predictor_df["predictor"] == column, "sd"],
            max_decimals,
        )
        for column in predictor_cols
    }

    def cell(row: pd.Series) -> str:
        if not np.isfinite(row["mean"]):
            return "n/a"
        places = decimals.get(row["predictor"], 2)
        mean_text = f"{row['mean']:.{places}f}"
        if not np.isfinite(row["sd"]):
            return f"{mean_text} ± n/a"
        return f"{mean_text} ± {row['sd']:.{places}f}"

    frame = predictor_df.assign(cell=predictor_df.apply(cell, axis=1))
    wide = frame.pivot(index="group", columns="predictor", values="cell")
    sizes = frame.groupby("group")["size"].first()
    observed = (
        frame.groupby("group")["n_observed"].min().rename("n_observed_min")
    )

    cluster_rows = [group for group in wide.index if group.startswith("cluster ")]
    cluster_rows.sort(key=lambda group: (-int(sizes[group]), int(group.split()[1])))
    reference_rows = [group for group in ["unclustered", "all samples"] if group in wide.index]
    wide = wide.loc[cluster_rows + reference_rows, list(predictor_cols)]
    wide.insert(0, "n_observed_min", observed.loc[wide.index].astype(int))
    wide.insert(0, "size", sizes.loc[wide.index].astype(int))
    wide.index.name = "group"
    return wide
