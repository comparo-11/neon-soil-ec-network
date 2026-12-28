"""Build and describe the mutual k-nearest-neighbour networks."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import networkx as nx
import numpy as np
import pandas as pd

__all__ = [
    "mutual_knn_adjacency",
    "build_mutual_knn_graph",
    "knn_sweep_table",
    "knn_sweep_grid",
    "graph_summary_table",
    "edge_table",
    "node_metrics_table",
    "group_agreement_table",
    "detect_communities",
    "community_summary_table",
    "community_crosstab",
    "save_graphml",
]


def mutual_knn_adjacency(distance_matrix: pd.DataFrame, k: int) -> np.ndarray:
    """Return the boolean adjacency matrix of the mutual k-NN network."""
    n_samples = distance_matrix.shape[0]
    if k < 1:
        raise ValueError("k must be at least 1")
    if k >= n_samples:
        raise ValueError(f"k must be smaller than the sample count ({n_samples})")

    values = distance_matrix.to_numpy(dtype=float).copy()
    np.fill_diagonal(values, np.inf)

    neighbours = np.argpartition(values, kth=k - 1, axis=1)[:, :k]
    directed = np.zeros((n_samples, n_samples), dtype=bool)
    np.put_along_axis(directed, neighbours, True, axis=1)
    return directed & directed.T


def build_mutual_knn_graph(distance_matrix: pd.DataFrame, k: int) -> nx.Graph:
    """Return the mutual k-NN network, with distances and similarities on the edges."""
    adjacency = mutual_knn_adjacency(distance_matrix, k)
    sample_ids = distance_matrix.index.astype(str).to_numpy()

    graph = nx.Graph()
    graph.add_nodes_from(sample_ids)

    values = distance_matrix.to_numpy(dtype=float)
    row_index, col_index = np.where(np.triu(adjacency, k=1))
    for i, j in zip(row_index, col_index):
        distance = float(values[i, j])
        graph.add_edge(
            sample_ids[i],
            sample_ids[j],
            distance=distance,
            similarity_weight=1.0 / (1.0 + distance),
        )
    graph.graph["k_neighbors"] = k
    graph.graph["knn_edge_rule"] = "mutual"
    return graph


def knn_sweep_table(
    distance_matrix: pd.DataFrame, k_values: Iterable[int], metric: str
) -> pd.DataFrame:
    """Return how the network changes with k."""
    n_samples = distance_matrix.shape[0]
    sorted_distances = np.sort(
        np.where(
            np.eye(n_samples, dtype=bool), np.inf, distance_matrix.to_numpy(dtype=float)
        ),
        axis=1,
    )
    rows = []
    for k in k_values:
        graph = build_mutual_knn_graph(distance_matrix, k)
        components = sorted(nx.connected_components(graph), key=len, reverse=True)
        degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
        rows.append(
            {
                "metric": metric,
                "k": k,
                "n_edges": graph.number_of_edges(),
                "mean_degree": float(degrees.mean()),
                "max_degree": int(degrees.max()),
                "n_isolated": int((degrees == 0).sum()),
                "isolated_fraction": float((degrees == 0).mean()),
                "n_components": len(components),
                "largest_component_size": len(components[0]) if components else 0,
                "largest_component_fraction": (
                    len(components[0]) / n_samples if components else 0.0
                ),
                "reciprocity_rate": graph.number_of_edges() / (n_samples * k / 2.0),
                "median_nn_distance_ratio": float(
                    np.median(sorted_distances[:, 0] / sorted_distances[:, k - 1])
                ),
            }
        )
    return pd.DataFrame(rows)


def knn_sweep_grid(
    distance_matrices: "Mapping[str, pd.DataFrame]", k_values: Iterable[int]
) -> pd.DataFrame:
    """Return the k sweep of several distance matrices."""
    return pd.concat(
        [knn_sweep_table(matrix, k_values, label) for label, matrix in distance_matrices.items()],
        ignore_index=True,
    )


def graph_summary_table(graph: nx.Graph, metric: str) -> pd.DataFrame:
    """Return a one-row summary of a network."""
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
    edge_distances = np.array(
        [data["distance"] for _, _, data in graph.edges(data=True)], dtype=float
    )
    return pd.DataFrame(
        [
            {
                "metric": metric,
                "k": graph.graph.get("k_neighbors"),
                "knn_edge_rule": graph.graph.get("knn_edge_rule"),
                "n_nodes": graph.number_of_nodes(),
                "n_edges": graph.number_of_edges(),
                "mean_degree": float(degrees.mean()),
                "median_degree": float(np.median(degrees)),
                "max_degree": int(degrees.max()),
                "n_isolated": int((degrees == 0).sum()),
                "n_components": len(components),
                "largest_component_size": len(components[0]) if components else 0,
                "edge_distance_min": float(edge_distances.min()) if len(edge_distances) else np.nan,
                "edge_distance_median": (
                    float(np.median(edge_distances)) if len(edge_distances) else np.nan
                ),
                "edge_distance_max": float(edge_distances.max()) if len(edge_distances) else np.nan,
            }
        ]
    )


def edge_table(
    graph: nx.Graph,
    metadata: pd.DataFrame,
    group_cols: Sequence[str],
    metric: str,
) -> pd.DataFrame:
    """Return every edge, with its distance and shared groups."""
    rows = []
    for left, right, data in graph.edges(data=True):
        row = {
            "metric": metric,
            "k": graph.graph.get("k_neighbors"),
            "sample_i": left,
            "sample_j": right,
            "distance": data["distance"],
            "similarity_weight": data["similarity_weight"],
        }
        for group_col in group_cols:
            left_level = metadata.at[left, group_col]
            right_level = metadata.at[right, group_col]
            row[f"{group_col}_i"] = left_level
            row[f"{group_col}_j"] = right_level
            row[f"same_{group_col}"] = bool(left_level == right_level)
        rows.append(row)
    return pd.DataFrame(rows)


def node_metrics_table(
    graph: nx.Graph,
    metadata: pd.DataFrame,
    group_cols: Sequence[str],
    metric: str,
) -> pd.DataFrame:
    """Return the degree, clustering, component, and same-group neighbours of every sample."""
    degree_by_node = dict(graph.degree())
    clustering_by_node = nx.clustering(graph, weight="similarity_weight")

    component_id_by_node: dict[str, int] = {}
    component_size_by_node: dict[str, int] = {}
    for component_id, component in enumerate(
        sorted(nx.connected_components(graph), key=len, reverse=True), start=1
    ):
        for node in component:
            component_id_by_node[node] = component_id
            component_size_by_node[node] = len(component)

    rows = []
    for node in graph.nodes():
        neighbours = list(graph.neighbors(node))
        row = {
            "metric": metric,
            "k": graph.graph.get("k_neighbors"),
            "sample_id": node,
            "degree": degree_by_node[node],
            "clustering": clustering_by_node[node],
            "component_id": component_id_by_node[node],
            "component_size": component_size_by_node[node],
        }
        for group_col in group_cols:
            level = metadata.at[node, group_col]
            row[group_col] = level
            row[f"same_{group_col}_neighbour_fraction"] = (
                float(np.mean([metadata.at[n, group_col] == level for n in neighbours]))
                if neighbours
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def group_agreement_table(
    graph: nx.Graph,
    metadata: pd.DataFrame,
    group_cols: Sequence[str],
    metric: str,
) -> pd.DataFrame:
    """Return the share of same-group edges, compared with random pairs."""
    nodes = list(graph.nodes())
    rows = []
    for group_col in group_cols:
        levels = metadata.loc[nodes, group_col]
        level_counts = levels.value_counts()
        n_total = int(level_counts.sum())
        same_level_pairs = float((level_counts * (level_counts - 1) / 2).sum())
        total_pairs = n_total * (n_total - 1) / 2.0
        expected = same_level_pairs / total_pairs

        same_edges = [
            metadata.at[left, group_col] == metadata.at[right, group_col]
            for left, right in graph.edges()
        ]
        observed = float(np.mean(same_edges)) if same_edges else np.nan

        nx.set_node_attributes(
            graph, {node: str(metadata.at[node, group_col]) for node in nodes}, group_col
        )
        assortativity = nx.attribute_assortativity_coefficient(graph, group_col)

        rows.append(
            {
                "metric": metric,
                "k": graph.graph.get("k_neighbors"),
                "group_col": group_col,
                "n_levels": int(level_counts.size),
                "n_edges": len(same_edges),
                "same_group_edges": int(np.sum(same_edges)),
                "observed_fraction": observed,
                "expected_fraction": expected,
                "enrichment": observed / expected if expected else np.nan,
                "assortativity": float(assortativity),
            }
        )
    return pd.DataFrame(rows)


def detect_communities(graph: nx.Graph, random_state: int) -> dict[str, int]:
    """Return the Louvain community of every sample, numbered by size."""
    communities = nx.community.louvain_communities(
        graph, weight="similarity_weight", seed=random_state
    )
    ordered = sorted(communities, key=len, reverse=True)
    return {
        node: community_id
        for community_id, community in enumerate(ordered, start=1)
        for node in community
    }


def community_summary_table(
    graph: nx.Graph,
    community_by_node: dict[str, int],
    metadata: pd.DataFrame,
    group_cols: Sequence[str],
    metric: str,
) -> pd.DataFrame:
    """Return the size and dominant groups of every community."""
    communities = [
        {node for node, community_id in community_by_node.items() if community_id == target}
        for target in sorted(set(community_by_node.values()))
    ]
    modularity = nx.community.modularity(graph, communities, weight="similarity_weight")

    rows = []
    for community_id, community in enumerate(communities, start=1):
        members = sorted(community)
        row = {
            "metric": metric,
            "k": graph.graph.get("k_neighbors"),
            "community_id": community_id,
            "size": len(members),
            "modularity": modularity,
        }
        for group_col in group_cols:
            levels = metadata.loc[members, group_col]
            counts = levels.value_counts()
            row[f"{group_col}_dominant"] = counts.index[0] if len(counts) else None
            row[f"{group_col}_purity"] = float(counts.iloc[0] / len(members)) if len(counts) else np.nan
            row[f"{group_col}_n_levels"] = int(counts.size)
        rows.append(row)
    return pd.DataFrame(rows)


def community_crosstab(
    community_by_node: dict[str, int], metadata: pd.DataFrame, group_col: str
) -> pd.DataFrame:
    """Return the number of samples per community and group."""
    frame = pd.DataFrame(
        {
            "community_id": pd.Series(community_by_node),
            group_col: metadata[group_col].reindex(pd.Series(community_by_node).index),
        }
    )
    return pd.crosstab(frame["community_id"], frame[group_col])


def save_graphml(
    graph: nx.Graph,
    path: Path,
    metadata: pd.DataFrame,
    group_cols: Sequence[str],
    community_by_node: dict[str, int] | None = None,
) -> Path:
    """Write the network as GraphML, with groups and communities as node attributes."""
    export_graph = graph.copy()
    for group_col in group_cols:
        nx.set_node_attributes(
            export_graph,
            {
                node: ("NA" if pd.isna(metadata.at[node, group_col]) else str(metadata.at[node, group_col]))
                for node in export_graph.nodes()
            },
            group_col,
        )
    if community_by_node is not None:
        nx.set_node_attributes(
            export_graph,
            {node: int(community_by_node[node]) for node in export_graph.nodes()},
            "community_id",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(export_graph, path)
    return path
