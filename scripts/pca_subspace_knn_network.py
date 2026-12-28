"""Compute the distance matrix on the leading PCA axes, which the clusters are built on."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ec_network.composition.distances import (
    load_distance_matrix,
    pca_subspace_distance_matrix,
    save_distance_matrix,
    subspace_variance_table,
    upper_triangle_pairs,
)
from ec_network.composition.network import (
    build_mutual_knn_graph,
    community_crosstab,
    community_summary_table,
    detect_communities,
    edge_table,
    graph_summary_table,
    group_agreement_table,
    knn_sweep_grid,
    node_metrics_table,
    save_graphml,
)
from ec_network.composition.ordination import run_pca, scree_frame
from ec_network.composition.transforms import clr_transform
from ec_network.composition.workflow import (
    CompositionWorkflowConfig,
    load_analysis_inputs,
)
from ec_network.config import load_config, table_dirs
from ec_network.output import write_tables

N_COMPONENTS = 25
AXIS_COUNTS = [10, 15]
FULL_SPACE_LABEL = "full CLR"
K_SWEEP = [5, 10, 15, 20, 25, 30]
K_NETWORK = 5


def pca_crosscheck_table(coordinates: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Return the correlation of every axis with the same axis of `clr_pca_ordination.py`."""
    rows = []
    for axis in [column for column in reference.columns if column in coordinates.columns]:
        correlation = float(
            np.corrcoef(coordinates.loc[reference.index, axis], reference[axis])[0, 1]
        )
        rows.append({"axis": axis, "pearson_r": correlation, "abs_r": abs(correlation)})
    return pd.DataFrame(rows)


def subspace_comparison_table(
    matrices: dict[str, pd.DataFrame], pairs_df: pd.DataFrame
) -> pd.DataFrame:
    """Return the agreement of every subspace distance with the full-space distance."""
    wide = pairs_df.pivot_table(
        index=["sample_i", "sample_j"], columns="metric", values="distance"
    )
    rows = []
    for label, matrix in matrices.items():
        distances = matrix.to_numpy(dtype=float).copy()
        np.fill_diagonal(distances, np.inf)
        distances = np.sort(distances, axis=1)
        rows.append(
            {
                "subspace": label,
                "spearman_rho_vs_full": float(
                    spearmanr(wide[label], wide[FULL_SPACE_LABEL])[0]
                ),
                "median_distance": float(wide[label].median()),
                "median_nn_distance_ratio": float(
                    np.median(distances[:, 0] / distances[:, K_NETWORK - 1])
                ),
            }
        )
    return pd.DataFrame(rows)


def edge_overlap_table(graphs: dict[str, nx.Graph], selected: str) -> pd.DataFrame:
    """Return the number of edges shared by the subspace and full-space networks."""
    edges = {label: {frozenset(edge) for edge in graph.edges()} for label, graph in graphs.items()}
    n_shared = len(edges[selected] & edges[FULL_SPACE_LABEL])
    n_union = len(edges[selected] | edges[FULL_SPACE_LABEL])
    n_full = len(edges[FULL_SPACE_LABEL])
    return pd.DataFrame(
        [
            {
                "graph_x": selected,
                "graph_y": FULL_SPACE_LABEL,
                "k": K_NETWORK,
                "n_edges_x": len(edges[selected]),
                "n_edges_y": n_full,
                "n_shared_edges": n_shared,
                "jaccard": n_shared / n_union if n_union else float("nan"),
                "shared_over_full_space_edges": n_shared / n_full if n_full else float("nan"),
            }
        ]
    )


def main() -> None:
    dpcluso = load_config()
    n_axes = dpcluso.n_axes
    selected = f"{n_axes} axes"
    axis_counts = sorted({*AXIS_COUNTS, n_axes})

    config = CompositionWorkflowConfig(n_components=N_COMPONENTS)
    inputs = load_analysis_inputs(config)
    metadata = inputs.metadata
    metadata.index = metadata.index.astype(str)
    group_cols = [config.domain_col, config.site_col]

    pca = run_pca(
        clr_transform(inputs.counts, config.clr_pseudocount, config.clr_min_prevalence), config
    )
    coordinates = pca.coordinates
    coordinates.index = coordinates.index.astype(str)
    ordination = pd.read_csv(
        table_dirs["clr_pca_ordination"] / "pca_coordinates.csv", index_col=0
    )
    ordination.index = ordination.index.astype(str)

    full_distance = load_distance_matrix(
        table_dirs["distance_matrix"] / "aitchison_distance_matrix.csv", config.id_col
    )
    full_distance.index = full_distance.index.astype(str)
    full_distance.columns = full_distance.index
    if not full_distance.index.equals(coordinates.index):
        raise ValueError("Full-space distance matrix and PCA coordinates disagree on sample order")

    matrices = {f"{n} axes": pca_subspace_distance_matrix(coordinates, n) for n in axis_counts}
    matrices[FULL_SPACE_LABEL] = full_distance
    save_distance_matrix(matrices[selected], dpcluso.distance_matrix_path, config.id_col)

    graphs = {
        label: build_mutual_knn_graph(matrices[label], K_NETWORK)
        for label in (selected, FULL_SPACE_LABEL)
    }
    communities = detect_communities(graphs[selected], config.random_state)
    save_graphml(
        graphs[selected],
        dpcluso.distance_matrix_path.parent / f"aitchison_pca{n_axes}_mutual_knn_k{K_NETWORK}.graphml",
        metadata,
        group_cols,
        communities,
    )

    grid_df = knn_sweep_grid(matrices, K_SWEEP)
    tables = {
        "scree": scree_frame(pca.proportion_explained),
        "pca_crosscheck": pca_crosscheck_table(coordinates, ordination),
        "subspace_variance": subspace_variance_table(
            pca.proportion_explained, axis_counts
        ),
        "subspace_comparison": subspace_comparison_table(
            matrices, upper_triangle_pairs(matrices, metadata, group_cols)
        ),
        "subspace_k_grid": grid_df.assign(subspace=grid_df["metric"]),
        "graph_summary": pd.concat(
            [graph_summary_table(graph, label) for label, graph in graphs.items()],
            ignore_index=True,
        ),
        "edge_overlap": edge_overlap_table(graphs, selected),
        "edges": edge_table(graphs[selected], metadata, group_cols, selected),
        "node_metrics": node_metrics_table(
            graphs[selected], metadata, group_cols, selected
        ),
        "group_agreement": pd.concat(
            [
                group_agreement_table(graph, metadata, group_cols, label)
                for label, graph in graphs.items()
            ],
            ignore_index=True,
        ),
        "community_summary": community_summary_table(
            graphs[selected], communities, metadata, group_cols, selected
        ),
    }
    tables[f"community_{config.domain_col}_crosstab"] = community_crosstab(
        communities, metadata, config.domain_col
    ).reset_index()

    table_dir = table_dirs["pca_subspace_knn_network"]
    write_tables(table_dir, tables)
    print(f"Distance matrix on {selected}: {dpcluso.distance_matrix_path}")
    print(f"Tables in {table_dir}")


if __name__ == "__main__":
    main()
