"""Run the CLR transform and PCA of the EC composition."""

from __future__ import annotations

from ec_network.composition.diagnostics import depth_correlation_table
from ec_network.composition.ordination import run_pca, scree_frame, top_loadings
from ec_network.composition.transforms import (
    clr_transform,
    prevalence,
    prevalence_threshold_table,
    summarize_transformed_matrices,
)
from ec_network.composition.workflow import (
    CompositionWorkflowConfig,
    load_analysis_inputs,
    summarize_depth,
    summarize_year_counts,
)
from ec_network.config import table_dirs
from ec_network.output import write_tables

N_COMPONENTS = 10
LOADING_AXES = ["PC1", "PC2"]
N_TOP_LOADINGS = 15
N_DEPTH_AXES = 5


def main() -> None:
    config = CompositionWorkflowConfig(n_components=N_COMPONENTS)
    inputs = load_analysis_inputs(config)
    counts, metadata = inputs.counts, inputs.metadata

    clr_matrix = clr_transform(counts, config.clr_pseudocount, config.clr_min_prevalence)
    pca = run_pca(clr_matrix, config)

    tables = {
        "input_summary": inputs.input_summary_df,
        "dropped_ec_audit": inputs.dropped_ec_audit_df,
        "depth_summary": summarize_depth(metadata, config),
        "year_counts": summarize_year_counts(metadata, config),
        "ec_prevalence": prevalence(counts).rename_axis("ec").reset_index(name="prevalence"),
        "prevalence_thresholds": prevalence_threshold_table(counts),
        "transform_summary": summarize_transformed_matrices(
            {"raw_counts": counts, "clr": clr_matrix}
        ),
        "scree": scree_frame(pca.proportion_explained),
        "pca_coordinates": pca.coordinates.join(metadata).reset_index(),
        "depth_correlations": depth_correlation_table(
            pca.coordinates, metadata[config.log_depth_col], N_DEPTH_AXES
        ),
    }
    for axis in LOADING_AXES:
        tables[f"top_loadings_{axis}"] = top_loadings(
            pca.loadings, axis, N_TOP_LOADINGS
        )

    table_dir = table_dirs["clr_pca_ordination"]
    write_tables(table_dir, tables)
    print(f"CLR matrix {clr_matrix.shape[0]} x {clr_matrix.shape[1]}; tables in {table_dir}")


if __name__ == "__main__":
    main()
