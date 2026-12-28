"""Compute the Aitchison and Bray-Curtis distance matrices of the EC composition."""

from __future__ import annotations

import pandas as pd

from ec_network.composition.distances import (
    build_distance_matrices,
    distance_summary_table,
    group_distance_summary,
    metric_rank_correlation,
    save_distance_matrix,
    upper_triangle_pairs,
    validate_distance_matrix,
    within_between_distance_table,
)
from ec_network.composition.transforms import (
    clr_transform,
    summarize_transformed_matrices,
    to_relative_abundance,
)
from ec_network.composition.workflow import (
    CompositionWorkflowConfig,
    load_analysis_inputs,
    summarize_depth,
    summarize_year_counts,
)
from ec_network.config import table_dirs
from ec_network.output import write_tables


def main() -> None:
    config = CompositionWorkflowConfig()
    inputs = load_analysis_inputs(config)
    counts, metadata = inputs.counts, inputs.metadata
    group_cols = [config.domain_col, config.site_col]

    relative_abundance = to_relative_abundance(counts)
    clr_matrix = clr_transform(counts, config.clr_pseudocount, config.clr_min_prevalence)
    matrices = build_distance_matrices(clr_matrix, relative_abundance)
    validation_df = pd.concat(
        [validate_distance_matrix(matrix, name) for name, matrix in matrices.items()],
        ignore_index=True,
    )
    for name, matrix in matrices.items():
        save_distance_matrix(
            matrix,
            table_dirs["distance_matrix"] / f"{name}_distance_matrix.csv",
            config.id_col,
        )

    pairs_df = upper_triangle_pairs(matrices, metadata, group_cols)
    within_between_df = pd.concat(
        [within_between_distance_table(pairs_df, column) for column in group_cols],
        ignore_index=True,
    )
    tables = {
        "input_summary": inputs.input_summary_df,
        "depth_summary": summarize_depth(metadata, config),
        "year_counts": summarize_year_counts(metadata, config),
        "transform_summary": summarize_transformed_matrices(
            {"raw_counts": counts, "relative_abundance": relative_abundance, "clr": clr_matrix}
        ),
        "matrix_validation": validation_df,
        "distance_summary": distance_summary_table(pairs_df),
        "metric_rank_correlation": metric_rank_correlation(pairs_df),
        "within_between_summary": group_distance_summary(within_between_df),
    }
    table_dir = table_dirs["distance_matrix"]
    write_tables(table_dir, tables)
    print(f"{list(matrices)} over {len(metadata)} samples; tables in {table_dir}")


if __name__ == "__main__":
    main()
