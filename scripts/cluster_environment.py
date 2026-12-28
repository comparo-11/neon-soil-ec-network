"""Compute the mean and SD of every variable inside every cluster."""

from __future__ import annotations

from ec_network.composition.clustering import (
    cluster_predictor_table,
    format_mean_sd_table,
)
from ec_network.composition.dpcluso.context import load_config_from_args, load_context


def main() -> None:
    cfg = load_config_from_args(__doc__)
    ctx = load_context(cfg, need=("graph", "predictors", "cover"))
    cluster_predictor_df = cluster_predictor_table(
        ctx.reference_cover, ctx.predictors, ctx.predictor_cols, cfg.reference_label, ctx.nodes
    )
    table_dir = cfg.table_dir("cluster_environment")
    table_dir.mkdir(parents=True, exist_ok=True)
    cluster_predictor_df.to_csv(table_dir / "cluster_predictors_long.csv", index=False)
    format_mean_sd_table(cluster_predictor_df, ctx.predictor_cols).reset_index().to_csv(
        table_dir / "cluster_predictors_mean_sd.csv", index=False
    )
    print(f"{len(ctx.reference_cover)} clusters x {len(ctx.predictor_cols)} predictors")


if __name__ == "__main__":
    main()
