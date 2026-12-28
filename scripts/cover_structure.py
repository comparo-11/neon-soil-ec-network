"""Describe the size, overlap, and coverage of the clusters."""

from __future__ import annotations

import pandas as pd

from ec_network.composition.clustering import (
    cluster_table,
    cover_summary_table,
    membership_table,
)
from ec_network.composition.dpcluso.context import (
    DpclusoContext,
    load_config_from_args,
    load_context,
)
from ec_network.output import write_tables


def coverage_status_table(ctx: DpclusoContext, membership_df: pd.DataFrame) -> pd.DataFrame:
    """Return the degree of the samples in no cluster, one cluster, and several clusters."""
    status_df = (
        membership_df.groupby("status")
        .agg(
            n_samples=("sample_id", "size"),
            median_degree=("degree", "median"),
            mean_degree=("degree", "mean"),
            min_degree=("degree", "min"),
            max_degree=("degree", "max"),
            n_domains=(ctx.workflow.domain_col, "nunique"),
            n_sites=(ctx.workflow.site_col, "nunique"),
        )
        .reset_index()
    )
    status_df["share_of_samples"] = status_df["n_samples"] / len(membership_df)
    return status_df


def main() -> None:
    cfg = load_config_from_args(__doc__)
    ctx = load_context(cfg, need=("graph", "metadata", "cover"))
    arguments = (ctx.graph, ctx.reference_cover, ctx.metadata, ctx.group_cols, cfg.reference_label)

    membership_df = membership_table(*arguments)
    status = pd.Series("in 1 cluster", index=membership_df.index)
    status[membership_df["n_memberships"] == 0] = "unclustered"
    status[membership_df["n_memberships"] > 1] = "in 2+ clusters"
    membership_df = membership_df.assign(status=status)
    multiply_assigned_df = membership_df[membership_df["n_memberships"] > 1].sort_values(
        ["n_memberships", "degree"], ascending=[False, False]
    )

    tables = {
        "cover_summary": cover_summary_table(
            ctx.graph, ctx.reference_cover, cfg.reference_label
        ),
        "clusters": cluster_table(*arguments),
        "memberships": membership_df,
        "coverage_status": coverage_status_table(ctx, membership_df),
        "multiply_assigned": multiply_assigned_df,
    }
    table_dir = cfg.table_dir("cover_structure")
    write_tables(table_dir, tables)
    print(tables["coverage_status"].to_string(index=False))


if __name__ == "__main__":
    main()
