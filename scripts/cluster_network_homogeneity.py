"""Compute the cluster-level SES within sites (L2) and the edges between the clusters."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ec_network.composition.dpcluso.context import (
    DpclusoContext,
    load_context,
)
from ec_network.composition.dpcluso.site_null import (
    LEVEL_SITE,
    mean_by_cluster,
    observed_index_blocks,
    run_permutation_null,
    summarize_null,
)
from ec_network.config import load_config, output_path
from ec_network.output import write_tables

NULL_STD_FLOOR = 1e-12


def check_null(ctx: DpclusoContext, null_sd: np.ndarray) -> None:
    """Raise unless the null has the medians that `composition_null.py` saved."""
    medians_df = ctx.read_table("composition_null", "composition_null_medians.csv")
    medians_df = medians_df[medians_df["level"] == LEVEL_SITE].sort_values("replicate")
    saved = medians_df[ctx.null_cols].to_numpy(dtype=float)
    rerun = np.nanmedian(null_sd, axis=1)
    if saved.shape != rerun.shape or not np.allclose(rerun, saved, equal_nan=True):
        raise ValueError("the rerun L2 null does not reproduce composition_null_medians.csv")


def cluster_ses_table(ctx: DpclusoContext, observed_sd: np.ndarray, null_sd: np.ndarray) -> pd.DataFrame:
    """Return the mean, SD, null, and SES of every cluster and variable."""
    roles = ["predictor"] * len(ctx.predictor_cols) + ["diagnostic"] * len(ctx.diagnostic_cols)
    values = ctx.values_matrix()
    blocks = observed_index_blocks(ctx.reference_cover, ctx.nodes)
    rows = []
    for position, cluster in enumerate(ctx.reference_cover):
        summary_df, _ = summarize_null(
            observed_sd[position : position + 1],
            null_sd[:, position : position + 1, :],
            ctx.null_cols,
            roles,
            ctx.reference_label,
            LEVEL_SITE,
        )
        summary_df = summary_df.set_index("predictor").loc[ctx.predictor_cols]
        rows.append(
            pd.DataFrame(
                {
                    "cluster_id": position + 1,
                    "size": len(cluster),
                    "n_sites": ctx.site_of_sample.loc[sorted(cluster)].nunique(),
                    "predictor": ctx.predictor_cols,
                    "mean": mean_by_cluster(blocks[position], values)[: len(ctx.predictor_cols)],
                    "sd_obs": summary_df["med_obs"].to_numpy(dtype=float),
                    "null_mean_sd": summary_df["med_null_mean"].to_numpy(dtype=float),
                    "null_std_sd": summary_df["med_null_sd"].to_numpy(dtype=float),
                    "ses": summary_df["ses"].to_numpy(dtype=float),
                }
            )
        )
    ses_df = pd.concat(rows, ignore_index=True)
    without_spread = ~(ses_df["null_std_sd"] >= NULL_STD_FLOOR)
    ses_df.loc[without_spread, "ses"] = np.nan
    ses_df["status"] = np.select(
        [ses_df["sd_obs"].isna(), without_spread], ["sd_undefined", "null_std_zero"], default="ok"
    )
    return ses_df


def cluster_edge_table(ctx: DpclusoContext) -> pd.DataFrame:
    """Return the number of network edges between every pair of clusters."""
    cover = ctx.reference_cover
    clusters_of: dict[str, list[int]] = {}
    for position, cluster in enumerate(cover):
        for member in cluster:
            clusters_of.setdefault(member, []).append(position)
    n_edges: dict[tuple[int, int], int] = {}
    for u, v in ctx.graph.edges():
        for a in clusters_of.get(str(u), []):
            for b in clusters_of.get(str(v), []):
                if a != b:
                    key = (min(a, b), max(a, b))
                    n_edges[key] = n_edges.get(key, 0) + 1
    return pd.DataFrame(
        [
            {
                "cluster_id_a": a + 1,
                "cluster_id_b": b + 1,
                "n_graph_edges": count,
                "n_shared_members": len(cover[a] & cover[b]),
            }
            for (a, b), count in sorted(n_edges.items())
        ]
    )


def main() -> None:
    cfg = load_config()
    ctx = load_context(cfg, need=("graph", "metadata", "predictors", "cover"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        observed_sd, null_sd = run_permutation_null(
            ctx.reference_cover,
            ctx.values_matrix(),
            ctx.site_of_sample,
            ctx.nodes,
            n_permutations=cfg.n_permutations,
            seed=cfg.random_state,
        )
        check_null(ctx, null_sd)
        ses_df = cluster_ses_table(ctx, observed_sd, null_sd)
    tables = {
        "cluster_ses": ses_df.assign(run_id=cfg.run_id, graph_hash=ctx.graph_hash),
        "cluster_network_edges": cluster_edge_table(ctx),
    }
    write_tables(output_path / "figures" / "cluster_network_homogeneity" / "tables", tables)
    print(ses_df.groupby("predictor")["ses"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
