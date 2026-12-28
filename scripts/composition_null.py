"""Test whether the clusters are more homogeneous in a variable than expected."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ec_network.composition.dpcluso.context import (
    DpclusoContext,
    load_config_from_args,
    load_context,
)
from ec_network.composition.dpcluso.site_null import (
    ALPHA,
    LEVEL_FREE,
    LEVEL_SITE,
    build_stratum_pool,
    cluster_site_composition,
    free_strata,
    level_contrast,
    require_family_size,
    run_permutation_null,
    site_year_testability,
    summarize_null,
)
from ec_network.output import write_tables

MIN_MULTI_YEAR_SITES = 5


def check_observed_sd(
    ctx: DpclusoContext, observed_sd: np.ndarray, cluster_predictor_df: pd.DataFrame
) -> None:
    """Raise unless the observed SDs equal those of `cluster_environment.py`."""
    saved_sd = (
        cluster_predictor_df[cluster_predictor_df["group"].str.startswith("cluster ")]
        .pivot(index="cluster_id", columns="predictor", values="sd")
        .reindex(index=range(1, len(ctx.reference_cover) + 1), columns=ctx.predictor_cols)
    )
    if not np.allclose(
        observed_sd[:, : len(ctx.predictor_cols)], saved_sd.to_numpy(dtype=float), equal_nan=True
    ):
        raise ValueError("the recomputed cluster SDs disagree with cluster_predictors_long.csv")


def null_tables(
    ctx: DpclusoContext,
    observed_sd: np.ndarray,
    null_sd: dict[str, np.ndarray],
    all_sample_sd: pd.Series,
    year_is_testable: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the test of every level and variable, and the null medians."""
    roles = ["predictor"] * len(ctx.predictor_cols) + ["diagnostic"] * len(ctx.diagnostic_cols)
    summaries, medians = [], []
    for level, level_null_sd in null_sd.items():
        level_df, level_medians = summarize_null(
            observed_sd,
            level_null_sd,
            ctx.null_cols,
            roles,
            ctx.reference_label,
            level,
            all_sample_sd=all_sample_sd,
        )
        summaries.append(level_df)
        medians_df = pd.DataFrame(level_medians, columns=ctx.null_cols)
        medians_df.insert(0, "level", level)
        medians_df.insert(1, "replicate", np.arange(1, len(medians_df) + 1))
        medians.append(medians_df)

    null_df = pd.concat(summaries, ignore_index=True)
    null_df["med_ratio"] = null_df["med_obs"] / null_df["med_null_mean"]
    if not year_is_testable:
        withheld = (null_df["level"] == LEVEL_SITE) & (null_df["role"] != "predictor")
        null_df.loc[withheld, ["ses", "p_med", "med_ratio"]] = np.nan
    return null_df.sort_values(["level", "ses"]), pd.concat(medians, ignore_index=True)


def main() -> None:
    cfg = load_config_from_args(__doc__)
    ctx = load_context(cfg, need=("graph", "metadata", "predictors", "cover"))
    require_family_size(ctx.predictor_cols)
    cluster_predictor_df = ctx.read_table("cluster_environment", "cluster_predictors_long.csv")
    sites = ctx.site_of_sample

    site_year_table, year_is_testable, _ = site_year_testability(
        sites,
        ctx.predictors.loc[ctx.nodes, "collect_year"],
        MIN_MULTI_YEAR_SITES,
    )
    site_composition_df = cluster_site_composition(
        ctx.reference_cover, sites, build_stratum_pool(sites, ctx.nodes), cfg.reference_label
    )

    levels = {
        LEVEL_FREE: (free_strata(ctx.nodes), cfg.random_state + 1),
        LEVEL_SITE: (sites, cfg.random_state),
    }
    values = ctx.values_matrix()
    null_sd = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for level, (strata, seed) in levels.items():
            observed_sd, null_sd[level] = run_permutation_null(
                ctx.reference_cover,
                values,
                strata,
                ctx.nodes,
                n_permutations=cfg.n_permutations,
                seed=seed,
            )
            check_observed_sd(ctx, observed_sd, cluster_predictor_df)
        all_samples = cluster_predictor_df["group"] == "all samples"
        null_df, medians_df = null_tables(
            ctx,
            observed_sd,
            null_sd,
            cluster_predictor_df.loc[all_samples].set_index("predictor")["sd"],
            year_is_testable,
        )
    contrast_df = level_contrast(null_df, alpha=ALPHA)

    tables = {
        "site_year_crosstab": site_year_table.reset_index(),
        "cluster_site_composition": site_composition_df,
        "composition_null": null_df,
        "composition_null_contrast": contrast_df,
        "composition_null_medians": medians_df,
    }
    table_dir = cfg.table_dir("composition_null")
    write_tables(table_dir, tables)
    print(contrast_df[["predictor", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
