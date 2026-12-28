"""Repeat the test of `composition_null.py` within sites and collection years (L2y)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ec_network.composition.dpcluso.collection_dates import (
    TIME_STATUSES,
    campaign_span_summary,
    collect_time_status,
    local_solar_date,
    read_collection_dates,
    site_collection_dates,
    site_collection_table,
)
from ec_network.composition.dpcluso.context import (
    DpclusoContext,
    load_config_from_args,
    load_context,
)
from ec_network.composition.dpcluso.site_null import (
    ALPHA,
    LEVEL_SITE,
    LEVEL_SITE_YEAR,
    build_stratum_pool,
    cluster_site_composition,
    clusters_with_multi_year_site,
    cover_site_structure,
    movable_share_by_column,
    require_family_size,
    run_permutation_null,
    site_year_strata,
    stratum_size_table,
    summarize_null,
)
from ec_network.config import metadata_path
from ec_network.output import write_tables

STRUCTURE_MEANING = {
    "n_strata": "strata the values are permuted within",
    "stratum_size_median": "median samples per stratum",
    "stratum_size_min": "smallest stratum",
    "stratum_size_max": "largest stratum",
    "n_singleton_strata": "strata of one sample: that value cannot move",
    "n_samples_in_singleton_strata": "samples whose values never move",
    "share_samples_permutable": "share of samples in a stratum of two or more (ignoring NaN)",
    "n_clusters_with_multi_year_site": (
        "clusters holding one site's samples from 2+ years (the same number at both levels)"
    ),
    "n_clusters_with_exhausted_stratum": "clusters holding every sample of at least one stratum",
    "n_strata_exhausted_by_a_cluster": "strata wholly inside at least one cluster",
    "n_clusters_with_fixed_draw": "clusters receiving the same value set in every replicate",
    "n_effective_clusters": "clusters the permutation can vary",
    "median_possible_draws": "median distinct value sets a cluster can receive",
    "min_possible_draws": "fewest distinct value sets any cluster can receive",
}
PAIR_LABELS = {
    (True, True): "survives both",
    (True, False): f"{LEVEL_SITE} only",
    (False, True): f"{LEVEL_SITE_YEAR} only",
    (False, False): "neither",
}


def date_tables(ctx: DpclusoContext) -> dict[str, pd.DataFrame]:
    """Return the sampling dates of every site, and the checks of the dates."""
    year_col = ctx.workflow.year_col
    sites = ctx.site_of_sample
    domains = ctx.metadata.loc[ctx.nodes, "domainID"].astype(str)
    years = ctx.predictors.loc[ctx.nodes, "collect_year"].astype(int)
    dates = read_collection_dates(
        metadata_path,
        ctx.workflow.id_col,
        ctx.workflow.collect_date_col,
        ctx.nodes,
        extra_cols=[year_col, "siteID", "domainID", ctx.workflow.longitude_col],
    )
    n_year_differs = int((years != dates["collect_datetime_utc"].dt.year).sum())
    if n_year_differs:
        raise ValueError(f"{n_year_differs} samples have a collect_year that is not the year of their date")

    time_status = collect_time_status(dates["collect_date_raw"])
    n_status = time_status.value_counts().reindex(TIME_STATUSES, fill_value=0)
    if n_status["time_of_day"] == 0:
        time_verdict = "time not available (every value is a bare date or 00:00)"
    else:
        time_verdict = (
            f"time available but not used ({n_status['time_of_day']} / {len(dates)} values carry a time of day)"
        )
    utc_date = dates["collect_date"]
    solar_date = local_solar_date(dates["collect_datetime_utc"], dates[ctx.workflow.longitude_col])
    id_date = pd.to_datetime(
        dates.index.to_series().str.extract(r"-(\d{8})-", expand=False), format="%Y%m%d", errors="coerce"
    )
    has_id_date = id_date.notna()
    source = (
        f"{metadata_path.name}, column {ctx.workflow.collect_date_col} "
        "(NEON metagenome collectDate, UTC; the column collect_year is derived from)"
    )
    checks = [
        ("source_file", metadata_path.name, "table the dates were read from"),
        ("source_column", ctx.workflow.collect_date_col, "NEON metagenome collectDate"),
        ("source_note", source, "the same column collect_year is derived from"),
        ("timezone", "UTC", "dates and DOY in the tables are UTC calendar dates"),
        ("n_samples", len(dates), "cohort samples"),
        ("n_collect_year_ne_date_year", n_year_differs,
         "collect_year (the strata) against the year of collectDate"),
        ("n_collect_year_ne_year_column", int((years != pd.to_numeric(dates[year_col])).sum()),
         f"collect_year against the metadata column '{year_col}'"),
        ("n_site_mismatch", int((dates["siteID"].astype(str) != sites).sum()),
         "siteID in the metadata against the context"),
        ("n_domain_mismatch", int((dates["domainID"].astype(str) != domains).sum()),
         "domainID in the metadata against the context"),
        ("n_time_of_day", int(n_status["time_of_day"]), "raw value carries a time other than 00:00"),
        ("n_midnight", int(n_status["midnight"]), "raw value carries a time of exactly 00:00"),
        ("n_no_time", int(n_status["no_time"]), "raw value is a bare date"),
        ("time_verdict", time_verdict, "what the Methods can say about the time of day"),
        ("n_utc_date_ne_local_solar_date", int((solar_date != utc_date).sum()),
         "UTC date is not the date under local solar time (UTC + longitude / 15 h)"),
        ("n_utc_year_ne_local_solar_year", int((solar_date.dt.year != utc_date.dt.year).sum()),
         "of those, the year changes too (would change a stratum)"),
        ("n_utc_date_ne_sample_id_date", int(((id_date != utc_date) & has_id_date).sum()),
         "UTC date against the date in the sample ID"),
        ("n_local_solar_date_ne_sample_id_date", int(((id_date != solar_date) & has_id_date).sum()),
         "local solar date against the date in the sample ID"),
    ]
    campaigns_df = site_collection_dates(utc_date, sites, domains)
    return {
        "collect_date_checks": pd.DataFrame(checks, columns=["quantity", "value", "meaning"]),
        "collection_dates": campaigns_df,
        "table_b": site_collection_table(campaigns_df),
        "campaign_span_summary": campaign_span_summary(campaigns_df),
    }


def stratum_tables(ctx: DpclusoContext, site_year: pd.Series) -> dict[str, pd.DataFrame]:
    """Return the size of the site and site-year strata, and how far they can be permuted."""
    cover, sites = ctx.reference_cover, ctx.site_of_sample
    years = ctx.predictors.loc[ctx.nodes, "collect_year"]
    multi_year_df = clusters_with_multi_year_site(cover, sites, years)
    structures, compositions, movable = {}, [], []
    for level, strata in {LEVEL_SITE: sites, LEVEL_SITE_YEAR: site_year}.items():
        composition_df = cluster_site_composition(
            cover, strata, build_stratum_pool(strata, ctx.nodes), ctx.reference_label
        )
        composition_df.insert(0, "level", level)
        compositions.append(composition_df)
        movable_df = movable_share_by_column(
            ctx.values_matrix(), strata, ctx.nodes, ctx.null_cols, cover
        )
        movable_df.insert(0, "level", level)
        movable.append(movable_df)

        strata_df = stratum_size_table(strata, cover)
        sizes = strata_df["n_samples"]
        structure = cover_site_structure(composition_df).set_index("quantity")["value"]
        structures[level] = {
            "n_strata": len(strata_df),
            "stratum_size_median": float(sizes.median()),
            "stratum_size_min": int(sizes.min()),
            "stratum_size_max": int(sizes.max()),
            "n_singleton_strata": int((sizes == 1).sum()),
            "n_samples_in_singleton_strata": int(sizes[sizes == 1].sum()),
            "share_samples_permutable": float(sizes[sizes > 1].sum() / sizes.sum()),
            "n_clusters_with_multi_year_site": int((multi_year_df["n_multi_year_sites"] > 0).sum()),
            "n_strata_exhausted_by_a_cluster": int((strata_df["n_clusters_exhausting"] > 0).sum()),
            **{name: structure[name] for name in STRUCTURE_MEANING if name in structure.index},
        }

    labels_df = pd.DataFrame({"stratum": site_year, "siteID": sites, "collect_year": years.astype(int)})
    strata_df = strata_df.merge(labels_df.drop_duplicates("stratum"), on="stratum", validate="one_to_one")
    structure_df = pd.DataFrame(structures).reindex(list(STRUCTURE_MEANING)).rename_axis("quantity").reset_index()
    return {
        "strata": strata_df[
            ["stratum", "siteID", "collect_year", "n_samples", "n_clustered",
             "n_clusters_reaching", "n_clusters_exhausting"]
        ],
        "structure": structure_df.assign(meaning=structure_df["quantity"].map(STRUCTURE_MEANING)),
        "multi_year_clusters": multi_year_df,
        "cluster_composition": pd.concat(compositions, ignore_index=True),
        "movable_share": pd.concat(movable, ignore_index=True),
    }


def site_year_null(ctx: DpclusoContext, site_year: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the L2y test of every variable, and the null medians."""
    cfg = ctx.config
    observed_sd, null_sd = run_permutation_null(
        ctx.reference_cover,
        ctx.values_matrix(),
        site_year,
        ctx.nodes,
        n_permutations=cfg.n_permutations,
        seed=cfg.random_state + 2,
    )
    year = ctx.null_cols.index("collect_year")
    if not (null_sd[:, :, year] == observed_sd[:, year]).all():
        raise AssertionError("collect_year moved under the permutation: the strata are not site x year")

    long_df = ctx.read_table("cluster_environment", "cluster_predictors_long.csv")
    null_df, medians = summarize_null(
        observed_sd,
        null_sd,
        ctx.null_cols,
        ["predictor"] * len(ctx.predictor_cols) + ["diagnostic"] * len(ctx.diagnostic_cols),
        cfg.reference_label,
        LEVEL_SITE_YEAR,
        all_sample_sd=long_df[long_df["group"] == "all samples"].set_index("predictor")["sd"],
    )
    medians_df = pd.DataFrame(medians, columns=ctx.null_cols)
    medians_df.insert(0, "level", LEVEL_SITE_YEAR)
    medians_df.insert(1, "replicate", np.arange(1, len(medians_df) + 1))
    return null_df, medians_df


def level_comparison_table(ctx: DpclusoContext, null_df: pd.DataFrame) -> pd.DataFrame:
    """Return the L2 and L2y results side by side."""
    saved_df = ctx.read_table("composition_null", "composition_null.csv")
    by_level = {
        LEVEL_SITE: saved_df[saved_df["level"] == LEVEL_SITE].set_index("predictor"),
        LEVEL_SITE_YEAR: null_df.set_index("predictor"),
    }
    if set(by_level[LEVEL_SITE]["n_permutations"]) != {ctx.config.n_permutations}:
        raise ValueError("composition_null.csv was run with a different number of permutations")
    observed = [by_level[level].loc[ctx.null_cols, "med_obs"] for level in by_level]
    if not np.allclose(*observed):
        raise ValueError("L2 and L2y disagree about the observed median SD: different covers?")

    predictors = ctx.predictor_cols
    table_df = pd.DataFrame({"predictor": predictors, "med_obs": observed[1].loc[predictors].to_numpy()})
    for level, level_df in by_level.items():
        for name, column in (("ses", "ses"), ("p", "p_med"), ("q", "q_med")):
            table_df[f"{name}_{level}"] = level_df.loc[predictors, column].to_numpy()
    for level in by_level:
        table_df[f"pass_{level}"] = table_df[f"q_{level}"] < ALPHA
    table_df["pair"] = [
        PAIR_LABELS[pair]
        for pair in zip(table_df[f"pass_{LEVEL_SITE}"], table_df[f"pass_{LEVEL_SITE_YEAR}"])
    ]
    table_df["alpha"] = ALPHA
    table_df["family_size"] = len(predictors)
    return table_df.sort_values(f"ses_{LEVEL_SITE}", ignore_index=True)


def main() -> None:
    cfg = load_config_from_args(__doc__)
    ctx = load_context(cfg, need=("graph", "metadata", "predictors", "cover"))
    require_family_size(ctx.predictor_cols)
    site_year = site_year_strata(ctx.site_of_sample, ctx.predictors.loc[ctx.nodes, "collect_year"])
    null_df, medians_df = site_year_null(ctx, site_year)
    comparison_df = level_comparison_table(ctx, null_df)
    tables = {
        **date_tables(ctx),
        **stratum_tables(ctx, site_year),
        "null": null_df,
        "null_medians": medians_df,
        "table_a": comparison_df,
    }
    write_tables(cfg.table_dir("sup_site_year_null"), tables)
    print(comparison_df[["predictor", "pair"]].to_string(index=False))


if __name__ == "__main__":
    main()
