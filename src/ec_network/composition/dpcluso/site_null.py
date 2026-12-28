"""Run the permutation tests of the homogeneity of the clusters."""

from __future__ import annotations

from collections import Counter
from math import comb
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "ALPHA",
    "FAMILY_SIZE",
    "LEVEL_FREE",
    "LEVEL_VERDICTS",
    "LEVEL_SITE",
    "LEVEL_SITE_YEAR",
    "benjamini_hochberg",
    "build_stratum_pool",
    "cluster_site_composition",
    "clusters_with_multi_year_site",
    "cover_site_structure",
    "free_strata",
    "level_contrast",
    "mean_by_cluster",
    "movable_share_by_column",
    "observed_index_blocks",
    "permuted_value_columns",
    "require_family_size",
    "run_permutation_null",
    "sd_by_cluster",
    "site_year_strata",
    "site_year_testability",
    "stratum_size_table",
    "summarize_null",
]

LEVEL_FREE = "L1"
LEVEL_SITE = "L2"
LEVEL_SITE_YEAR = "L2y"

FAMILY_SIZE = 10
ALPHA = 0.05


def require_family_size(predictor_cols: Sequence[str]) -> None:
    """Raise unless the number of variables is that of the BH family."""
    if len(predictor_cols) != FAMILY_SIZE:
        raise ValueError(
            f"the BH family is {len(predictor_cols)} predictors, not the {FAMILY_SIZE} the analysis "
            f"plan fixes: {list(predictor_cols)}. If the change to config.yaml was "
            "intended, update FAMILY_SIZE in site_null.py as well."
        )


def sd_by_cluster(index_block: np.ndarray, values_matrix: np.ndarray) -> np.ndarray:
    """Return the SD of every column in the given samples; NaN below two values."""
    return _sd_over_samples(values_matrix[index_block])


def _sd_over_samples(block: np.ndarray) -> np.ndarray:
    """Return the SD over the samples axis, skipping missing values."""
    finite = np.isfinite(block)
    counts = finite.sum(axis=-2)
    totals = np.where(finite, block, 0.0).sum(axis=-2)
    means = totals / np.where(counts > 0, counts, 1)
    deviations = np.where(finite, block - means[..., None, :], 0.0)
    sum_squares = (deviations**2).sum(axis=-2)
    return np.sqrt(sum_squares / np.where(counts > 1, counts - 1, np.nan))


def mean_by_cluster(index_block: np.ndarray, values_matrix: np.ndarray) -> np.ndarray:
    """Return the mean of every column in the given samples; NaN without values."""
    block = values_matrix[index_block]
    finite = np.isfinite(block)
    counts = finite.sum(axis=-2)
    totals = np.where(finite, block, 0.0).sum(axis=-2)
    return np.where(counts > 0, totals / np.where(counts > 0, counts, 1), np.nan)


def build_stratum_pool(
    strata_of_sample: pd.Series, nodes: Sequence[str]
) -> dict[str, np.ndarray]:
    """Return the row positions of the samples of every stratum."""
    node_position = {str(node): index for index, node in enumerate(nodes)}
    missing = [
        str(sample) for sample in strata_of_sample.index if str(sample) not in node_position
    ]
    if missing:
        raise ValueError(
            f"{len(missing)} samples in the stratum labels are not network nodes: {missing[:5]}"
        )
    return {
        str(stratum): np.array(
            [node_position[str(sample)] for sample in group.index], dtype=int
        )
        for stratum, group in strata_of_sample.groupby(strata_of_sample)
    }


def free_strata(nodes: Sequence[str], label: str = "ALL") -> pd.Series:
    """Return the strata of L1: one for all samples."""
    return pd.Series(label, index=[str(node) for node in nodes], name="stratum")


def _composition(
    cluster: Sequence[str], strata_of_sample: pd.Series
) -> list[tuple[str, int]]:
    """Return the number of samples of a cluster in every stratum."""
    members = sorted(str(member) for member in cluster)
    return sorted(Counter(str(strata_of_sample[member]) for member in members).items())


def cluster_site_composition(
    cover: Sequence[set[str]],
    site_of_sample: pd.Series,
    site_pool: dict[str, np.ndarray],
    method: str,
) -> pd.DataFrame:
    """Return the sites of every cluster, and how many draws L2 allows."""
    rows = []
    for cluster_id, cluster in enumerate(cover, start=1):
        members = sorted(str(member) for member in cluster)
        composition = _composition(cluster, site_of_sample)
        n_draws = 1
        for site, count in composition:
            n_draws *= comb(len(site_pool[site]), count)
        rows.append(
            {
                "method": method,
                "cluster_id": cluster_id,
                "size": len(members),
                "n_sites": len(composition),
                "site_composition": ", ".join(
                    f"{site} x {count}" for site, count in composition
                ),
                "smallest_site_pool": min(len(site_pool[site]) for site, _ in composition),
                "n_exhausted_strata": sum(
                    count == len(site_pool[site]) for site, count in composition
                ),
                "n_possible_draws": n_draws,
            }
        )
    return pd.DataFrame(rows)


def observed_index_blocks(
    cover: Sequence[set[str]], nodes: Sequence[str]
) -> list[np.ndarray]:
    """Return the row positions of the samples of every cluster."""
    node_position = {str(node): index for index, node in enumerate(nodes)}
    return [
        np.array(
            [node_position[str(member)] for member in sorted(str(m) for m in cluster)],
            dtype=int,
        )
        for cluster in cover
    ]


def permuted_value_columns(
    values_matrix: np.ndarray,
    strata_of_sample: pd.Series,
    nodes: Sequence[str],
    n_permutations: int,
    seed: int,
) -> Iterator[np.ndarray]:
    """Yield the values of every column permuted within strata; missing values stay in place."""
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be at least 1, got {n_permutations}")
    if values_matrix.shape[0] != len(nodes):
        raise ValueError(
            f"values_matrix has {values_matrix.shape[0]} rows but there are {len(nodes)} nodes"
        )
    stratum_pool = build_stratum_pool(strata_of_sample, nodes)

    def _columns() -> Iterator[np.ndarray]:
        rng = np.random.default_rng(seed)
        for column in values_matrix.T:
            permuted = np.broadcast_to(column, (n_permutations, column.size)).copy()
            for pool in stratum_pool.values():
                observed = pool[np.isfinite(column[pool])]
                if observed.size < 2:
                    continue
                permuted[:, observed] = rng.permuted(permuted[:, observed], axis=1)
            yield permuted

    return _columns()


def run_permutation_null(
    cover: Sequence[set[str]],
    values_matrix: np.ndarray,
    strata_of_sample: pd.Series,
    nodes: Sequence[str],
    n_permutations: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the within-cluster SDs of the observed and the permuted values."""
    member_blocks = observed_index_blocks(cover, nodes)
    columns = permuted_value_columns(
        values_matrix, strata_of_sample, nodes, n_permutations=n_permutations, seed=seed
    )
    n_columns = values_matrix.shape[1]
    observed_sd = np.full((len(cover), n_columns), np.nan)
    null_sd = np.full((n_permutations, len(cover), n_columns), np.nan)

    for row, members in enumerate(member_blocks):
        observed_sd[row] = sd_by_cluster(members, values_matrix)
    for col, permuted in enumerate(columns):
        for row, members in enumerate(member_blocks):
            null_sd[:, row, col] = _sd_over_samples(permuted[:, members, None])[:, 0]
    return observed_sd, null_sd


def cover_site_structure(site_composition_df: pd.DataFrame) -> pd.DataFrame:
    """Return how many clusters L2 can vary, and how many it cannot."""
    required = {"cluster_id", "n_sites", "n_exhausted_strata", "n_possible_draws"}
    missing = sorted(required - set(site_composition_df.columns))
    if missing:
        raise ValueError(f"site_composition_df is missing column(s): {missing}")

    n_clusters = len(site_composition_df)
    single_site = site_composition_df["n_sites"] == 1
    exhausted = site_composition_df["n_exhausted_strata"] > 0
    fixed = site_composition_df["n_possible_draws"] <= 1
    rows = [
        ("n_clusters", n_clusters, "clusters in the cover"),
        ("n_single_site_clusters", int(single_site.sum()),
         "hold samples from one site, so the null is a within-site question for them"),
        ("n_multi_site_clusters", int((~single_site).sum()),
         "hold samples from two or more sites"),
        ("n_clusters_with_exhausted_stratum", int(exhausted.sum()),
         "take some site's entire pool, so part of what L2 gives them is fixed"),
        ("n_clusters_with_fixed_draw", int(fixed.sum()),
         "receive the same set of values in every L2 replicate and carry no information"),
        ("n_effective_clusters", int((~fixed).sum()),
         "the clusters the L2 permutation can actually vary"),
        ("median_possible_draws", float(site_composition_df["n_possible_draws"].median()),
         "median number of distinct value sets L2 can give a cluster"),
        ("min_possible_draws", float(site_composition_df["n_possible_draws"].min()),
         "fewest distinct value sets L2 can give any cluster"),
    ]
    return pd.DataFrame(rows, columns=["quantity", "value", "meaning"])


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return the Benjamini-Hochberg q-values; NaN p-values are left out."""
    p_values = np.asarray(p_values, dtype=float)
    q_values = np.full(p_values.shape, np.nan)
    testable = ~np.isnan(p_values)
    family_size = int(testable.sum())
    if family_size == 0:
        return q_values
    family = p_values[testable]
    ranking = np.argsort(family, kind="stable")
    step_up = family[ranking] * family_size / np.arange(1, family_size + 1)
    corrected = np.empty(family_size)
    corrected[ranking] = np.minimum.accumulate(step_up[::-1])[::-1]
    q_values[testable] = np.minimum(corrected, 1.0)
    return q_values


def summarize_null(
    observed_sd: np.ndarray,
    null_sd: np.ndarray,
    cols: Sequence[str],
    roles: Sequence[str],
    method: str,
    level: str,
    all_sample_sd: pd.Series | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the SES, p, and q of every column, and the null medians."""
    if len(cols) != len(roles):
        raise ValueError(f"cols has {len(cols)} entries but roles has {len(roles)}")
    if observed_sd.shape[1] != len(cols):
        raise ValueError(
            f"observed_sd has {observed_sd.shape[1]} columns but cols names {len(cols)}"
        )
    n_permutations = null_sd.shape[0]

    med_obs = np.nanmedian(observed_sd, axis=0)
    med_null_per_replicate = np.nanmedian(null_sd, axis=1)
    med_null = np.median(med_null_per_replicate, axis=0)
    med_null_mean = np.mean(med_null_per_replicate, axis=0)
    med_null_sd = np.std(med_null_per_replicate, ddof=1, axis=0)
    no_spread = np.all(med_null_per_replicate == med_null_per_replicate[:1], axis=0)
    med_null_mean = np.where(no_spread, med_null_per_replicate[0], med_null_mean)
    med_null_sd = np.where(no_spread, 0.0, med_null_sd)
    with np.errstate(divide="ignore", invalid="ignore"):
        ses = np.where(
            med_null_sd > 0, (med_obs - med_null_mean) / med_null_sd, np.nan
        )
    p_med = (np.sum(med_null_per_replicate <= med_obs, axis=0) + 1.0) / (
        n_permutations + 1.0
    )

    summary_df = pd.DataFrame(
        {
            "method": method,
            "level": level,
            "predictor": list(cols),
            "role": list(roles),
            "n_permutations": n_permutations,
            "n_clusters": observed_sd.shape[0],
            "n_clusters_with_sd": (~np.isnan(observed_sd)).sum(axis=0),
            "med_obs": med_obs,
            "med_null": med_null,
            "med_null_mean": med_null_mean,
            "med_null_sd": med_null_sd,
            "med_null_lo": np.percentile(med_null_per_replicate, 2.5, axis=0),
            "med_null_hi": np.percentile(med_null_per_replicate, 97.5, axis=0),
            "ses": ses,
            "p_med": p_med,
        }
    )
    if all_sample_sd is not None:
        summary_df["all_sample_sd"] = all_sample_sd.reindex(list(cols)).to_numpy()
        summary_df["med_obs_over_all_samples"] = (
            summary_df["med_obs"] / summary_df["all_sample_sd"]
        )

    is_predictor = (summary_df["role"] == "predictor").to_numpy()
    summary_df["q_med"] = np.nan
    summary_df.loc[is_predictor, "q_med"] = benjamini_hochberg(
        summary_df.loc[is_predictor, "p_med"].to_numpy()
    )
    return summary_df, med_null_per_replicate


LEVEL_VERDICTS = {
    (True, True): "beyond-site",
    (True, False): "site-explained",
    (False, True): "within-site only",
    (False, False): "not detected",
}


def level_contrast(
    null_df: pd.DataFrame,
    alpha: float = 0.05,
    levels: tuple[str, str] = (LEVEL_FREE, LEVEL_SITE),
) -> pd.DataFrame:
    """Return which levels every variable passes, and the verdict."""
    required = {"level", "predictor", "role", "p_med", "q_med", "ses"}
    missing = sorted(required - set(null_df.columns))
    if missing:
        raise ValueError(f"null_df is missing column(s): {missing}")
    present = set(null_df["level"])
    if not set(levels) <= present:
        raise ValueError(
            f"null_df holds levels {sorted(present)}, which does not cover {list(levels)}"
        )

    predictors = null_df[null_df["role"] == "predictor"]
    free, site = levels
    wide = predictors.pivot(
        index="predictor", columns="level", values=["p_med", "q_med", "ses"]
    )
    contrast_df = pd.DataFrame(
        {
            f"p_{free}": wide[("p_med", free)],
            f"p_{site}": wide[("p_med", site)],
            f"q_{free}": wide[("q_med", free)],
            f"q_{site}": wide[("q_med", site)],
            f"ses_{free}": wide[("ses", free)],
            f"ses_{site}": wide[("ses", site)],
        }
    )
    contrast_df[f"pass_{free}"] = contrast_df[f"q_{free}"] < alpha
    contrast_df[f"pass_{site}"] = contrast_df[f"q_{site}"] < alpha
    contrast_df["verdict"] = [
        LEVEL_VERDICTS[(bool(passes_free), bool(passes_site))]
        for passes_free, passes_site in zip(
            contrast_df[f"pass_{free}"], contrast_df[f"pass_{site}"]
        )
    ]
    contrast_df["alpha"] = float(alpha)
    contrast_df["family_size"] = int(len(contrast_df))
    return (
        contrast_df.sort_values(f"ses_{site}")
        .rename_axis("predictor")
        .reset_index()
    )


def site_year_testability(
    site_of_sample: pd.Series, years: pd.Series, min_multi_year_sites: int
) -> tuple[pd.DataFrame, bool, dict[str, int]]:
    """Return the samples per site and year, and whether L2 can test the year."""
    crosstab = pd.crosstab(
        site_of_sample.rename(site_of_sample.name or "siteID"),
        years.astype(int).rename(years.name or "collect_year"),
    )
    years_per_site = (crosstab > 0).sum(axis=1)
    counts = {
        "n_sites": int(len(crosstab)),
        "n_years": int(crosstab.shape[1]),
        "n_samples": int(crosstab.to_numpy().sum()),
        "n_multi_year_sites": int((years_per_site > 1).sum()),
        "n_samples_at_multi_year_sites": int(
            crosstab.loc[years_per_site > 1].to_numpy().sum()
        ),
        "min_multi_year_sites": int(min_multi_year_sites),
    }
    return crosstab, counts["n_multi_year_sites"] >= min_multi_year_sites, counts


def site_year_strata(site_of_sample: pd.Series, years: pd.Series) -> pd.Series:
    """Return the strata of L2y: the site and collection year of every sample."""
    site_of_sample = site_of_sample.copy()
    years = years.copy()
    site_of_sample.index = site_of_sample.index.astype(str)
    years.index = years.index.astype(str)
    if not site_of_sample.index.equals(years.index):
        only_site = site_of_sample.index.difference(years.index).tolist()
        only_year = years.index.difference(site_of_sample.index).tolist()
        if only_site or only_year:
            raise ValueError(
                f"site and year labels cover different samples: {len(only_site)} only in the "
                f"sites ({only_site[:5]}), {len(only_year)} only in the years ({only_year[:5]})"
            )
        years = years.reindex(site_of_sample.index)
    if years.isna().any():
        missing = years.index[years.isna()].tolist()
        raise ValueError(f"{len(missing)} samples have no collection year: {missing[:5]}")
    whole_years = years.astype(float)
    if not np.array_equal(whole_years, np.round(whole_years)):
        raise ValueError("collection years must be whole numbers")
    return (
        site_of_sample.astype(str) + "_" + whole_years.astype(int).astype(str)
    ).rename("stratum")


def stratum_size_table(
    strata_of_sample: pd.Series, cover: Sequence[set[str]]
) -> pd.DataFrame:
    """Return the size of every stratum, and how many clusters reach it."""
    strata = strata_of_sample.astype(str).copy()
    strata.index = strata.index.astype(str)
    member_sets = [{str(member) for member in cluster} for cluster in cover]
    clustered = set().union(*member_sets) if member_sets else set()
    rows = []
    for stratum, group in strata.groupby(strata, sort=True):
        samples = set(group.index)
        rows.append(
            {
                "stratum": str(stratum),
                "n_samples": len(samples),
                "n_clustered": len(samples & clustered),
                "n_clusters_reaching": sum(bool(samples & members) for members in member_sets),
                "n_clusters_exhausting": sum(samples <= members for members in member_sets),
            }
        )
    return pd.DataFrame(rows)


def movable_share_by_column(
    values_matrix: np.ndarray,
    strata_of_sample: pd.Series,
    nodes: Sequence[str],
    cols: Sequence[str],
    cover: Sequence[set[str]],
) -> pd.DataFrame:
    """Return the share of the values of every column that the permutation can move."""
    if values_matrix.shape != (len(nodes), len(cols)):
        raise ValueError(
            f"values_matrix is {values_matrix.shape}, expected ({len(nodes)}, {len(cols)})"
        )
    stratum_pool = build_stratum_pool(strata_of_sample, nodes)
    member_rows = np.zeros(len(nodes), dtype=bool)
    for members in observed_index_blocks(cover, nodes):
        member_rows[members] = True

    rows = []
    for col, column in zip(cols, values_matrix.T):
        observed = np.isfinite(column)
        shuffled = np.zeros(column.size, dtype=bool)
        varying = np.zeros(column.size, dtype=bool)
        for pool in stratum_pool.values():
            observed_rows = pool[observed[pool]]
            if observed_rows.size < 2:
                continue
            shuffled[observed_rows] = True
            if np.unique(column[observed_rows]).size > 1:
                varying[observed_rows] = True
        row = {"column": col}
        for prefix, scope in (("all", np.ones(column.size, dtype=bool)), ("member", member_rows)):
            n_observed = int((observed & scope).sum())
            n_shuffled = int((shuffled & scope).sum())
            n_varying = int((varying & scope).sum())
            row.update(
                {
                    f"n_{prefix}_observed": n_observed,
                    f"n_{prefix}_shuffled": n_shuffled,
                    f"share_{prefix}_shuffled": n_shuffled / n_observed if n_observed else np.nan,
                    f"n_{prefix}_varying": n_varying,
                    f"share_{prefix}_varying": n_varying / n_observed if n_observed else np.nan,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def clusters_with_multi_year_site(
    cover: Sequence[set[str]], site_of_sample: pd.Series, years: pd.Series
) -> pd.DataFrame:
    """Return which clusters hold samples of one site from several years."""
    site_of_sample = site_of_sample.copy()
    years = years.copy()
    site_of_sample.index = site_of_sample.index.astype(str)
    years.index = years.index.astype(str)
    rows = []
    for cluster_id, cluster in enumerate(cover, start=1):
        members = sorted(str(member) for member in cluster)
        member_frame = pd.DataFrame(
            {
                "site": site_of_sample.loc[members].astype(str).to_numpy(),
                "year": years.loc[members].astype(int).to_numpy(),
            }
        )
        site_years = member_frame.groupby("site")["year"]
        years_per_site = site_years.nunique()
        multi_year = years_per_site[years_per_site > 1].index.tolist()
        rows.append(
            {
                "cluster_id": cluster_id,
                "size": len(members),
                "n_sites": int(len(years_per_site)),
                "n_site_years": int(member_frame.drop_duplicates().shape[0]),
                "n_multi_year_sites": len(multi_year),
                "multi_year_sites": "; ".join(
                    f"{site}: "
                    + ", ".join(
                        f"{year} x {count}"
                        for year, count in sorted(Counter(site_years.get_group(site)).items())
                    )
                    for site in multi_year
                ),
            }
        )
    return pd.DataFrame(rows)
