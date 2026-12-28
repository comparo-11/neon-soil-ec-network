"""Estimate how much of the variance of a variable lies between groups."""

from __future__ import annotations

import numpy as np
import pandas as pd


def icc_one_way(
    values: pd.Series,
    groups: pd.Series,
    *,
    min_group_size: int = 1,
) -> dict[str, float]:
    """Return the one-way ICC(1) of the values over the groups, with its variance components."""
    frame = pd.DataFrame({"value": values, "group": groups}).dropna()
    sizes = frame["group"].value_counts()
    frame = frame[frame["group"].isin(sizes[sizes >= min_group_size].index)]
    n_total = len(frame)
    n_groups = int(frame["group"].nunique())
    result = {
        "icc": np.nan,
        "var_between": np.nan,
        "var_within": np.nan,
        "ms_between": np.nan,
        "ms_within": np.nan,
        "n": n_total,
        "n_groups": n_groups,
        "n0": np.nan,
    }
    if n_groups < 2 or n_total <= n_groups:
        return result

    grand_mean = frame["value"].mean()
    stats = frame.groupby("group")["value"].agg(["mean", "size", "var"])
    between_ss = float((stats["size"] * (stats["mean"] - grand_mean) ** 2).sum())
    within_ss = float(((stats["size"] - 1) * stats["var"].fillna(0.0)).sum())
    ms_between = between_ss / (n_groups - 1)
    ms_within = within_ss / (n_total - n_groups)
    n0 = (n_total - float((stats["size"] ** 2).sum()) / n_total) / (n_groups - 1)
    result.update(ms_between=ms_between, ms_within=ms_within, n0=n0)

    denominator = ms_between + (n0 - 1.0) * ms_within
    if denominator <= 0:
        return result
    result.update(
        icc=(ms_between - ms_within) / denominator,
        var_between=(ms_between - ms_within) / n0,
        var_within=ms_within,
    )
    return result


def nested_variance_components(
    values: pd.Series,
    domains: pd.Series,
    sites: pd.Series,
) -> dict[str, float]:
    """Return the variance split into domain, site within domain, and residual."""
    data = pd.DataFrame({"value": values, "domain": domains, "site": sites}).dropna()
    domains_per_site = data.groupby("site")["domain"].nunique()
    split_sites = list(domains_per_site.index[domains_per_site > 1])
    if split_sites:
        raise ValueError(f"Sites {split_sites} carry more than one domain; sites must nest in domains")

    n_total = len(data)
    site_stats = data.groupby("site")["value"].agg(["mean", "size"])
    site_stats["domain"] = data.drop_duplicates("site").set_index("site")["domain"]
    domain_stats = data.groupby("domain")["value"].agg(["mean", "size"])
    n_domains, n_sites = len(domain_stats), len(site_stats)
    result = {
        "var_domain": np.nan,
        "var_site": np.nan,
        "var_residual": np.nan,
        "sd_domain": np.nan,
        "sd_site": np.nan,
        "sd_residual": np.nan,
        "sd_total": np.nan,
        "share_domain": np.nan,
        "share_site": np.nan,
        "share_residual": np.nan,
        "has_negative_component": False,
        "ss_domain": np.nan,
        "ss_site": np.nan,
        "ss_residual": np.nan,
        "ss_total": np.nan,
        "n": n_total,
        "n_domains": n_domains,
        "n_sites": n_sites,
    }
    if n_domains < 2 or n_sites <= n_domains or n_total <= n_sites:
        return result

    grand_mean = data["value"].mean()
    domain_mean_of_site = domain_stats["mean"].reindex(site_stats["domain"]).to_numpy()
    site_mean_of_row = site_stats["mean"].reindex(data["site"]).to_numpy()

    ss_domain = float((domain_stats["size"] * (domain_stats["mean"] - grand_mean) ** 2).sum())
    ss_site = float((site_stats["size"] * (site_stats["mean"] - domain_mean_of_site) ** 2).sum())
    ss_residual = float(((data["value"] - site_mean_of_row) ** 2).sum())
    ss_total = float(((data["value"] - grand_mean) ** 2).sum())

    ms_domain = ss_domain / (n_domains - 1)
    ms_site = ss_site / (n_sites - n_domains)
    ms_residual = ss_residual / (n_total - n_sites)

    sum_sq_site_in_domain = site_stats.groupby("domain")["size"].apply(lambda s: (s**2).sum())
    ratio = float((sum_sq_site_in_domain / domain_stats["size"]).sum())
    c1 = (n_total - ratio) / (n_sites - n_domains)
    c2 = (ratio - float((site_stats["size"] ** 2).sum()) / n_total) / (n_domains - 1)
    c3 = (n_total - float((domain_stats["size"] ** 2).sum()) / n_total) / (n_domains - 1)

    var_residual = ms_residual
    var_site = (ms_site - ms_residual) / c1
    var_domain = (ms_domain - ms_residual - c2 * var_site) / c3

    clipped = [max(value, 0.0) for value in (var_domain, var_site, var_residual)]
    total = sum(clipped)
    result.update(
        var_domain=var_domain,
        var_site=var_site,
        var_residual=var_residual,
        sd_domain=float(np.sqrt(clipped[0])),
        sd_site=float(np.sqrt(clipped[1])),
        sd_residual=float(np.sqrt(clipped[2])),
        sd_total=float(np.sqrt(total)),
        share_domain=clipped[0] / total if total else np.nan,
        share_site=clipped[1] / total if total else np.nan,
        share_residual=clipped[2] / total if total else np.nan,
        has_negative_component=bool(min(var_domain, var_site, var_residual) < 0),
        ss_domain=ss_domain,
        ss_site=ss_site,
        ss_residual=ss_residual,
        ss_total=ss_total,
    )
    return result
