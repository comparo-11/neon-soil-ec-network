"""Describe when every site was sampled."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

__all__ = [
    "TIME_STATUSES",
    "campaign_span_summary",
    "collect_time_status",
    "local_solar_date",
    "read_collection_dates",
    "site_collection_dates",
    "site_collection_table",
]

TIME_STATUSES = ("time_of_day", "midnight", "no_time")

_TIME_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}[T ](\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?")


def read_collection_dates(
    path: Path,
    id_col: str,
    date_col: str,
    nodes: Sequence[str],
    extra_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Return the raw and parsed collection date of every sample."""
    metadata_df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    missing_cols = sorted({id_col, date_col, *extra_cols} - set(metadata_df.columns))
    if missing_cols:
        raise ValueError(f"{Path(path).name} is missing column(s): {missing_cols}")
    table = (
        metadata_df.assign(**{id_col: metadata_df[id_col].astype(str)})
        .drop_duplicates(id_col)
        .set_index(id_col)
    )
    nodes = [str(node) for node in nodes]
    absent = [node for node in nodes if node not in table.index]
    if absent:
        raise ValueError(f"{len(absent)} samples are absent from {Path(path).name}: {absent[:5]}")
    table = table.loc[nodes]

    raw = table[date_col].astype("string")
    parsed = pd.to_datetime(table[date_col], errors="coerce", utc=True, format="ISO8601")
    if parsed.isna().any():
        unparsed = parsed.index[parsed.isna()].tolist()
        raise ValueError(f"{len(unparsed)} samples have no parsable {date_col}: {unparsed[:5]}")
    dates = pd.DataFrame(
        {
            "collect_date_raw": raw,
            "collect_datetime_utc": parsed,
            "collect_date": parsed.dt.tz_localize(None).dt.normalize(),
        },
        index=pd.Index(nodes, name=id_col),
    )
    for col in extra_cols:
        dates[col] = table[col].to_numpy()
    return dates


def collect_time_status(raw: pd.Series) -> pd.Series:
    """Return whether every date string carries a time of day, midnight, or no time."""
    statuses = []
    for value in raw.astype("string"):
        text = "" if pd.isna(value) else str(value).strip()
        match = _TIME_PATTERN.match(text)
        if match:
            hours, minutes, seconds = match.groups()
            at_midnight = int(hours) == 0 and int(minutes) == 0 and float(seconds or 0) == 0
            statuses.append("midnight" if at_midnight else "time_of_day")
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            statuses.append("no_time")
        else:
            raise ValueError(f"not a recognisable date string: {value!r}")
    return pd.Series(statuses, index=raw.index, name="time_status")


def local_solar_date(datetime_utc: pd.Series, longitude: pd.Series) -> pd.Series:
    """Return the dates under local solar time."""
    shifted = datetime_utc + pd.to_timedelta(longitude.astype(float) / 15.0, unit="h")
    return shifted.dt.tz_localize(None).dt.normalize().rename("local_solar_date")


def site_collection_dates(
    collect_date: pd.Series, site_of_sample: pd.Series, domain_of_sample: pd.Series
) -> pd.DataFrame:
    """Return the sampling dates of every site and year."""
    frame = pd.DataFrame(
        {
            "domainID": domain_of_sample.astype(str),
            "siteID": site_of_sample.astype(str),
            "collect_date": pd.to_datetime(collect_date),
        }
    )
    if frame.isna().any().any():
        raise ValueError("every sample needs a domain, a site and a collection date")
    domains_per_site = frame.groupby("siteID")["domainID"].nunique()
    if (domains_per_site > 1).any():
        raise ValueError(
            f"sites assigned to more than one domain: {domains_per_site[domains_per_site > 1].index.tolist()}"
        )
    frame["collect_year"] = frame["collect_date"].dt.year
    table = (
        frame.groupby(["domainID", "siteID", "collect_year"])
        .agg(
            n_samples=("collect_date", "size"),
            n_dates=("collect_date", "nunique"),
            date_min=("collect_date", "min"),
            date_max=("collect_date", "max"),
        )
        .reset_index()
    )
    table["doy_min"] = table["date_min"].dt.dayofyear
    table["doy_max"] = table["date_max"].dt.dayofyear
    table["span_days"] = (table["date_max"] - table["date_min"]).dt.days
    table["n_samples_site"] = table.groupby("siteID")["n_samples"].transform("sum")
    table["date_min"] = table["date_min"].dt.strftime("%Y-%m-%d")
    table["date_max"] = table["date_max"].dt.strftime("%Y-%m-%d")
    return table[
        [
            "domainID", "siteID", "n_samples_site", "collect_year", "n_samples", "n_dates",
            "date_min", "date_max", "doy_min", "doy_max", "span_days",
        ]
    ].sort_values(["domainID", "siteID", "collect_year"], ignore_index=True)


def site_collection_table(site_dates_df: pd.DataFrame) -> pd.DataFrame:
    """Return the sampling dates with one row per site."""
    def _entry(row: pd.Series) -> str:
        return (
            f"{row['collect_year']} (n = {row['n_samples']}): {row['date_min']} to "
            f"{row['date_max']} (DOY {row['doy_min']}-{row['doy_max']}), {row['span_days']} d"
        )

    rows = []
    for (domain, site), group in site_dates_df.groupby(["domainID", "siteID"], sort=True):
        group = group.sort_values("collect_year")
        rows.append(
            {
                "domainID": domain,
                "siteID": site,
                "n_samples": int(group["n_samples"].sum()),
                "n_years": int(len(group)),
                "samples_by_year": "; ".join(
                    f"{year}: {count}"
                    for year, count in zip(group["collect_year"], group["n_samples"])
                ),
                "collection_by_year": "; ".join(_entry(row) for _, row in group.iterrows()),
                "max_span_days": int(group["span_days"].max()),
            }
        )
    return pd.DataFrame(rows)


def campaign_span_summary(site_dates_df: pd.DataFrame) -> pd.DataFrame:
    """Return the median, maximum, and distribution of the campaign lengths."""
    spans = site_dates_df["span_days"].to_numpy(dtype=float)
    widest = site_dates_df.loc[site_dates_df["span_days"].idxmax()]
    rows = [
        ("n_campaigns", int(spans.size), "site-years, i.e. L2y strata"),
        ("median_span_days", float(np.median(spans)), "median of last minus first date"),
        ("max_span_days", float(spans.max()),
         f"widest campaign: {widest['siteID']} {widest['collect_year']}"),
        ("mean_span_days", float(spans.mean()), "mean of last minus first date"),
        ("n_single_day_campaigns", int((spans == 0).sum()), "every sample on one date"),
        ("n_campaigns_over_7_days", int((spans > 7).sum()), "span longer than one week"),
    ]
    return pd.DataFrame(rows, columns=["quantity", "value", "meaning"])
