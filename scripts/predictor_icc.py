"""Compute the share of the variance of every variable that lies between sites and between domains."""

from __future__ import annotations

import pandas as pd

from ec_network.config import (
    VARIABLE_CATEGORIES,
    VARIABLE_LABELS,
    VARIABLES,
    metadata_path,
    output_path,
    predictors_path,
)
from ec_network.output import write_tables
from ec_network.variance_components import icc_one_way, nested_variance_components

KEY_COLS = ["year", "genomicsSampleID"]
SITE_COL = "siteID"
DOMAIN_COL = "domainID"
NESTED_COLS = [
    "n", "n_domains", "n_sites",
    "var_domain", "var_site", "var_residual",
    "share_domain", "share_site", "share_residual",
    "sd_domain", "sd_site", "sd_residual", "sd_total",
    "has_negative_component",
]


def attach_groups(predictors_df: pd.DataFrame) -> pd.DataFrame:
    """Return the variables with their site and domain labels."""
    groups_df = pd.read_csv(metadata_path, encoding="utf-8-sig")
    merged_df = predictors_df.merge(
        groups_df[KEY_COLS + [SITE_COL, DOMAIN_COL]], on=KEY_COLS, how="left", validate="one_to_one"
    )
    n_unlabelled = int(merged_df[[SITE_COL, DOMAIN_COL]].isna().any(axis=1).sum())
    if n_unlabelled:
        raise ValueError(f"{n_unlabelled} predictor rows have no site/domain label in metagenome_metadata.csv")
    domains_per_site = merged_df.groupby(SITE_COL)[DOMAIN_COL].nunique()
    if (domains_per_site > 1).any():
        raise ValueError(f"Sites in several domains: {list(domains_per_site.index[domains_per_site > 1])}")
    return merged_df


def icc_table(merged_df: pd.DataFrame, labels_df: pd.DataFrame, group_col: str, count_name: str) -> pd.DataFrame:
    """Return the ICC of every variable over one grouping column."""
    results = pd.DataFrame(
        [icc_one_way(merged_df[column], merged_df[group_col]) for column in labels_df["predictor"]]
    )
    if results["icc"].isna().any():
        raise ValueError(f"the {group_col} ICC is undefined for some predictor")
    columns = ["n", "n_groups", "n0", "icc", "var_between", "var_within"]
    return labels_df.join(results[columns].rename(columns={"n_groups": count_name}))


def main() -> None:
    labels_df = pd.DataFrame(
        {
            "predictor": VARIABLES,
            "display_name": VARIABLE_LABELS.values(),
            "category": VARIABLE_CATEGORIES.values(),
        }
    )
    merged_df = attach_groups(pd.read_csv(predictors_path, encoding="utf-8-sig"))
    nested = pd.DataFrame(
        [
            nested_variance_components(merged_df[column], merged_df[DOMAIN_COL], merged_df[SITE_COL])
            for column in labels_df["predictor"]
        ]
    )
    if nested["share_residual"].isna().any():
        raise ValueError("the nested decomposition is undefined for some predictor")
    tables = {
        "predictor_icc_site": icc_table(merged_df, labels_df, SITE_COL, "n_sites"),
        "predictor_icc_domain": icc_table(merged_df, labels_df, DOMAIN_COL, "n_domains"),
        "predictor_icc_nested": labels_df.join(nested[NESTED_COLS]),
    }
    write_tables(output_path / "tables" / "predictor_icc" / "tables", tables)
    print(tables["predictor_icc_site"][["predictor", "icc"]].to_string(index=False))


if __name__ == "__main__":
    main()
