"""Load and check the input data of the EC composition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from ec_network.config import SETTINGS, data_path, metadata_path, predictors_path

__all__ = [
    "CompositionWorkflowConfig",
    "InputData",
    "load_csv",
    "validate_required_columns",
    "validate_unique_keys",
    "prepare_ec_count_inputs",
    "load_analysis_inputs",
    "attach_group_metadata",
    "summarize_depth",
    "summarize_year_counts",
]


@dataclass(frozen=True)
class CompositionWorkflowConfig:
    """Hold the column names and preprocessing settings."""

    id_col: str = "genomicsSampleID"
    year_col: str = "year"
    ec_prefix: str = "EC:"
    domain_col: str = "domainID"
    site_col: str = "siteID"
    collect_date_col: str = "collectDate"
    longitude_col: str = "locationDecimalLongitude"
    depth_col: str = "sampleFilteredReadNumber"
    log_depth_col: str = "log10_total_ec_hits"
    clr_min_prevalence: float = SETTINGS["clr_min_prevalence"]
    clr_pseudocount: float = SETTINGS["clr_pseudocount"]
    n_components: int = 10
    axis_label_prefix: str = "PC"
    random_state: int = 42

    @property
    def key_cols(self) -> list[str]:
        """Return the columns that identify a sample."""
        return [self.year_col, self.id_col]


@dataclass(frozen=True)
class InputData:
    """Hold the counts and metadata of the samples, and the summaries of the input."""

    counts: pd.DataFrame
    metadata: pd.DataFrame
    input_summary_df: pd.DataFrame
    dropped_ec_audit_df: pd.DataFrame


def load_csv(path: Path, label: str) -> pd.DataFrame:
    """Return a CSV as a table; raise if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required {label} CSV: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def validate_required_columns(
    df: pd.DataFrame, required_cols: Iterable[str], label: str
) -> None:
    """Raise if required columns are missing."""
    missing_cols = [column for column in required_cols if column not in df.columns]
    if missing_cols:
        raise KeyError(f"{label} is missing required columns: {missing_cols}")


def validate_unique_keys(df: pd.DataFrame, key_cols: Sequence[str], label: str) -> None:
    """Raise if a key is duplicated."""
    duplicate_mask = df[list(key_cols)].duplicated()
    if duplicate_mask.any():
        examples = df.loc[duplicate_mask, list(key_cols)].head()
        raise ValueError(f"{label} has duplicate keys:\n{examples}")


def prepare_ec_count_inputs(
    ec_counts_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    config: CompositionWorkflowConfig,
    roster_df: pd.DataFrame | None = None,
) -> InputData:
    """Return the counts and metadata of the samples in the roster."""
    validate_required_columns(
        ec_counts_df, config.key_cols, "EC count table"
    )
    validate_required_columns(
        metadata_df,
        [config.id_col, config.domain_col, config.site_col],
        "Metagenome metadata",
    )
    validate_unique_keys(ec_counts_df, [config.id_col], "EC count table")

    ec_columns = [
        column for column in ec_counts_df.columns if column.startswith(config.ec_prefix)
    ]
    if not ec_columns:
        raise ValueError(f"No column carries the prefix {config.ec_prefix!r}")

    n_samples_before = len(ec_counts_df)
    n_ec_before = len(ec_columns)

    if roster_df is not None:
        validate_required_columns(roster_df, config.key_cols, "Sample roster")
        target_keys = roster_df[config.key_cols].drop_duplicates()
        available_keys = set(map(tuple, ec_counts_df[config.key_cols].to_numpy()))
        missing_keys = [
            key for key in map(tuple, target_keys.to_numpy()) if key not in available_keys
        ]
        if missing_keys:
            raise ValueError(
                f"{len(missing_keys)} roster samples are absent from the EC count table: "
                f"{missing_keys[:5]}"
            )
        ec_counts_df = ec_counts_df.merge(
            target_keys, on=config.key_cols, how="inner"
        ).reset_index(drop=True)
        validate_unique_keys(ec_counts_df, [config.id_col], "Restricted EC count table")

    n_samples_after_restriction = len(ec_counts_df)

    counts = ec_counts_df.set_index(config.id_col)[ec_columns].astype(float)
    if counts.isna().any().any():
        raise ValueError("EC counts contain missing values")

    all_zero_ec = counts.columns[counts.sum(axis=0) == 0]
    if len(all_zero_ec) > 0:
        counts = counts.drop(columns=list(all_zero_ec))
    dropped_ec_audit_df = pd.DataFrame(
        {"ec": list(all_zero_ec), "reason": "all_zero_after_restriction"}
    )

    metadata = ec_counts_df[[config.id_col, config.year_col]].copy()
    group_labels = metadata_df[
        [config.id_col, config.domain_col, config.site_col]
    ].drop_duplicates(subset=config.id_col)
    metadata = metadata.merge(group_labels, on=config.id_col, how="left").set_index(config.id_col)
    metadata[config.depth_col] = counts.sum(axis=1)
    metadata[config.log_depth_col] = np.log10(metadata[config.depth_col].replace(0, np.nan))

    input_summary_df = pd.DataFrame(
        [
            {
                "n_samples_before_restriction": n_samples_before,
                "n_samples_after_restriction": n_samples_after_restriction,
                "n_samples_final": len(counts),
                "n_ec_before": n_ec_before,
                "n_ec_dropped_all_zero": int(len(all_zero_ec)),
                "n_ec_final": counts.shape[1],
                "zero_fraction": float((counts.to_numpy() == 0).mean()),
                "n_unmatched_metadata": int(metadata[config.domain_col].isna().sum()),
                "n_domain_levels": int(metadata[config.domain_col].nunique()),
                "n_site_levels": int(metadata[config.site_col].nunique()),
            }
        ]
    )

    return InputData(
        counts=counts,
        metadata=metadata,
        input_summary_df=input_summary_df,
        dropped_ec_audit_df=dropped_ec_audit_df,
    )


def load_analysis_inputs(config: CompositionWorkflowConfig) -> InputData:
    """Return the counts and metadata of the samples in `predictors.csv`."""
    return prepare_ec_count_inputs(
        load_csv(data_path / "ec_counts.csv", "EC count table"),
        load_csv(metadata_path, "metagenome metadata"),
        config,
        roster_df=load_csv(predictors_path, "predictor table"),
    )


def attach_group_metadata(
    sample_ids: Sequence[str],
    metadata_df: pd.DataFrame,
    config: CompositionWorkflowConfig,
) -> pd.DataFrame:
    """Return the metadata of the given samples; raise if one is missing."""
    validate_required_columns(
        metadata_df,
        [config.id_col, config.domain_col, config.site_col],
        "Metagenome metadata",
    )
    group_cols = [config.domain_col, config.site_col]
    metadata = (
        metadata_df[[config.id_col] + group_cols]
        .drop_duplicates(subset=config.id_col)
        .set_index(config.id_col)
        .reindex(list(sample_ids))
    )
    unmatched = metadata.index[metadata[config.domain_col].isna()].tolist()
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} samples failed to join group metadata: {unmatched[:5]}"
        )
    metadata.index.name = config.id_col
    return metadata


def summarize_depth(
    metadata: pd.DataFrame, config: CompositionWorkflowConfig
) -> pd.DataFrame:
    """Return the distribution of the total EC counts per sample."""
    summary = metadata[config.depth_col].describe(
        percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    )
    frame = summary.to_frame("total_ec_hits").reset_index()
    frame.columns = ["statistic", "total_ec_hits"]
    return frame


def summarize_year_counts(
    metadata: pd.DataFrame, config: CompositionWorkflowConfig
) -> pd.DataFrame:
    """Return the number of samples per year."""
    frame = (
        metadata[config.year_col].value_counts().sort_index().to_frame("n_samples").reset_index()
    )
    frame.columns = [config.year_col, "n_samples"]
    return frame
