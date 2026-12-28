"""Compute the Pearson and Spearman correlations between the variables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ec_network.config import VARIABLE_CATEGORIES, VARIABLE_LABELS, VARIABLES, output_path, predictors_path
from ec_network.output import write_tables

METHODS = ("pearson", "spearman")
MIN_PERIODS = 3
STRONG_CORRELATION = 0.7


def strong_pairs_table(correlations: dict[str, pd.DataFrame], sample_sizes: pd.DataFrame) -> pd.DataFrame:
    """Return the pairs that reach the threshold under any method."""
    columns = list(sample_sizes.columns)
    rows = []
    for i, j in zip(*np.triu_indices(len(columns), k=1)):
        first, second = columns[i], columns[j]
        values = {f"{name}_r": float(matrix.loc[first, second]) for name, matrix in correlations.items()}
        rows.append(
            {
                "variable_1": first,
                "variable_2": second,
                "category_1": VARIABLE_CATEGORIES[first],
                "category_2": VARIABLE_CATEGORIES[second],
                **values,
                "max_abs_r": max(abs(value) for value in values.values()),
                "n": int(sample_sizes.loc[first, second]),
            }
        )
    pairs_df = pd.DataFrame(rows)
    pairs_df = pairs_df[pairs_df["max_abs_r"] >= STRONG_CORRELATION]
    return pairs_df.sort_values("max_abs_r", ascending=False, ignore_index=True)


def main() -> None:
    columns = VARIABLES
    values = pd.read_csv(predictors_path)[columns]
    values = values.apply(pd.to_numeric, errors="raise")
    observed = values.notna().astype(int)
    sample_sizes = observed.T.dot(observed)
    correlations = {method: values.corr(method=method, min_periods=MIN_PERIODS) for method in METHODS}
    if any(matrix.isna().any(axis=None) for matrix in correlations.values()):
        raise ValueError(f"some predictor pair has fewer than {MIN_PERIODS} jointly observed samples")

    tables = {
        "variable_availability": pd.DataFrame(
            {
                "variable": columns,
                "display_name": [VARIABLE_LABELS[column] for column in columns],
                "category": [VARIABLE_CATEGORIES[column] for column in columns],
                "n_observed": values.notna().sum().to_numpy(),
                "n_missing": values.isna().sum().to_numpy(),
                "missing_rate": values.isna().sum().to_numpy() / len(values),
            }
        ),
        "variable_pairwise_sample_size": sample_sizes.rename_axis("variable").reset_index(),
        "variable_strong_correlation_pairs": strong_pairs_table(correlations, sample_sizes),
    }
    for method, matrix in correlations.items():
        tables[f"variable_correlation_{method}"] = matrix.rename_axis("variable").reset_index()
    write_tables(output_path / "figures" / "predictor_correlation_heatmap" / "tables", tables)
    print(tables["variable_strong_correlation_pairs"].to_string(index=False))


if __name__ == "__main__":
    main()
