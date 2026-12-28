"""Write, read, and format the tables of the analysis, and save its figures."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure


def write_tables(table_dir: Path, tables: Mapping[str, pd.DataFrame]) -> None:
    """Write every table to `<table_dir>/<name>.csv` without its index."""
    table_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(table_dir / f"{name}.csv", index=False)


def read_result(table_dir: Path, name: str) -> pd.DataFrame:
    """Return the table saved in `<table_dir>/<name>.csv`."""
    path = table_dir / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run the analysis workflow first.")
    return pd.read_csv(path, float_precision="round_trip")


def save_pdf(fig: Figure, path: Path, dpi: int = 300) -> None:
    """Save a figure as PDF; `dpi` applies to rasterized parts such as colour bars."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42}):
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")


def format_q(value: float) -> str:
    """Return a q-value as text, with everything below 0.001 as `<0.001`."""
    return "<0.001" if value < 0.001 else f"{value:.3f}"
