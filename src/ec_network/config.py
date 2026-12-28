"""Define the paths of the repository and the settings of `config.yaml`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
data_path = REPO_ROOT / "data"
output_path = REPO_ROOT / "results"
metadata_path = data_path / "metagenome_metadata.csv"
predictors_path = data_path / "predictors.csv"

table_dirs = {
    step: output_path / "ec_composition" / step / "tables"
    for step in ("clr_pca_ordination", "distance_matrix", "pca_subspace_knn_network")
}

SETTINGS = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))

VARIABLE_LABELS: dict[str, str] = {
    name: label for group in SETTINGS["variables"].values() for name, label in group.items()
}
VARIABLE_CATEGORIES: dict[str, str] = {
    name: category for category, group in SETTINGS["variables"].items() for name in group
}
VARIABLES = list(VARIABLE_LABELS)


@dataclass(frozen=True)
class DpclusoConfig:
    """Hold the settings of the network, the clusters, and the permutation tests."""

    n_axes: int
    k: int
    din: float
    cpin: float
    min_cluster_size: int
    n_permutations: int
    random_state: int

    @property
    def reference_label(self) -> str:
        """Return the label of the thresholds in the tables."""
        return f"din {self.din:.1f} / cpin {self.cpin:.1f}"

    @property
    def run_id(self) -> str:
        """Return the name of the output directory, made from the settings."""
        return (
            f"pca{self.n_axes}_k{self.k}"
            f"_din{self.din:g}_cpin{self.cpin:g}_min{self.min_cluster_size}"
        )

    @property
    def run_dir(self) -> Path:
        """Return the output directory of these settings."""
        return output_path / "dpcluso" / self.run_id

    def table_dir(self, step: str) -> Path:
        """Return the table directory of one script."""
        return self.run_dir / step / "tables"

    @property
    def distance_matrix_path(self) -> Path:
        """Return the path of the distance matrix of the network."""
        return (
            table_dirs["pca_subspace_knn_network"]
            / f"aitchison_pca{self.n_axes}_distance_matrix.csv"
        )

    @property
    def cover_reference_path(self) -> Path:
        """Return the path of the saved clusters."""
        return self.run_dir / "cover_reference.json"

    def describe(self) -> str:
        """Return a printable summary of the settings."""
        return "\n".join(
            [
                f"run_id={self.run_id}",
                f"  network: {self.n_axes} PCA axes, mutual k-NN at k = {self.k}",
                f"  clusters: {self.reference_label}, at least {self.min_cluster_size} samples",
                f"  permutations: {self.n_permutations}, random_state {self.random_state}",
            ]
        )


def load_config(k: int | None = None) -> DpclusoConfig:
    """Return the settings of `config.yaml`, with another `k` if one is given."""
    settings = {name: SETTINGS[name] for name in DpclusoConfig.__dataclass_fields__}
    if k is not None:
        settings["k"] = k
    return DpclusoConfig(**settings)
