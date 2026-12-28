"""Build the clusters of the network with DPClusO."""

from __future__ import annotations

import time

import networkx as nx
import pandas as pd

from ec_network.composition.clustering import dpcluso_clusters, filter_cover
from ec_network.composition.dpcluso.context import load_config_from_args, load_context
from ec_network.composition.dpcluso.cover_io import canonicalize_cover, save_cover
from ec_network.composition.network import graph_summary_table


def build_cover(
    graph: nx.Graph, din: float, cpin: float, min_cluster_size: int
) -> tuple[list[set[str]], list[set[str]], float]:
    """Return the clusters before and after the size filter, and the seconds taken."""
    start = time.perf_counter()
    raw_cover = dpcluso_clusters(graph, density_threshold=din, cp_threshold=cpin)
    cover = [set(members) for members in canonicalize_cover(filter_cover(raw_cover, min_cluster_size))]
    return raw_cover, cover, time.perf_counter() - start


def main() -> None:
    cfg = load_config_from_args(__doc__)
    ctx = load_context(cfg, need=("graph",))
    raw_cover, cover, seconds = build_cover(ctx.graph, cfg.din, cfg.cpin, cfg.min_cluster_size)

    raw_nodes = {node for cluster in raw_cover for node in cluster}
    kept_nodes = {node for cluster in cover for node in cluster}
    filter_df = pd.DataFrame(
        [
            {
                "setting": cfg.reference_label,
                "seconds": round(seconds, 3),
                "n_clusters_raw": len(raw_cover),
                "n_clusters_kept": len(cover),
                "n_clusters_dropped": len(raw_cover) - len(cover),
                "n_nodes_only_in_dropped_clusters": len(raw_nodes - kept_nodes),
            }
        ]
    )
    table_dir = cfg.table_dir("build_cover")
    table_dir.mkdir(parents=True, exist_ok=True)
    graph_summary_table(ctx.graph, f"{cfg.n_axes} axes").to_csv(
        table_dir / "network_summary.csv", index=False
    )
    filter_df.to_csv(table_dir / "size_filter.csv", index=False)

    save_cover(
        cover,
        cfg.cover_reference_path,
        params={
            name: getattr(cfg, name)
            for name in ("n_axes", "k", "din", "cpin", "min_cluster_size")
        },
        graph_hash=ctx.graph_hash,
        label=cfg.reference_label,
    )
    print(cfg.describe())
    print(f"{len(cover)} clusters -> {cfg.cover_reference_path}")


if __name__ == "__main__":
    main()
