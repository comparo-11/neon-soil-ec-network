"""Save and load the clusters."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import networkx as nx

__all__ = [
    "canonicalize_cover",
    "cover_from_records",
    "cover_records",
    "graph_fingerprint",
    "load_cover",
    "save_cover",
]

COVER_SCHEMA = "dpcluso_cover/1"


def canonicalize_cover(cover: Iterable[Iterable[Any]]) -> list[list[str]]:
    """Return the clusters in a fixed order, largest first."""
    clusters = [sorted(str(member) for member in cluster) for cluster in cover]
    clusters.sort(key=lambda members: (-len(members), members))
    return clusters


def cover_records(cover: Iterable[Iterable[Any]]) -> list[dict[str, Any]]:
    """Return the clusters as records with their `cluster_id`."""
    return [
        {"cluster_id": index, "size": len(members), "members": members}
        for index, members in enumerate(canonicalize_cover(cover), start=1)
    ]


def cover_from_records(records: Sequence[Mapping[str, Any]]) -> list[set[str]]:
    """Return the clusters of the records; raise if their order or ids are wrong."""
    clusters = [[str(member) for member in record["members"]] for record in records]
    expected = canonicalize_cover(clusters)
    if clusters != expected:
        raise ValueError(
            "the stored clusters are not in canonical order; the file was written by "
            "something other than `save_cover`"
        )
    stored_ids = [int(record["cluster_id"]) for record in records]
    if stored_ids != list(range(1, len(records) + 1)):
        raise ValueError(
            f"the stored cluster_id column is not 1..{len(records)}: {stored_ids[:10]}"
        )
    return [set(members) for members in expected]


def graph_fingerprint(graph: nx.Graph) -> str:
    """Return the SHA-256 hash of the nodes and edges."""
    nodes = sorted(str(node) for node in graph.nodes())
    edges = sorted(
        tuple(sorted((str(u), str(v)))) for u, v in graph.edges()
    )
    payload = "\n".join(
        [f"n={len(nodes)}", *nodes, f"e={len(edges)}", *[f"{u}\t{v}" for u, v in edges]]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write a JSON file, creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False, ensure_ascii=False)
        handle.write("\n")
    return path


def _read_json(path: Path, label: str) -> dict[str, Any]:
    """Return the content of a JSON file; raise if it is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label}: {path}. Run `build_cover` first."
        )
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"{label} is not a JSON object: {path}")
    return payload


def _check_graph_hash(stored: str | None, expected: str | None, label: str) -> None:
    """Raise if the clusters were built on a different network."""
    if expected is None:
        return
    if stored != expected:
        raise ValueError(
            f"{label} was built on a different graph: stored graph_hash {stored}, "
            f"graph in hand {expected}. Rebuild the cover, or load the distance matrix "
            "and k the cover was written with."
        )


def save_cover(
    cover: Iterable[Iterable[Any]],
    path: Path,
    params: Mapping[str, Any],
    graph_hash: str,
    *,
    label: str | None = None,
) -> Path:
    """Write the clusters as JSON, with their settings and the hash of the network."""
    records = cover_records(cover)
    payload = {
        "schema": COVER_SCHEMA,
        "label": label,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "graph_hash": graph_hash,
        "params": dict(params),
        "n_clusters": len(records),
        "n_covered_nodes": len({member for record in records for member in record["members"]}),
        "clusters": records,
    }
    return _write_json(path, payload)


def load_cover(path: Path, expected_graph_hash: str | None = None) -> list[set[str]]:
    """Return the clusters written by `save_cover`."""
    payload = _read_json(path, "cover file")
    if payload.get("schema") != COVER_SCHEMA:
        raise ValueError(
            f"{path} has schema {payload.get('schema')!r}, expected {COVER_SCHEMA!r}"
        )
    _check_graph_hash(payload.get("graph_hash"), expected_graph_hash, str(path))
    return cover_from_records(payload["clusters"])
