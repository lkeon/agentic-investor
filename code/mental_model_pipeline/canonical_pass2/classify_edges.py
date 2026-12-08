"""Fixed, deterministic mapping for all existing canonical edge types."""
from __future__ import annotations

from .constants import EDGE_CATEGORIES


def classify_edge(relation_type: str) -> str:
    try:
        return EDGE_CATEGORIES[relation_type]
    except KeyError as exc:
        raise ValueError(f"Unknown relation_type {relation_type!r}; extend EDGE_CATEGORIES explicitly") from exc


def scope_edges(edges: list[dict], selected_ids: set | None) -> list[dict]:
    """None means all edges; otherwise include edges incident to selected models."""
    if selected_ids is None:
        return edges
    return [edge for edge in edges if edge["source_canonical_id"] in selected_ids or edge["target_canonical_id"] in selected_ids]


def classify_all_edges(edges: list[dict]) -> list[dict]:
    updates = []
    for edge in edges:
        category = classify_edge(edge["relation_type"])
        if edge.get("relation_category") != category:
            updates.append({"edge_id": edge["edge_id"], "relation_type": edge["relation_type"], "relation_category": category})
    return updates
