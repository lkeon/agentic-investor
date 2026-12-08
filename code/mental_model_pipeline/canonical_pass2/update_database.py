"""Read existing canonical records and update only second-pass columns."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any
from sqlalchemy import bindparam, text, Text, ARRAY
from .constants import SOURCE_FIELDS, MODEL_COLUMNS, LLM_FIELDS
from .expand_database import MODEL_TABLE, EDGE_TABLE, get_columns
from .schemas import GeneratedFields


def load_models(connection, investor_id: str | None = None) -> list[dict[str, Any]]:
    """Explicit projection excludes embeddings and works before schema expansion."""
    existing = get_columns(connection, MODEL_TABLE)
    projection = list(SOURCE_FIELDS) + [name if name in existing else f"NULL AS {name}" for name in MODEL_COLUMNS]
    where = " WHERE investor_id = :investor_id" if investor_id is not None else ""
    statement = text(f"SELECT {', '.join(projection)} FROM public.{MODEL_TABLE}{where} ORDER BY investor_id, canonical_code")
    params = {"investor_id": investor_id} if investor_id is not None else {}
    return [dict(row) for row in connection.execute(statement, params).mappings()]


def load_edges(connection) -> list[dict[str, Any]]:
    existing = get_columns(connection, EDGE_TABLE)
    category = "relation_category" if "relation_category" in existing else "NULL AS relation_category"
    return [dict(row) for row in connection.execute(text(f"""
        SELECT edge_id, source_canonical_id, target_canonical_id, relation_type, {category}
        FROM public.{EDGE_TABLE} ORDER BY edge_id
    """)).mappings()]


def is_complete(model: Mapping[str, Any]) -> bool:
    return all(model.get(field) is not None for field in MODEL_COLUMNS)


def select_models(models: Iterable[dict[str, Any]], *, force: bool, limit: int | None) -> list[dict[str, Any]]:
    candidates = [model for model in models if force or not is_complete(model)
                  or not 2 <= len(model["short_title"].split()) <= 3]
    return candidates if limit is None else candidates[:limit]


def update_model(connection, *, canonical_id, public_id: str, fields: GeneratedFields,
                 model_name: str, version: str) -> str:
    """Atomic per-model update; COALESCE ensures a pre-existing ID is never replaced."""
    statement = text(f"""
        UPDATE public.{MODEL_TABLE}
        SET public_id = COALESCE(public_id, :public_id),
            short_title = :short_title,
            primary_category = :primary_category,
            secondary_categories = :secondary_categories,
            reasoning_questions = :reasoning_questions,
            canonical_2_model = :model_name,
            canonical_2_version = :version,
            canonical_2_processed_at = CURRENT_TIMESTAMP
        WHERE canonical_id = :canonical_id
        RETURNING public_id
    """).bindparams(
        bindparam("secondary_categories", type_=ARRAY(Text())),
        bindparam("reasoning_questions", type_=ARRAY(Text())),
    )
    result = connection.execute(statement, {
        "canonical_id": canonical_id, "public_id": public_id,
        **fields.model_dump(), "model_name": model_name, "version": version,
    }).scalar_one_or_none()
    if result is None:
        raise RuntimeError("Canonical record disappeared during the second pass; stop the original pipeline.")
    return result


def update_edges(connection, updates: list[dict[str, Any]]) -> int:
    if not updates:
        return 0
    result = connection.execute(text(f"""
        UPDATE public.{EDGE_TABLE}
        SET relation_category = :relation_category
        WHERE edge_id = :edge_id AND relation_type = :relation_type
          AND relation_category IS DISTINCT FROM :relation_category
    """), updates)
    return result.rowcount
