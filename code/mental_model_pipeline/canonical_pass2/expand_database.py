"""Add second-pass columns and enforce public-ID uniqueness without replacing tables."""
from __future__ import annotations

from sqlalchemy import inspect, text
from .constants import MODEL_COLUMNS, EDGE_COLUMNS, PUBLIC_ID_ALPHABET

MODEL_TABLE = "canonical_mental_models"
EDGE_TABLE = "canonical_model_edges"
SCHEMA = "public"


def get_columns(connection, table: str) -> set[str]:
    return {column["name"] for column in inspect(connection).get_columns(table, schema=SCHEMA)}


def missing_columns(connection) -> dict[str, list[str]]:
    return {
        MODEL_TABLE: sorted(set(MODEL_COLUMNS) - get_columns(connection, MODEL_TABLE)),
        EDGE_TABLE: sorted(set(EDGE_COLUMNS) - get_columns(connection, EDGE_TABLE)),
    }


def expand_database(connection) -> None:
    """Caller owns the transaction. No DROP, DELETE or replacement operations."""
    # Bound DDL waiting time rather than blocking an active application indefinitely.
    connection.execute(text("SET LOCAL lock_timeout = '5s'"))
    for table, definitions in ((MODEL_TABLE, MODEL_COLUMNS), (EDGE_TABLE, EDGE_COLUMNS)):
        for column, sql_type in definitions.items():
            connection.execute(text(f'ALTER TABLE public.{table} ADD COLUMN IF NOT EXISTS {column} {sql_type}'))
    connection.execute(text("""
        CREATE UNIQUE INDEX IF NOT EXISTS uq_canonical_2_public_id
        ON public.canonical_mental_models (public_id)
    """))
    # NULL is deliberately allowed so the old pipeline can still insert records
    # and interrupted processing can resume. Generated non-null IDs must conform.
    connection.execute(text(f"""
        DO $$ BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint
                WHERE conname = 'ck_canonical_2_public_id'
                  AND conrelid = 'public.canonical_mental_models'::regclass
            ) THEN
                ALTER TABLE public.canonical_mental_models
                ADD CONSTRAINT ck_canonical_2_public_id
                CHECK (public_id IS NULL OR public_id ~ '^[{PUBLIC_ID_ALPHABET}]{{4}}$');
            END IF;
        END $$
    """))
