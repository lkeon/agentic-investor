"""Main entry point for the non-destructive canonical_pass2 pipeline."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from sqlalchemy import text
from dotenv import load_dotenv

from .constants import (ADVISORY_LOCK_KEY, DEFAULT_MODEL, DEFAULT_PROVIDER,
                        DEFAULT_REASONING_EFFORT, DEFAULT_SERVICE_TIER, DEFAULT_MAX_OUTPUT_TOKENS, PROMPT_VERSION)
from .expand_database import expand_database, missing_columns
from .update_database import load_models, load_edges, select_models, update_model, update_edges
from .classify_edges import classify_all_edges, scope_edges
from .generate_fields import (OpenAIGenerator, generate_public_id, GenerationError, FatalGenerationError)
from .validate_database import validate_database, validate_public_ids, print_report


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def nonnegative_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return result


def parse_arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expand existing canonical mental models without rebuilding them.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview missing columns and selected records; no API calls or writes.")
    mode.add_argument("--validate-only", action="store_true", help="Read-only validation of stored fields; exit nonzero if incomplete.")
    mode.add_argument("--schema-only", action="store_true", help="Add columns/constraints only; no LLM calls or record updates.")
    parser.add_argument("--limit", type=positive_int, help="Maximum number of pending models to process, in stable order.")
    parser.add_argument("--investor-id", help="Process only the specified existing investor_id.")
    parser.add_argument("--force", action="store_true", help="Regenerate selected LLM fields, preserving existing public IDs.")
    parser.add_argument("--model", default=os.getenv("CANONICAL_PASS2_MODEL", DEFAULT_MODEL), help="OpenAI model ID.")
    parser.add_argument("--reasoning-effort", default=os.getenv("CANONICAL_PASS2_REASONING_EFFORT", DEFAULT_REASONING_EFFORT),
                        choices=("default", "none", "minimal", "low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--service-tier", choices=("default", "flex"),
                        default=os.getenv("CANONICAL_PASS2_SERVICE_TIER", DEFAULT_SERVICE_TIER),
                        help="Standard (default) or discounted Flex processing; no automatic fallback.")
    parser.add_argument("--max-output-tokens", type=positive_int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--retries", type=nonnegative_int, default=2, help="Additional attempts per failed generation.")
    parser.add_argument("--max-consecutive-failures", type=positive_int, default=3, help="Stop after this many consecutive failed models.")
    parser.add_argument("--allow-remote", action="store_true", help="Explicitly allow non-local database targets. Not recommended for generation.")
    args = parser.parse_args(argv)
    if args.validate_only and (args.limit is not None or args.force):
        parser.error("--validate-only supports --investor-id but not --limit or --force")
    if args.schema_only and (args.limit is not None or args.investor_id is not None or args.force):
        parser.error("--schema-only cannot be combined with model selection options")
    return args


def check_database_target(engine, allow_remote: bool) -> str:
    url = engine.url
    if url.get_backend_name() != "postgresql":
        raise RuntimeError("canonical_pass2 requires PostgreSQL")
    host = url.host or "local Unix socket"
    # PostgreSQL connection parameters can override the authority host. Reject
    # unexpected host/hostaddr/service overrides on normal local runs.
    query = url.query
    if not allow_remote and (url.host not in (None, "localhost", "127.0.0.1", "::1") or
                             any(key in query for key in ("host", "hostaddr", "service")) or
                             any(os.getenv(key) for key in ("PGHOST", "PGHOSTADDR", "PGSERVICE"))):
        raise RuntimeError("Remote or overridden database host refused. Set DATABASE_URL to local PostgreSQL, or explicitly pass --allow-remote.")
    return f"{url.database or '(default database)'} on {host}"


def check_local_connection(connection, allow_remote: bool) -> None:
    if allow_remote:
        return
    # Check the actual server address too; Unix socket connections return NULL.
    address = connection.execute(text("SELECT inet_server_addr()::text")).scalar_one()
    if address is not None and address.split('/')[0] not in {"127.0.0.1", "::1"}:
        raise RuntimeError("Connected PostgreSQL server is not loopback; refused without --allow-remote.")


def plan(connection, args):
    models = load_models(connection)
    edges = load_edges(connection)
    scope = [m for m in models if args.investor_id is None or m["investor_id"] == args.investor_id]
    if args.investor_id is not None and not scope:
        raise RuntimeError(f"No models match investor_id {args.investor_id!r}")
    selected = select_models(scope, force=args.force, limit=args.limit)
    if args.limit is not None:
        selected_ids = {m["canonical_id"] for m in selected}
    elif args.investor_id is not None:
        selected_ids = {m["canonical_id"] for m in scope}
    else:
        selected_ids = None
    chosen_edges = scope_edges(edges, selected_ids)
    return models, scope, selected, chosen_edges, selected_ids


def print_usage(generator):
    if generator is None:
        return
    u = generator.usage
    print(f"API calls: {u.requests}; input: {u.input_tokens:,}; output: {u.output_tokens:,}; "
          f"cached: {u.cached_tokens:,}; reasoning (included in output): {u.reasoning_tokens:,} tokens")
    if u.cost_complete and u.requests == u.responses:
        print(f"Estimated Luna cost: ${u.estimated_cost:.6f} (excludes taxes; not an invoice)")
    else:
        print("Cost or usage incomplete; check OpenAI usage dashboard.")


def read_only(connection, args):
    with connection.begin():
        connection.execute(text("SET TRANSACTION READ ONLY"))
        check_local_connection(connection, args.allow_remote)
        models, scope, selected, edges, _ = plan(connection, args)
        missing = missing_columns(connection)
        if args.dry_run:
            print("DRY RUN — no database writes or API calls")
            print(f"Missing columns: {missing}")
            print(f"Pending models selected: {len(selected)}/{len(scope)}")
            _, errors = validate_public_ids(models)
            print(f"Edge updates: {len(classify_all_edges(edges))}")
            for model in selected[:10]:
                print(f"  {model['canonical_code']}: {model['title']}")
            for error in errors:
                print(f"ERROR: {error}")
            return int(bool(errors))
        report = validate_database(scope, edges, all_models=models)
        print_report(report)
        return int(any(missing.values()) or not report.complete or bool(report.errors))


def process_models(connection, selected, used_ids, generator, args):
    processed = failures = consecutive = 0
    for i, model in enumerate(selected, 1):
        label = f"[{i}/{len(selected)}] {model['canonical_code']}"
        try:
            fields = generator.generate(model)
        except GenerationError as exc:
            failures += 1
            consecutive += 1
            print(f"{label}: {exc}", file=sys.stderr, flush=True)
            if isinstance(exc, FatalGenerationError) or consecutive >= args.max_consecutive_failures:
                break
            continue
        public_id = model['public_id'] or generate_public_id(used_ids)
        with connection.begin():
            actual_id = update_model(connection, canonical_id=model['canonical_id'], public_id=public_id,
                                     fields=fields, model_name=args.model, version=PROMPT_VERSION)
        used_ids.add(actual_id)
        processed += 1
        consecutive = 0
        print(f"{label} -> #{actual_id}: {fields.short_title}", flush=True)
    print(f"Processed: {processed}; failed: {failures}; not attempted: {len(selected)-processed-failures}")
    return processed == len(selected)


def run_pipeline(engine, args):
    print(f"Database: {check_database_target(engine, args.allow_remote)}", flush=True)
    if args.dry_run or args.validate_only:
        with engine.connect() as connection:
            return read_only(connection, args)

    generator = None
    start = time.monotonic()
    with engine.connect() as connection:
        with connection.begin():
            check_local_connection(connection, args.allow_remote)
            locked = connection.execute(text("SELECT pg_try_advisory_lock(:key)"), {"key": ADVISORY_LOCK_KEY}).scalar_one()
        if not locked:
            raise RuntimeError("Another canonical_pass2 run holds the database lock")
        try:
            if args.schema_only:
                with connection.begin():
                    expand_database(connection)
                print("Schema expanded; no API calls or record updates")
                return 0
            with connection.begin():
                models, scope, selected, edges, ids = plan(connection, args)
                used_ids, errors = validate_public_ids(models)
                if errors:
                    raise RuntimeError("; ".join(errors[:5]))
                edge_updates = classify_all_edges(edges)
                if len(used_ids) + sum(m['public_id'] is None for m in selected) > 32 ** 4:
                    raise RuntimeError("Insufficient unused public IDs")
            if selected:
                generator = OpenAIGenerator(model=args.model, reasoning_effort=args.reasoning_effort,
                                            max_output_tokens=args.max_output_tokens, service_tier=args.service_tier,
                                            retries=args.retries)
            with connection.begin():
                expand_database(connection)
            print(f"Selected {len(selected)}/{len(scope)} models; {len(edge_updates)} edge updates", flush=True)
            ok = process_models(connection, selected, used_ids, generator, args)
            with connection.begin():
                print(f"Edges updated: {update_edges(connection, edge_updates)}")
                models, edges = load_models(connection), load_edges(connection)
            report = validate_database([m for m in models if ids is None or m['canonical_id'] in ids],
                                       scope_edges(edges, ids), all_models=models)
            print_report(report)
            return int(not ok or not report.complete or bool(report.errors))
        finally:
            print_usage(generator)
            print(f"Elapsed: {time.monotonic()-start:.1f}s")
            # A pooled physical connection must never retain the session lock.
            try:
                if connection.in_transaction():
                    connection.rollback()
                with connection.begin():
                    connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": ADVISORY_LOCK_KEY})
            except Exception:
                connection.invalidate()


def main(argv=None) -> int:
    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
    args = parse_arguments(argv)
    try:
        provider = os.getenv("CANONICAL_PASS2_PROVIDER", DEFAULT_PROVIDER)
        if provider != DEFAULT_PROVIDER:
            raise RuntimeError("canonical_pass2 currently supports direct OpenAI only")
        # Lazy import preserves --help and unit tests without a database URL.
        from mental_model_pipeline.database.connection import engine
        return run_pipeline(engine, args)
    except KeyboardInterrupt:
        print("Interrupted. Committed records are preserved; rerun to resume.", file=sys.stderr)
        return 130
    except Exception as exc:
        # Do not print database URLs, API keys, SQL bind values or response bodies.
        if isinstance(exc, (GenerationError, RuntimeError, ValueError)):
            print(f"Stopped: {exc}", file=sys.stderr)
        else:
            print(f"Stopped: {type(exc).__name__}. Check database connectivity, schema and permissions; committed records are preserved.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
