# Canonical pass 2

Extends the existing local PostgreSQL mental-model database without reconstructing canonical models, embeddings or graph edges. Direct OpenAI, GPT-6 Luna, one structured generation request per model (plus retries). Package version of the prompt: 1.1.

## Files

| File | Purpose |
|---|---|
| `run_pipeline.py` | Main entry point; selects models, runs generation, updates and validates the database. |
| `expand_database.py` | Adds missing columns, unique public-ID index and format constraint. |
| `update_database.py` | Loads records and updates only second-pass fields. |
| `generate_fields.py` | Generates public IDs and calls the OpenAI SDK. |
| `classify_edges.py` | Maps existing edge types deterministically. |
| `validate_database.py` | Checks completeness, IDs, categories, titles, questions and edges. |
| `constants.py` | Vocabulary, defaults and schema definitions. |
| `prompts.py` | One combined generation prompt. |
| `schemas.py` | Structured output schema and local Pydantic validation. |
| `tests/` | Offline tests using mocked API and SQL connections. |

## Setup

Extract the ZIP into the repository root, replacing the previous `canonical_pass2` module. Activate your existing virtual environment. The original repository already declares OpenAI SDK 2.x, SQLAlchemy, Pydantic 2.x and python-dotenv. No extra dependency is introduced. If the SDK is missing, install `openai>=2,<3` in that environment.

Existing root `.env` settings:

```dotenv
DATABASE_URL=postgresql+psycopg://investment_agent_user:PASSWORD@localhost:5432/investment_agent
OPENAI_API_KEY=your-key
```

Optional settings (these are the defaults):

```dotenv
CANONICAL_PASS2_PROVIDER=openai
CANONICAL_PASS2_MODEL=gpt-6-luna
CANONICAL_PASS2_REASONING_EFFORT=low
CANONICAL_PASS2_SERVICE_TIER=default
```

The endpoint is explicitly `https://api.openai.com/v1`. `store=False` is passed to the Responses API. No OpenRouter calls are made. Remote database connections are blocked by default. Use the local source-of-truth database, not Neon, for generation.

## Run

Back up the local database first; stop any original ingestion or canonicalisation jobs during this pass.

```bash
pg_dump -h localhost -U investment_agent_user -d investment_agent -Fc -f investment_agent_pre_pass2.dump
```

```bash
PYTHONPATH=code python -m mental_model_pipeline.canonical_pass2.run_pipeline --dry-run
PYTHONPATH=code python -m mental_model_pipeline.canonical_pass2.run_pipeline --limit 20
PYTHONPATH=code python -m mental_model_pipeline.canonical_pass2.run_pipeline
PYTHONPATH=code python -m mental_model_pipeline.canonical_pass2.run_pipeline --validate-only
```

The dry run does not add columns, write data or call OpenAI. Review the sample before running the full database.

| Option | Behaviour |
|---|---|
| `--help` | Show options. |
| `--dry-run` | Preview only. |
| `--schema-only` | Add columns and constraints only. |
| `--validate-only` | Read-only validation; nonzero exit if incomplete/invalid. |
| `--limit 20` | Process up to 20 pending models, in stable order. |
| `--investor-id buffett` | Restrict to an investor. |
| `--force` | Regenerate selected LLM fields without changing public IDs. |
| `--model` | Override model ID. |
| `--reasoning-effort` | Override reasoning effort; `default` omits the setting. |
| `--service-tier flex` | Optional Flex processing, if supported by model/account. |
| `--max-output-tokens` | Default 1600. |
| `--retries` | SDK retries for transient HTTP errors; also allows retries after invalid output (default 2 each). |
| `--max-consecutive-failures` | Stop after repeated invalid outputs (default 3). |
| `--allow-remote` | Explicitly bypass local database guard; not recommended. |

Each successful model is committed independently. Re-running skips complete records except those with a title outside the new 2–3 word requirement. These legacy records are eligible for regeneration of all four LLM fields. Use `--force` only to deliberately regenerate valid records. The public ID is never replaced. A terminal API error stops generation; rerun after resolving it. SDK automatic transport retries are not counted separately in the displayed API-call counter.

## Added database fields

`canonical_mental_models`:

| Column | SQL type | Rule |
|---|---|---|
| `public_id` | VARCHAR(4) | Permanent unique ID; Python, no `#` stored. |
| `short_title` | TEXT | Exactly **2 or 3 whitespace-separated words**. |
| `primary_category` | TEXT | Exactly one category. |
| `secondary_categories` | TEXT[] | 0–2 distinct categories, excluding primary. |
| `reasoning_questions` | TEXT[] | 2–4 distinct, grounded, open questions. |
| `canonical_2_model` | TEXT | Generation model. |
| `canonical_2_version` | TEXT | Prompt version. |
| `canonical_2_processed_at` | TIMESTAMPTZ | Processing timestamp. |

The metadata column names remain unchanged for compatibility. `short_title` is distinct from the original `title` and `proposition`. The word count is enforced locally before saving and checked during validation; hyphenated terms without spaces count as one word.

Public IDs use `ABCDEFGHJKLMNPQRSTUVWXYZ23456789` (32 characters); database uniqueness is enforced. Duplicate short titles within an investor produce warnings. Categories: Business, Risk & Capital, Psychology, Systems, Valuation, Macro, Decisions.

`canonical_model_edges` gains `relation_category` (TEXT):

| Category | Existing types |
|---|---|
| Hierarchical | parent_of |
| Association | related_to, similar_to, overlaps_with |
| Reinforcing | supports |
| Conflicting | contradicts |
| Causal | causes, increases, reduces, protects_against |
| Conditional | requires, applies_when, fails_when |

Only incident edges are classified in scoped runs. Unknown edge types stop processing before generation. Existing edge directions and strengths remain intact.

## Safety and reporting

The second pass uses explicit additive DDL and UPDATE statements, an advisory lock against concurrent second-pass runs, and per-model commits. It does not protect against concurrent original pipeline replacement operations; do not run those together. It never sends embeddings or original source documents to OpenAI. Input is the existing canonical model's title, kind, investor, proposition, mechanism, conditions, failure conditions, decision implications, decision stages and contextual regimes.

Reported token counts include cached input and reasoning tokens (reasoning already included in output). Cost is an estimate for Luna at the configured historical rates, not an invoice; SDK retries, errors without usage, taxes and pricing changes may affect actual billing. Check the OpenAI usage dashboard.

ORM definitions, export scripts and Neon publishing are intentionally unchanged. Do not use original destructive canonical replacement or `--recreate` after assigning public IDs without a preservation strategy.

## Tests

```bash
PYTHONPATH=code python -m unittest discover -s code/mental_model_pipeline/canonical_pass2/tests -v
```

Tests mock the OpenAI SDK and SQL connections; live API and PostgreSQL integration must be tested locally with the sample run.
