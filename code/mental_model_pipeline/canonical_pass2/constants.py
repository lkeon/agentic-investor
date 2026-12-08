"""Second-pass vocabulary and defaults. Original pipeline constants are unchanged."""

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_PROVIDER = "openai"
DEFAULT_API_BASE = "https://api.openai.com/v1"
DEFAULT_SERVICE_TIER = "default"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_OUTPUT_TOKENS = 1600
PROMPT_VERSION = "1.1"
PUBLIC_ID_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
PUBLIC_ID_LENGTH = 4
CATEGORIES = (
    "Business", "Risk & Capital", "Psychology", "Systems", "Valuation",
    "Macro", "Decisions",
)
EDGE_CATEGORIES = {
    "parent_of": "Hierarchical",
    "related_to": "Association",
    "similar_to": "Association",
    "overlaps_with": "Association",
    "supports": "Reinforcing",
    "contradicts": "Conflicting",
    "causes": "Causal",
    "increases": "Causal",
    "reduces": "Causal",
    "protects_against": "Causal",
    "requires": "Conditional",
    "applies_when": "Conditional",
    "fails_when": "Conditional",
}
# Only these source fields are selected for generation. Never send embeddings,
# scores, source documents, fragment text or the new public identifiers.
SOURCE_FIELDS = (
    "canonical_id", "canonical_code", "investor_id", "kind", "title",
    "proposition", "mechanism", "conditions", "failure_conditions",
    "decision_implications", "decision_stages", "contextual_regimes",
)
PROMPT_FIELDS = tuple(f for f in SOURCE_FIELDS if f not in {"canonical_id", "canonical_code"})
LLM_FIELDS = ("short_title", "primary_category", "secondary_categories", "reasoning_questions")
MODEL_COLUMNS = {
    "public_id": "VARCHAR(4)",
    "short_title": "TEXT",
    "primary_category": "TEXT",
    "secondary_categories": "TEXT[]",
    "reasoning_questions": "TEXT[]",
    "canonical_2_model": "TEXT",
    "canonical_2_version": "TEXT",
    "canonical_2_processed_at": "TIMESTAMPTZ",
}
EDGE_COLUMNS = {"relation_category": "TEXT"}
# Session-level PostgreSQL advisory lock, to prevent two copies of this pass
# from running against the same database. Does not coordinate the first pass.
ADVISORY_LOCK_KEY = 27104732002
