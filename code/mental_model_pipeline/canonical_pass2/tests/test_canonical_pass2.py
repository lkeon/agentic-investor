"""Offline tests. No PostgreSQL connection or API credentials are required."""
from __future__ import annotations

import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4
from types import SimpleNamespace

from pydantic import ValidationError
from sqlalchemy.dialects.postgresql import dialect
from sqlalchemy.engine import make_url

from mental_model_pipeline.canonical_pass2 import constants as c
from mental_model_pipeline.canonical_pass2.classify_edges import classify_all_edges, classify_edge, scope_edges
from mental_model_pipeline.canonical_pass2.generate_fields import OpenAIGenerator, generate_public_id, GenerationError, FatalGenerationError
from mental_model_pipeline.canonical_pass2.prompts import build_user_prompt
from mental_model_pipeline.canonical_pass2.run_pipeline import check_database_target, parse_arguments
from mental_model_pipeline.canonical_pass2.schemas import GeneratedFields, provider_schema
from mental_model_pipeline.canonical_pass2.update_database import is_complete, select_models, update_model, update_edges
from mental_model_pipeline.canonical_pass2.validate_database import validate_database, validate_public_ids
from mental_model_pipeline.canonical_pass2.expand_database import expand_database


VALID = dict(short_title="Uncrowded Markets", primary_category="Valuation", secondary_categories=["Business"],
             reasoning_questions=["Is the discount caused by limited research coverage?", "What genuine risks could explain the low valuation?"])


def source_model(**overrides):
    model = {field: [] for field in c.SOURCE_FIELDS}
    model.update(canonical_id=uuid4(), canonical_code="mmc_pabrai_1234abcd", investor_id="pabrai",
                 kind="causal_claim", title="Uncrowded markets can be mispriced", proposition="Limited competition can create mispricing.")
    model.update({column: None for column in c.MODEL_COLUMNS})
    model.update(overrides)
    return model


def complete_model(**overrides):
    return source_model(**{**VALID, "public_id": "A7K2", "canonical_2_model": c.DEFAULT_MODEL,
                          "canonical_2_version": c.PROMPT_VERSION, "canonical_2_processed_at": "timestamp", **overrides})


def api_response(content, finish_reason="completed"):
    return SimpleNamespace(status=finish_reason, output_text=content, service_tier="default",
        usage=SimpleNamespace(input_tokens=1000, output_tokens=300,
            input_tokens_details=SimpleNamespace(cached_tokens=200),
            output_tokens_details=SimpleNamespace(reasoning_tokens=100)))


class SchemaTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(GeneratedFields.model_validate(VALID).short_title, "Uncrowded Markets")

    def test_invalid_fields(self):
        for overrides in ({"short_title": "Markets"}, {"short_title": "one two three four"}, {"short_title": "one two three four five"},
                          {"primary_category": "Other"}, {"secondary_categories": ["Valuation"]},
                          {"secondary_categories": ["Business", "Business"]},
                          {"secondary_categories": ["Macro", "Business", "Systems"]},
                          {"reasoning_questions": ["Only one question here?"]},
                          {"reasoning_questions": ["No question mark", "What is the relevant evidence?"]},
                          {"reasoning_questions": ["What is the relevant evidence?", "What is the relevant evidence?"]},
                          {"extra_field": "unexpected"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValidationError):
                GeneratedFields.model_validate({**VALID, **overrides})

    def test_provider_schema(self):
        schema = provider_schema()
        self.assertEqual(set(schema["required"]), set(c.LLM_FIELDS))
        self.assertEqual(set(schema["properties"]["primary_category"]["enum"]), set(c.CATEGORIES))
        self.assertFalse(schema["additionalProperties"])

    def test_empty_secondary_allowed(self):
        self.assertEqual(GeneratedFields.model_validate({**VALID, "secondary_categories": []}).secondary_categories, [])


class IdAndEdgeTests(unittest.TestCase):
    def test_ids(self):
        self.assertEqual(len(c.PUBLIC_ID_ALPHABET), 32)
        used = set()
        for _ in range(1000):
            value = generate_public_id(used)
            self.assertEqual(len(value), 4)
            self.assertTrue(set(value) <= set(c.PUBLIC_ID_ALPHABET))
            self.assertNotIn(value, used)
            used.add(value)

    def test_collision_retry(self):
        with patch("mental_model_pipeline.canonical_pass2.generate_fields.secrets.choice", side_effect=list("AAAAAAAB")):
            self.assertEqual(generate_public_id({"AAAA"}), "AAAB")

    def test_all_edge_categories(self):
        self.assertEqual(len(c.EDGE_CATEGORIES), 13)
        for relation, category in c.EDGE_CATEGORIES.items():
            self.assertEqual(classify_edge(relation), category)
        with self.assertRaises(ValueError):
            classify_edge("unknown")

    def test_edge_scope_and_idempotence(self):
        edges = [{"edge_id": 1, "source_canonical_id": 1, "target_canonical_id": 2, "relation_type": "supports", "relation_category": None},
                 {"edge_id": 2, "source_canonical_id": 2, "target_canonical_id": 3, "relation_type": "causes", "relation_category": "Causal"}]
        self.assertEqual(len(scope_edges(edges, {1})), 1)
        self.assertEqual(classify_all_edges(edges), [{"edge_id": 1, "relation_type": "supports", "relation_category": "Reinforcing"}])


class GenerationTests(unittest.TestCase):
    def generator(self, **kwargs):
        options = dict(model=c.DEFAULT_MODEL, reasoning_effort="low", max_output_tokens=1600, client=Mock())
        return OpenAIGenerator(**(options | kwargs))

    def test_request_payload_and_single_call(self):
        model = source_model(embedding=[123.4], supporting_fragment_codes=["private"], public_id="A7K2")
        generator = self.generator()
        generator.client.responses.create.return_value = api_response(json.dumps(VALID))
        result = generator.generate(model)
        payload = generator.client.responses.create.call_args.kwargs
        self.assertEqual(result.short_title, VALID["short_title"])
        self.assertEqual(payload["model"], c.DEFAULT_MODEL)
        self.assertFalse(payload["store"])
        self.assertEqual(payload["service_tier"], "default")
        self.assertTrue(payload["text"]["format"]["strict"])
        self.assertEqual(payload["reasoning"]["effort"], "low")
        for excluded in ("embedding", "supporting_fragment_codes", "public_id", "canonical_id", "private", "123.4"):
            self.assertNotIn(excluded, payload["input"][1]["content"])
        self.assertEqual(generator.client.responses.create.call_count, 1)
        self.assertEqual(generator.usage.input_tokens, 1000)
        self.assertEqual(generator.usage.reasoning_tokens, 100)
        self.assertEqual(generator.usage.cached_tokens, 200)
        self.assertAlmostEqual(generator.usage.estimated_cost, .000232)

    def test_invalid_response_retried(self):
        generator = self.generator(reasoning_effort="default", retries=1)
        generator.client.responses.create.side_effect = [api_response(json.dumps({**VALID, "short_title": "one two three four"})), api_response(json.dumps(VALID))]
        self.assertEqual(generator.generate(source_model()).short_title, VALID["short_title"])
        self.assertEqual(generator.client.responses.create.call_count, 2)
        payload = generator.client.responses.create.call_args.kwargs
        self.assertIn("Previous attempt failed validation", payload["input"][1]["content"])
        self.assertNotIn("reasoning", payload)

    def test_truncation_not_saved(self):
        generator = self.generator(retries=0)
        generator.client.responses.create.return_value = api_response(json.dumps(VALID), "incomplete")
        with self.assertRaises(GenerationError):
            generator.generate(source_model())

    def test_auth_failure_is_fatal(self):
        generator = self.generator()
        generator.client.responses.create.side_effect = RuntimeError("secret provider response")
        with self.assertRaises(FatalGenerationError) as err:
            generator.generate(source_model())
        self.assertNotIn("secret", str(err.exception))
        self.assertEqual(generator.client.responses.create.call_count, 1)

    def test_flex_and_key_selection(self):
        import sys
        sdk = Mock()
        with patch.dict(sys.modules, {"openai": sdk}), patch.dict("os.environ", {"OPENAI_API_KEY": "direct-key", "OPENROUTER_API_KEY": "other-key"}, clear=True):
            generator = OpenAIGenerator(model=c.DEFAULT_MODEL, reasoning_effort="low", max_output_tokens=1600, service_tier="flex")
            self.assertEqual(generator.options["service_tier"], "flex")
            self.assertEqual(sdk.OpenAI.call_args.kwargs["api_key"], "direct-key")
            self.assertEqual(sdk.OpenAI.call_args.kwargs["base_url"], "https://api.openai.com/v1")
            self.assertEqual(sdk.OpenAI.call_args.kwargs["timeout"], 600)
        with patch.dict(sys.modules, {"openai": sdk}), patch.dict("os.environ", {}, clear=True), self.assertRaises(FatalGenerationError):
            OpenAIGenerator(model=c.DEFAULT_MODEL, reasoning_effort="low", max_output_tokens=1600)

    def test_refusal(self):
        generator = self.generator(retries=0)
        generator.client.responses.create.return_value = api_response("")
        with self.assertRaises(GenerationError):
            generator.generate(source_model())

    def test_cli_tier(self):
        with patch.dict("os.environ", {}, clear=True):
            args = parse_arguments([])
            self.assertEqual(args.model, "gpt-6-luna")
            self.assertEqual(args.service_tier, "default")
            self.assertEqual(parse_arguments(["--service-tier", "flex"]).service_tier, "flex")


class DatabaseTests(unittest.TestCase):
    def test_selection_and_resume(self):
        models = [complete_model(), source_model(), source_model()]
        self.assertTrue(is_complete(models[0]))
        self.assertEqual(select_models(models, force=False, limit=1), [models[1]])
        self.assertEqual(select_models(models, force=True, limit=1), [models[0]])
        legacy = complete_model(short_title="A Four Word Title")
        self.assertFalse(validate_database([legacy], []).complete)
        self.assertEqual(select_models([legacy], force=False, limit=None), [legacy])
        self.assertTrue(is_complete(complete_model(short_title="Three Word Title")))

    def test_update_only_new_columns_and_preserve_id(self):
        connection = Mock()
        connection.execute.return_value.scalar_one_or_none.return_value = "A7K2"
        result = update_model(connection, canonical_id=uuid4(), public_id="BBBB", fields=GeneratedFields.model_validate(VALID), model_name=c.DEFAULT_MODEL, version="1.0")
        self.assertEqual(result, "A7K2")
        stmt, params = connection.execute.call_args.args
        sql = str(stmt.compile(dialect=dialect()))
        self.assertIn("COALESCE(public_id", sql)
        self.assertIn("WHERE canonical_id", sql)
        for field in ("embedding", "proposition", "base_weight", "updated_at", "concept_family"):
            self.assertNotIn(field, sql)
        self.assertEqual(params["secondary_categories"], ["Business"])

    def test_schema_ddl_is_additive(self):
        connection = Mock()
        expand_database(connection)
        sql = "\n".join(str(call.args[0]) for call in connection.execute.call_args_list)
        self.assertIn("CREATE UNIQUE INDEX IF NOT EXISTS", sql)
        self.assertIn("ADD COLUMN IF NOT EXISTS", sql)
        for forbidden in ("DROP TABLE", "DELETE FROM", "TRUNCATE", "UPDATE public"):
            self.assertNotIn(forbidden, sql)
        for field in (*c.MODEL_COLUMNS, *c.EDGE_COLUMNS):
            self.assertIn(field, sql)

    def test_edge_update_changes_only_category(self):
        connection = Mock()
        update_edges(connection, [{"edge_id": uuid4(), "relation_type": "supports", "relation_category": "Reinforcing"}])
        stmt = str(connection.execute.call_args.args[0])
        self.assertIn("SET relation_category", stmt)
        self.assertNotIn("relation_strength", stmt)
        self.assertNotIn("relation_confidence", stmt)
        self.assertNotIn("DELETE", stmt)

    def test_validation_completeness_and_duplicate_titles(self):
        model = complete_model()
        second = complete_model(public_id="A7K3", canonical_code="other")
        report = validate_database([model, second], [])
        self.assertTrue(report.complete)
        self.assertFalse(report.errors)
        self.assertEqual(len(report.warnings), 1)
        self.assertFalse(validate_database([source_model()], []).complete)
        self.assertTrue(validate_database([model, complete_model()], []).errors)
        self.assertTrue(validate_public_ids([source_model(public_id="O0I1")])[1])

    def test_cli_defaults_and_remote_guard(self):
        args = parse_arguments(["--dry-run", "--limit", "20"])
        self.assertTrue(args.dry_run)
        self.assertEqual(args.limit, 20)
        remote = Mock(url=make_url("postgresql+psycopg://user:password@remote.example/db"))
        with self.assertRaises(RuntimeError):
            check_database_target(remote, False)
        self.assertNotIn("password", check_database_target(remote, True))
        with patch.dict("os.environ", {}, clear=True):
            local = Mock(url=make_url("postgresql+psycopg://user:password@localhost/db"))
            self.assertEqual(check_database_target(local, False), "db on localhost")


if __name__ == "__main__":
    unittest.main()
