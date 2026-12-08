"""Generate public IDs and structured fields using the OpenAI SDK."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass

from pydantic import ValidationError

from .constants import DEFAULT_API_BASE, DEFAULT_MODEL, PUBLIC_ID_ALPHABET, PUBLIC_ID_LENGTH
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .schemas import GeneratedFields, provider_schema


class GenerationError(RuntimeError):
    """Invalid or incomplete generated content."""


class FatalGenerationError(GenerationError):
    """API or configuration failure; stop and resume later."""


def generate_public_id(used_ids: set[str]) -> str:
    if len(used_ids) >= len(PUBLIC_ID_ALPHABET) ** PUBLIC_ID_LENGTH:
        raise RuntimeError("Public ID namespace exhausted")
    while True:
        value = "".join(secrets.choice(PUBLIC_ID_ALPHABET) for _ in range(PUBLIC_ID_LENGTH))
        if value not in used_ids:
            return value


@dataclass
class Usage:
    requests: int = 0
    responses: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost: float = 0.0
    cost_complete: bool = True

    def record(self, response, model: str, requested_tier: str) -> None:
        self.responses += 1
        u = response.usage
        if u is None:
            self.cost_complete = False
            return
        cached = getattr(u.input_tokens_details, "cached_tokens", 0) or 0
        reasoning = getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0
        self.input_tokens += u.input_tokens
        self.output_tokens += u.output_tokens
        self.cached_tokens += cached
        self.reasoning_tokens += reasoning
        tier = response.service_tier or requested_tier
        if model != DEFAULT_MODEL or tier not in {"default", "flex"}:
            self.cost_complete = False
            return
        discount = 0.5 if tier == "flex" else 1.0
        self.estimated_cost += discount * (
            (u.input_tokens - cached) * 0.10 + cached * 0.01 + u.output_tokens * 0.50
        ) / 1_000_000


class OpenAIGenerator:
    def __init__(self, *, model, reasoning_effort, max_output_tokens,
                 service_tier="default", retries=2, client=None):
        self.model = model
        self.service_tier = service_tier
        self.retries = retries
        self.usage = Usage()
        self.options = dict(model=model, max_output_tokens=max_output_tokens,
                            service_tier=service_tier, store=False,
                            text={"format": {"type": "json_schema", "name": "canonical_pass2_fields",
                                             "strict": True, "schema": provider_schema()}})
        if reasoning_effort != "default":
            self.options["reasoning"] = {"effort": reasoning_effort}
        if client is None:
            from openai import OpenAI
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                raise FatalGenerationError("OPENAI_API_KEY is required")
            client = OpenAI(api_key=key, base_url=DEFAULT_API_BASE, max_retries=retries,
                            timeout=600.0 if service_tier == "flex" else 90.0)
        self.client = client

    def generate(self, model: dict) -> GeneratedFields:
        correction = None
        for _ in range(self.retries + 1):
            self.usage.requests += 1
            try:
                response = self.client.responses.create(
                    **self.options,
                    input=[{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user", "content": build_user_prompt(model, correction)}],
                )
            except Exception as exc:
                # SDK handles transient HTTP failures; stop if it exhausts retries.
                # Do not print provider bodies or credentials.
                raise FatalGenerationError(f"OpenAI request failed ({type(exc).__name__}); check API access and retry") from None
            self.usage.record(response, self.model, self.service_tier)
            if response.status != "completed" or not response.output_text:
                correction = "Return a complete JSON object, without extra text."
                continue
            try:
                return GeneratedFields.model_validate_json(response.output_text)
            except ValidationError as exc:
                correction = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(include_input=False))
        raise GenerationError("No valid structured output after all attempts")
