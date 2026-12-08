"""Strict local validation and portable provider JSON schema."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from .constants import CATEGORIES

Category = Literal["Business", "Risk & Capital", "Psychology", "Systems", "Valuation", "Macro", "Decisions"]


class GeneratedFields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    short_title: str = Field(min_length=1, max_length=120)
    primary_category: Category
    secondary_categories: list[Category] = Field(max_length=2)
    reasoning_questions: list[str] = Field(min_length=2, max_length=4)

    @field_validator("short_title")
    @classmethod
    def check_title(cls, value: str) -> str:
        value = " ".join(value.split())
        if not 2 <= len(value.split()) <= 3:
            raise ValueError("short_title must contain 2–3 whitespace-separated words")
        return value

    @field_validator("reasoning_questions")
    @classmethod
    def check_questions(cls, values: list[str]) -> list[str]:
        values = [" ".join(value.split()) for value in values]
        if any(not value.endswith("?") or len(value) < 12 or len(value) > 400 for value in values):
            raise ValueError("each reasoning question must be 12–400 characters and end in '?' ")
        if len({value.casefold() for value in values}) != len(values):
            raise ValueError("reasoning questions must be distinct")
        return values

    @model_validator(mode="after")
    def check_categories(self) -> GeneratedFields:
        if self.primary_category in self.secondary_categories:
            raise ValueError("primary category cannot also be secondary")
        if len(set(self.secondary_categories)) != len(self.secondary_categories):
            raise ValueError("secondary categories must be distinct")
        return self


def provider_schema() -> dict:
    """Use a conservative JSON Schema subset; enforce finer rules locally."""
    return {
        "type": "object",
        "properties": {
            "short_title": {"type": "string"},
            "primary_category": {"type": "string", "enum": list(CATEGORIES)},
            "secondary_categories": {"type": "array", "items": {"type": "string", "enum": list(CATEGORIES)}},
            "reasoning_questions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["short_title", "primary_category", "secondary_categories", "reasoning_questions"],
        "additionalProperties": False,
    }
