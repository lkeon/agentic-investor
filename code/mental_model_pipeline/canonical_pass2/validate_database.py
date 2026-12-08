"""Validate persisted second-pass content and fixed edge categories."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any
from pydantic import ValidationError
from .constants import EDGE_CATEGORIES, LLM_FIELDS, MODEL_COLUMNS, PUBLIC_ID_ALPHABET, PUBLIC_ID_LENGTH
from .schemas import GeneratedFields
from .update_database import is_complete


@dataclass
class ValidationReport:
    models: int = 0
    complete_models: int = 0
    edges: int = 0
    classified_edges: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.models == self.complete_models and self.edges == self.classified_edges


def validate_public_ids(models: list[dict[str, Any]]) -> tuple[set[str], list[str]]:
    counts = Counter(model["public_id"] for model in models if model.get("public_id") is not None)
    errors = []
    for value, count in counts.items():
        if not isinstance(value, str) or len(value) != PUBLIC_ID_LENGTH or any(char not in PUBLIC_ID_ALPHABET for char in value):
            errors.append(f"Invalid stored public_id {value!r}")
        if count > 1:
            errors.append(f"Duplicate stored public_id {value!r} ({count} models)")
    return set(counts), errors


def validate_database(models: list[dict], edges: list[dict], *, all_models: list[dict] | None = None) -> ValidationReport:
    report = ValidationReport(models=len(models), edges=len(edges))
    _, id_errors = validate_public_ids(models if all_models is None else all_models)
    report.errors.extend(id_errors)
    short_titles: dict[tuple[str, str], list[str]] = defaultdict(list)
    for model in models:
        code = model["canonical_code"]
        if not is_complete(model):
            continue
        try:
            GeneratedFields.model_validate({field: model[field] for field in LLM_FIELDS})
            if not model["canonical_2_model"].strip() or not model["canonical_2_version"].strip():
                raise ValueError("Empty second-pass provenance")
        except (ValidationError, ValueError, AttributeError) as exc:
            report.errors.append(f"{code}: invalid second-pass fields ({type(exc).__name__})")
            continue
        report.complete_models += 1
        short_titles[(model["investor_id"], " ".join(model["short_title"].split()).casefold())].append(code)
    for (investor, title), codes in short_titles.items():
        if len(codes) > 1:
            report.warnings.append(f"Repeated short title for {investor}: {title!r} ({len(codes)} models)")
    for edge in edges:
        expected = EDGE_CATEGORIES.get(edge["relation_type"])
        actual = edge.get("relation_category")
        if expected is None:
            report.errors.append(f"Unknown edge type {edge['relation_type']!r} (edge {edge['edge_id']})")
        elif actual is None:
            continue
        elif actual != expected:
            report.errors.append(f"Edge {edge['edge_id']}: expected {expected}, found {actual!r}")
        else:
            report.classified_edges += 1
    return report


def print_report(report: ValidationReport, *, label: str = "Database") -> None:
    print(f"{label}: {report.complete_models}/{report.models} complete models; "
          f"{report.classified_edges}/{report.edges} classified edges; "
          f"{len(report.errors)} error(s), {len(report.warnings)} warning(s).")
    for message in report.errors[:20]:
        print(f"  ERROR: {message}")
    for message in report.warnings[:10]:
        print(f"  WARNING: {message}")
    if len(report.errors) > 20 or len(report.warnings) > 10:
        print("  Additional messages omitted from console summary.")
