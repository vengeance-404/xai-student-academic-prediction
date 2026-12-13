"""Request validation and query parameter parsing helpers."""

from __future__ import annotations

import math
import uuid
from typing import Any

from backend.config import FEATURE_NAMES


class ValidationError(Exception):
    """Raised when request payload or query parameters fail validation."""

    def __init__(self, message: str, errors: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.errors = errors or {}


# Validation constraints aligned with student_dataset_10000_rows_encoded.csv
# Observed dataset ranges:
#   study_hours: 1..11, attendance: 40..100, sleep_hours: 4..9,
#   internet_usage: 1..11, assignments_completed: 0..20, previous_score: 35..95
_FEATURE_RULES: dict[str, dict[str, Any]] = {
    "study_hours": {"type": float, "min": 0.0, "max": 24.0},
    "attendance": {"type": float, "min": 0.0, "max": 100.0},
    "sleep_hours": {"type": float, "min": 0.0, "max": 24.0},
    "internet_usage": {"type": float, "min": 0.0, "max": 24.0},
    "assignments_completed": {"type": int, "min": 0, "max": 1000},
    "previous_score": {"type": float, "min": 0.0, "max": 100.0},
}


def _coerce_number(value: Any, target_type: type[int] | type[float]) -> int | float:
    """Coerce numeric inputs while rejecting booleans and non-finite values."""
    if isinstance(value, bool):
        raise ValueError("must be a number, not a boolean")

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be empty")
        numeric = float(stripped)
    elif isinstance(value, (int, float)):
        numeric = float(value)
    else:
        raise ValueError("must be a numeric value")

    if not math.isfinite(numeric):
        raise ValueError("must be a finite number")

    if target_type is int:
        if not numeric.is_integer():
            raise ValueError("must be a whole integer")
        return int(numeric)

    return float(numeric)


def validate_student_features(payload: Any) -> dict[str, float | int]:
    """Validate and normalize student input features for prediction/explanation."""
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object")

    errors: dict[str, str] = {}
    cleaned: dict[str, float | int] = {}

    for field in FEATURE_NAMES:
        if field not in payload or payload[field] is None:
            errors[field] = "Field is required"
            continue

        rule = _FEATURE_RULES[field]
        try:
            value = _coerce_number(payload[field], rule["type"])
        except ValueError as exc:
            errors[field] = str(exc)
            continue

        if value < rule["min"] or value > rule["max"]:
            errors[field] = f"must be between {rule['min']} and {rule['max']}"
            continue

        cleaned[field] = value

    if errors:
        raise ValidationError("Invalid student feature payload", errors=errors)

    return cleaned


def parse_uuid(raw_value: str, field_name: str = "id") -> uuid.UUID:
    """Parse a UUID string or raise ValidationError."""
    try:
        return uuid.UUID(str(raw_value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValidationError(
            f"Invalid UUID for '{field_name}'",
            errors={field_name: "Must be a valid UUID"},
        ) from exc


def parse_pagination(
    raw_limit: str | None,
    raw_offset: str | None,
    default_limit: int = 20,
    max_limit: int = 100,
) -> tuple[int, int]:
    """Validate and parse limit/offset pagination query parameters."""
    errors: dict[str, str] = {}

    limit = default_limit
    if raw_limit is not None:
        try:
            limit = int(raw_limit)
            if limit < 1 or limit > max_limit:
                errors["limit"] = f"must be between 1 and {max_limit}"
        except ValueError:
            errors["limit"] = "must be an integer"

    offset = 0
    if raw_offset is not None:
        try:
            offset = int(raw_offset)
            if offset < 0:
                errors["offset"] = "must be greater than or equal to 0"
        except ValueError:
            errors["offset"] = "must be an integer"

    if errors:
        raise ValidationError("Invalid pagination parameters", errors=errors)

    return limit, offset
