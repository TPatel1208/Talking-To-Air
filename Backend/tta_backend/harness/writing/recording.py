"""Small values a document run's trace entries hold."""
from __future__ import annotations

from typing import Any

from tta_backend.harness.models import Usage
from tta_backend.harness.trace import MAX_JSON_BYTES, InvalidTrace, serialize_json

# Room left in an entry for what is recorded beside a cut text.
_SLACK_BYTES = 512


def usage_view(usage: Usage) -> dict[str, Any]:
    return {
        "model": usage.model_name,
        "model_calls": usage.model_calls,
        "failed_model_calls": usage.failed_model_calls,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }


def cut_text(text: str, limit: int) -> str:
    """``text`` without NULs, cut to ``limit`` characters and to what an entry can hold beside a few small values."""
    text = text.replace("\x00", "")[:limit]
    budget = MAX_JSON_BYTES - _SLACK_BYTES
    while text:
        try:
            if len(serialize_json(text, "text")) <= budget:
                break
        except InvalidTrace:
            pass
        text = text[: len(text) * 3 // 4]
    return text


def fits(value: Any) -> bool:
    try:
        serialize_json(value, "result")
    except InvalidTrace:
        return False
    return True
