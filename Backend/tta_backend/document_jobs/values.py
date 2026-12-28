"""JSON values as Postgres keeps them, so a value held in memory and one read back are the same."""
from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

# How many lists and objects deep a saved value may go; copying a much deeper one would exhaust the stack.
_MAX_DEPTH = 100


def clean_text(text: str) -> str:
    return text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")


def clean_json(data: Any, depth: int = 0) -> Any:
    """``data`` as Postgres gives it back, so a value kept in memory and one read back are alike to the last digit."""
    if isinstance(data, str):
        return clean_text(data)
    if isinstance(data, float):
        # JSONB holds a number by its digits: 1e+20 comes back as a whole number, and -0.0 without its sign.
        return int(Decimal(repr(data))) if "e+" in repr(data) else data or 0.0
    if isinstance(data, dict | list) and depth == _MAX_DEPTH:
        raise ValueError(f"a value may be at most {_MAX_DEPTH} levels deep")
    if isinstance(data, dict):
        return {clean_text(key): clean_json(value, depth + 1) for key, value in data.items()}
    if isinstance(data, list):
        return [clean_json(item, depth + 1) for item in data]
    return data


def as_json(data: Any) -> Any:
    """A copy of ``data`` as JSON gives it back; ValueError for what JSON cannot hold, NaN included."""
    try:
        return json.loads(json.dumps(data, allow_nan=False))
    except TypeError as error:
        raise ValueError(f"not JSON: {error}") from None
    except RecursionError:
        raise ValueError("a value is nested too deeply") from None


__all__ = ["as_json", "clean_json", "clean_text"]
