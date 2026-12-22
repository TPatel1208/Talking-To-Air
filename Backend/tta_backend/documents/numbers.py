"""How a document prints a number: at a pollutant's reporting decimals when one is known, plainly otherwise.

The rules live in ``datasets.printing``, which the section writer reads too.
"""
from __future__ import annotations

from tta_backend.datasets.printing import format_value, plain_number, printed_finding, unit_key

__all__ = ["format_value", "plain_number", "printed_finding", "unit_key"]
