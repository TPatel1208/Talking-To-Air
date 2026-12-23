"""The pollutant whose reporting decimals print a finding, found from the handles behind it."""
from __future__ import annotations

from collections.abc import Awaitable, Callable, MutableMapping

from tta_backend.datasets.printing import unit_key
from tta_backend.datasets.standards import load_standards
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.results import Finding

# How far up a finding's lineage the pollutant is looked for.
MAX_LINEAGE = 64

# The user's record for a handle id, or None when there is none.
Lookup = Callable[[str], Awaitable[HandleRecord | None]]


def pollutant_named(record: HandleRecord) -> str | None:
    """The standards pollutant a handle record holds, if it names one.

    A source's own record names it in its ``pollutant`` parameter; any record
    names it by a quantity that starts with the pollutant's standards name,
    as "Ozone concentration" does, which derived handles carry on.
    """
    standards = load_standards()
    named = record.parameters.get("pollutant")
    if (record.operation or "").startswith("sources.") and isinstance(named, str) and named in standards:
        return named
    quantity = record.descriptor.quantity or ""
    for key, info in standards.items():
        if quantity == info.name or quantity.startswith(info.name + " "):
            return key
    return None


async def finding_pollutant(
    finding: Finding, lookup: Lookup, cache: MutableMapping[str, HandleRecord | None],
) -> str | None:
    """The pollutant whose reporting decimals format ``finding``, or None.

    The nearest generation of the finding's lineage that names a pollutant
    decides, and only when it names exactly one. The decimals apply only to a
    value in the pollutant's standards unit, so the finding's unit must be it.
    ``cache`` keeps each record looked up, by handle id.
    """
    if finding.unit is None or isinstance(finding.value, str):
        return None
    generation = [finding.source_handle]
    seen = set(generation)
    while generation and len(seen) <= MAX_LINEAGE:
        records: list[HandleRecord] = []
        for handle in generation:
            if handle not in cache:
                cache[handle] = await lookup(handle)
            record = cache[handle]
            if record is not None:
                records.append(record)
        named = {p for p in (pollutant_named(r) for r in records) if p is not None}
        if named:
            if len(named) != 1:
                return None
            pollutant = named.pop()
            unit = load_standards()[pollutant].unit
            return pollutant if unit_key(finding.unit) == unit_key(unit) else None
        generation = [p for r in records for p in r.parents if p not in seen]
        seen.update(generation)
    return None


__all__ = ["MAX_LINEAGE", "Lookup", "finding_pollutant", "pollutant_named"]
