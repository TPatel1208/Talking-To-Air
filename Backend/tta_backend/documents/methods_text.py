"""The wording and order of a document's references and methods appendix, for the Word file and the document view alike."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from tta_backend.documents.methods import Methods
from tta_backend.documents.resolve import APPENDIX_LETTER

REFERENCES_TITLE = "References"
METHODS_TITLE = "Methods"
SOURCES_TITLE = "Data sources"
METHODS_INTRO = (
    "This appendix gives the data and the recorded steps behind the results in this report. "
    "Numbers in brackets refer to the list of references."
)
BUILDS_ON = "Drawn from data retrieved and computed in Analysis {numbers}."
UNEXPLAINED = "The steps behind these are no longer stored: {items}."


@dataclass(frozen=True)
class Part:
    # A "lead" introduces the list after it; "steps" is a numbered list.
    kind: Literal["heading", "paragraph", "lead", "bullets", "steps"]
    text: str = ""
    items: tuple[str, ...] = ()


@dataclass(frozen=True)
class MethodsAppendix:
    title: str
    parts: tuple[Part, ...]


def methods_appendix(methods: Methods, *, after_daily: bool) -> MethodsAppendix | None:
    """The methods appendix, lettered after the daily values when there are any; None with nothing to say."""
    if not (methods.sources or methods.analyses or methods.unexplained):
        return None
    parts = [Part("paragraph", METHODS_INTRO)]
    if methods.sources:
        parts.append(Part("heading", SOURCES_TITLE))
        parts.append(Part("bullets", items=tuple(f"{s.name} [{s.number}]. {s.detail}".rstrip() for s in methods.sources)))
    if methods.notes:
        parts += [Part("lead", "Notes on the data:"), Part("bullets", items=methods.notes)]
    for number, analysis in enumerate(methods.analyses, start=1):
        parts.append(Part("heading", f"Analysis {number}. {analysis.title}" if analysis.title else f"Analysis {number}"))
        parts.append(Part("paragraph", f"Used for {', '.join(analysis.used)}. {analysis.mode}"))
        if analysis.builds_on:
            parts.append(Part("paragraph", BUILDS_ON.format(numbers=", ".join(map(str, analysis.builds_on)))))
        if analysis.steps:
            parts.append(Part("steps", items=analysis.steps))
        if analysis.notes:
            parts += [Part("lead", "Notes:"), Part("bullets", items=analysis.notes)]
    if methods.unexplained:
        parts.append(Part("paragraph", UNEXPLAINED.format(items="; ".join(methods.unexplained))))
    letter = chr(ord(APPENDIX_LETTER) + 1) if after_daily else APPENDIX_LETTER
    return MethodsAppendix(f"Appendix {letter}. {METHODS_TITLE}", tuple(parts))


__all__ = ["REFERENCES_TITLE", "MethodsAppendix", "Part", "methods_appendix"]
