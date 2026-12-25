"""Which section of a new report shows each figure and table, so each is shown once.

Sections are written at the same time and do not see each other's text, so
the choice is made before any is written.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from tta_backend.harness.writing.evidence import Evidence
from tta_backend.harness.writing.outline import OutlineSection
from tta_backend.harness.writing.port import DeskArtifact

_WORD = re.compile(r"[a-z0-9.]+")
_FIGURE_WORDS = frozenset({"figure", "figures", "chart", "charts", "plot", "plots"})
_TABLE_WORDS = frozenset({"table", "tables"})
_MAP_WORDS = frozenset({"map", "maps"})


def _words(text: str) -> set[str]:
    return {word.strip(".") for word in _WORD.findall(text.lower())}


def _names(artifact: DeskArtifact) -> frozenset[str]:
    """The words that ask for this kind of figure or table."""
    if artifact.role == "table":
        return _TABLE_WORDS
    mapped = "map" in artifact.kind or "map" in _words(artifact.title)
    return _FIGURE_WORDS | _MAP_WORDS if mapped else _FIGURE_WORDS


def place(
    sections: Sequence[OutlineSection], runs: Mapping[str, Evidence], artifacts: Mapping[str, DeskArtifact],
) -> dict[str, int]:
    """The section, by its place in ``sections``, that shows each described figure and table: of those drawing
    on its run, one whose title asks for its kind, then one whose guidance does, then the one drawing on
    the fewest runs, then the one sharing most words with its title, then the first."""
    placed: dict[str, int] = {}
    for run_id, run in runs.items():
        drawing = [index for index, section in enumerate(sections) if run_id in section.run_ids]
        if not drawing:
            continue
        for artifact_id in run.result.charts:
            artifact = artifacts.get(artifact_id)
            if artifact is None or artifact_id in placed:
                continue
            kind, title = _names(artifact), _words(artifact.title)

            def rank(index: int, kind: frozenset[str] = kind, title: set[str] = title) -> tuple[bool, bool, int, int, int]:
                section = sections[index]
                heading, guidance = _words(section.title), _words(section.guidance)
                return (
                    not heading & kind, not guidance & kind, len(section.run_ids),
                    -len((heading | guidance) & title), index,
                )

            placed[artifact_id] = min(drawing, key=rank)
    return placed


__all__ = ["place"]
