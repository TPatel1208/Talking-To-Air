"""The checks every proposed revision passes before it is stored.

Checks only read: they return every failure found, never the first alone, and
write nothing. A revision may refer only to findings and charts of the
results it names in ``run_ids``, to tables those results produced, and to
sections the document has. A figure names charts, or map tables, which it
draws as maps; any other table is refused in a figure. Model-written text may not type numbers other
than dates, years, times of day, the names in ``ALLOWED_NUMERIC_NAMES`` and a
NAAQS's own numbers (its level with its unit, said of a standard, and the
percentile and years of its form), nor write counts from two up as words, nor repeat a finding's unit just
after its reference when the reference prints it (``datasets.printing.shown_unit``), nor leave a top-level
paragraph without a sentence's last mark.
A model may mark a paragraph ``edited`` only by carrying a person's paragraph
through unchanged from the section's current revision.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any, Literal, Protocol

from tta_backend.datasets.printing import shown_unit
from tta_backend.datasets.standards import load_standards
from tta_backend.documents.artifacts import ArtifactInfo, describe, is_map_table
from tta_backend.documents.model import AuthorKind, Section
from tta_backend.documents.nodes import (
    Block,
    BulletList,
    ExternalFigure,
    FigureRef,
    FindingRef,
    GapNode,
    Heading,
    Inline,
    Mark,
    MarkNode,
    OrderedList,
    Paragraph,
    ParagraphAttrs,
    SectionBody,
    SectionRef,
    TableRef,
    Text,
)
from tta_backend.harness.results import ModeKind, Result
from tta_backend.harness.results_store import ResultStore
from tta_backend.harness.storage import Stores
from tta_backend.services.artifact_store import ArtifactStore, is_table_id
from tta_backend.services.chart_service import ChartService

CheckName = Literal["shape", "references", "numbers", "mode", "version", "ownership"]

# Names with digits a writer may type. Matched as whole words, case ignored.
ALLOWED_NUMERIC_NAMES: tuple[str, ...] = (
    "PM2.5", "PM₂.₅", "PM10", "PM₁₀",
    "O3", "O₃", "NO2", "NO₂", "SO2", "SO₂",
    "1-hour", "8-hour", "24-hour", "1-hr", "8-hr", "24-hr",
    "MDA8", "MDA1",
    "µg/m3", "µg/m³", "μg/m3", "μg/m³", "ug/m3",
)

_MODE_RANK: dict[ModeKind, int] = {"exploratory": 0, "draft": 1, "validated": 2}

MODEL_AUTHORS: frozenset[AuthorKind] = frozenset({"writer", "reviewer"})


@dataclass(frozen=True)
class CheckFailure:
    check: CheckName
    message: str
    # Where the node is, as a JSON pointer into the body, such as /content/2/content/0.
    path: str | None = None


class ReferenceReader(Protocol):
    async def results(self, user_id: str, run_ids: Sequence[str]) -> Mapping[str, Result]:
        """The user's results for ``run_ids`` by run id; runs with none, or another user's, are absent."""
        ...

    async def charts(self, user_id: str, chart_ids: Sequence[str]) -> Mapping[str, Mapping[str, Any]]:
        """The stored payloads of the charts among ``chart_ids`` the user owns, by id."""
        ...

    async def tables(self, user_id: str, table_ids: Sequence[str]) -> Mapping[str, Mapping[str, Any]]:
        """Each table among ``table_ids`` the user owns, as ``{"title", "metadata"}``, by id."""
        ...


class StoreReferenceReader:
    """Reads results from the harness result store, charts and tables from the app's stores."""

    def __init__(self, results: ResultStore, charts: ChartService, artifacts: ArtifactStore) -> None:
        self._results = results
        self._charts = charts
        self._artifacts = artifacts

    @classmethod
    def from_stores(cls, stores: Stores, charts: ChartService, artifacts: ArtifactStore) -> StoreReferenceReader:
        return cls(stores.results, charts, artifacts)

    async def results(self, user_id: str, run_ids: Sequence[str]) -> Mapping[str, Result]:
        return await self._results.for_runs(user_id, run_ids)

    async def charts(self, user_id: str, chart_ids: Sequence[str]) -> Mapping[str, Mapping[str, Any]]:
        return await self._charts.get_owned_charts(list(chart_ids), user_id) if chart_ids else {}

    async def tables(self, user_id: str, table_ids: Sequence[str]) -> Mapping[str, Mapping[str, Any]]:
        owned: dict[str, Mapping[str, Any]] = {}
        for table_id in dict.fromkeys(table_ids):
            try:
                reference = await self._artifacts.reference(table_id, user_id)
            except KeyError:
                # Missing and another user's alike.
                continue
            owned[table_id] = {"title": reference.title, "metadata": reference.metadata}
        return owned


async def describe_artifacts(reader: ReferenceReader, user_id: str, artifact_ids: Sequence[str]) -> dict[str, ArtifactInfo]:
    """Each of ``artifact_ids`` the user owns, as a figure or a table with its kind and title."""
    ids = list(dict.fromkeys(artifact_ids))
    table_ids = [i for i in ids if is_table_id(i)]
    chart_ids = [i for i in ids if not is_table_id(i)]
    charts = await reader.charts(user_id, chart_ids) if chart_ids else {}
    tables = await reader.tables(user_id, table_ids) if table_ids else {}
    return describe(ids, charts, tables)


# Numbers.

_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sept?\.?|Oct\.?|Nov\.?|Dec\.?)"
)
_DAY = r"(?:3[01]|[12][0-9]|0?[1-9])(?:st|nd|rd|th)?"
_YEAR = r"(?:19[0-9]{2}|20[0-9]{2}|2100)"
_DASH = r"\s*[-–]\s*"
# Not inside a longer word or number.
_START = r"(?<![\w.,:/])"
_END = r"(?![\w]|[.,:/][0-9])"

_ALLOWED_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 2024-06-01, optionally with a time and offset.
    re.compile(
        _START + r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"
        r"(?:T(?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9])?(?:Z|[+-][0-9]{2}:?[0-9]{2})?)?" + _END,
        re.ASCII,
    ),
    # June 1, June 1-3, June 6 to 8, June 1, 2024, and lists such as June 6, 7 and 8 that end a clause, so a
    # count just after a date, as in "June 6, 12 monitors", is not read as part of it.
    re.compile(
        r"\b" + _MONTH + r"\s+" + _DAY + r"(?:" + _DASH + _DAY + r")?"
        + r"(?:(?:,\s*(?:and\s+)?|\s+and\s+|\s+through\s+|\s+to\s+)" + _DAY + r"(?![0-9])"
        + r"(?:(?:,\s*(?:and\s+)?|\s+and\s+)" + _DAY + r"(?![0-9]))*"
        + r"(?=(?:,?\s+" + _YEAR + r")?\s*(?:[,.;:!?)]|$)))?"
        + r"(?:,?\s+" + _YEAR + r")?" + _END
    ),
    # 1 June, 1-3 June 2024.
    re.compile(_START + _DAY + r"(?:" + _DASH + _DAY + r")?\s+" + _MONTH + r"(?:,?\s+" + _YEAR + r")?" + _END),
    # 14:00, 9:30.
    re.compile(_START + r"(?:[01]?[0-9]|2[0-3]):[0-5][0-9]" + _END, re.ASCII),
    re.compile(
        "|".join(_START + re.escape(name) + _END for name in sorted(ALLOWED_NUMERIC_NAMES, key=len, reverse=True)),
        re.IGNORECASE,
    ),
    # 2024, and decades such as 1990s.
    re.compile(_START + _YEAR + r"(?:'?s)?" + _END, re.ASCII),
)


# Unit spellings a writer may give a standard's level in.
_UNIT_SPELLINGS: dict[str, tuple[str, ...]] = {
    "ug/m3": ("ug/m3", "ug/m³", "µg/m3", "µg/m³", "μg/m3", "μg/m³", "micrograms per cubic meter"),
    "ppm": ("ppm", "parts per million"),
    "ppb": ("ppb", "parts per billion"),
}
_PER_PPM = {"ppm": 1.0, "ppb": 1000.0}
# Words that say a level is a standard's, looked for within ``_STANDARD_WINDOW`` characters of it.
_STANDARD_WORDS = re.compile(r"\b(?:standards?|NAAQS)\b", re.IGNORECASE)
_STANDARD_WINDOW = 40


def _spelled(value: float) -> set[str]:
    """``value`` as a writer may type it: 35, 35.0, 0.07, 0.070."""
    return {text for text in (f"{value:g}", *(f"{value:.{d}f}" for d in range(1, 4))) if float(text) == value}


@lru_cache(maxsize=1)
def _standard_numbers() -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    """A NAAQS level with its unit (ppm levels also in ppb, and back); a level alone just after a
    word such as standard; and the numbers of the standards' forms: their percentiles and years."""
    levels: set[str] = set()
    bare: set[str] = set()
    forms: set[str] = set()
    for pollutant in load_standards().values():
        for standard in pollutant.naaqs:
            units = {standard.unit: standard.level}
            if standard.unit in _PER_PPM:
                for other, factor in _PER_PPM.items():
                    units[other] = round(standard.level / _PER_PPM[standard.unit] * factor, 6)
            for unit, value in units.items():
                spellings = "|".join(re.escape(u) for u in _UNIT_SPELLINGS.get(unit, (unit,)))
                levels.update(f"{re.escape(number)}\\s*(?:{spellings})" for number in _spelled(value))
                bare.update(re.escape(number) for number in _spelled(value))
            for match in re.finditer(r"([0-9]+)(?:st|nd|rd|th) percentile", standard.form):
                forms.add(match.group(1) + r"(?:st|nd|rd|th)[\s-]+percentile")
            for match in re.finditer(r"([0-9]+) years?", standard.form):
                forms.add(match.group(1) + r"(?:\s+years?|-year)")
    level = re.compile(_START + "(?:" + "|".join(sorted(levels, key=len, reverse=True)) + ")" + _END, re.IGNORECASE)
    form = re.compile(_START + "(?:" + "|".join(sorted(forms)) + ")" + _END, re.IGNORECASE)
    # "the standard of 35", "the NAAQS is 0.070": the number alone, in group 1.
    after = re.compile(
        _STANDARD_WORDS.pattern + r"\s+(?:of|is)\s+("
        + "|".join(sorted(bare, key=len, reverse=True)) + ")" + _END,
        re.IGNORECASE,
    )
    return level, form, after


def _blank(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


def _mask_standards(text: str) -> str:
    """``text`` with a standard's level blanked where words near it say it is a standard's, and the
    numbers of the standards' forms blanked."""
    level, form, after = _standard_numbers()
    for match in level.finditer(text):
        near = text[max(0, match.start() - _STANDARD_WINDOW):match.end() + _STANDARD_WINDOW]
        if _STANDARD_WORDS.search(near):
            text = _blank(text, match.start(), match.end())
    for match in form.finditer(text):
        text = _blank(text, match.start(), match.end())
    for match in after.finditer(text):
        text = _blank(text, match.start(1), match.end(1))
    return text


def _has_digit(text: str) -> bool:
    # isnumeric also catches superscripts, subscripts, fractions and full-width digits.
    return any(ch.isnumeric() for ch in text)


def _typed_number_spans(text: str) -> list[tuple[str, int, int]]:
    """Each typed number in ``text`` as the whole word around its digit, with where that word starts and
    how long it is."""
    if not _has_digit(text):
        return []
    masked = _mask_standards(text)
    for pattern in _ALLOWED_PATTERNS:
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)
    found: list[tuple[str, int, int]] = []
    for match in re.finditer(r"\S+", text):
        if _has_digit(masked[match.start():match.end()]):
            word = match.group(0)
            found.append((word.strip("()[]{}\"'“”‘’.,;:!?") or word, match.start(), len(word)))
    return found


def typed_numbers(text: str) -> list[str]:
    """The tokens of ``text`` holding a digit that is not part of an allowed date, year, time, name
    or standard's number, each quoted as the whole word around the digit, as the writer typed it."""
    return [token for token, _, _ in _typed_number_spans(text)]


# Counts from two up written as words; "one" is left to ordinary phrasing.
_NUMBER_WORDS = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
    r"|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
    r"|hundreds?|thousands?|millions?|billions?|dozens?)\b",
    re.IGNORECASE,
)


def number_words(text: str) -> list[str]:
    """The counts from two up that ``text`` writes as words, as written."""
    return [match.group(0) for match in _NUMBER_WORDS.finditer(text)]


# How many words after a reference are looked at for its unit typed again.
_UNIT_WINDOW = 3


def _unit_key(word: str) -> str:
    """A unit or word compared loosely: case, micro signs, superscripts 2 and 3 and a plural s ignored."""
    key = word.lower().replace("µ", "u").replace("μ", "u").replace("³", "3").replace("²", "2").strip("()[]{}\"'“”‘’.,;:!?")
    return key[:-1] if len(key) > 1 and key.endswith("s") else key


def repeats_unit(unit: str, following: str) -> bool:
    """Whether ``following``, the text just after a reference, types its ``unit`` again in its first words."""
    wanted = _unit_key(unit)
    return bool(wanted) and any(_unit_key(word) == wanted for word in following.split()[:_UNIT_WINDOW])


def _without_unit(unit: str, following: str) -> str | None:
    """``following`` with ``unit`` taken off its first words, or None when it does not start with it."""
    wanted = [_unit_key(word) for word in unit.split()]
    if not wanted:
        return None
    typed = re.match(r"(\s*)(" + r"\s+".join([r"\S+"] * len(wanted)) + r")", following)
    if typed is None or [_unit_key(word) for word in typed.group(2).split()] != wanted:
        return None
    # Punctuation the last word carries stays, as in "monitors, more".
    words = typed.group(2)
    trailing = words[len(words.rstrip(",.;:!?)")):]
    rest = trailing + following[typed.end():]
    if not rest.strip():
        return ""
    return rest if trailing else typed.group(1) + rest.lstrip()


async def drop_repeated_units(
    body: SectionBody, *, user_id: str, run_ids: Sequence[str], reader: ReferenceReader,
) -> SectionBody:
    """A model's ``body`` with a unit typed again just after a finding reference taken out, as in
    "{monitors} monitors spread across", where the reference already prints its unit. A person's edited
    paragraphs are left as they are."""
    declared = list(dict.fromkeys(run_ids))
    results = await reader.results(user_id, declared) if declared else {}
    units: dict[tuple[str, str], str] = {}
    seen: set[tuple[str, str]] = set()
    for run_id, result in results.items():
        for finding in result.findings:
            key = (run_id, finding.name)
            if key in seen:
                units.pop(key, None)
            elif shown := shown_unit(finding.value, finding.unit):
                units[key] = shown
            seen.add(key)
    if not units:
        return body

    def inlines(content: tuple[Inline, ...]) -> tuple[Inline, ...]:
        kept: list[Inline] = []
        unit: str | None = None
        for node in content:
            if unit is not None and isinstance(node, Text):
                rest = _without_unit(unit, node.text)
                if rest == "":
                    unit = None
                    continue
                if rest is not None:
                    node = node.model_copy(update={"text": rest})
            unit = units.get((node.attrs.run_id, node.attrs.name)) if isinstance(node, FindingRef) else None
            kept.append(node)
        return tuple(kept)

    return _map_inlines(body, inlines)


def _map_inlines(
    body: SectionBody, change: Callable[[tuple[Inline, ...]], tuple[Inline, ...]], *, edited: bool = False,
) -> SectionBody:
    """``body`` with ``change`` applied to the inline content of each heading and paragraph, list items' included;
    a person's edited paragraphs only with ``edited``."""

    def container(block: Paragraph | Heading) -> Paragraph | Heading:
        if isinstance(block, Paragraph) and block.attrs.edited and not edited:
            return block
        return block.model_copy(update={"content": change(block.content)})

    def paragraphs(block: Block) -> Block:
        if isinstance(block, Paragraph | Heading):
            return container(block)
        if isinstance(block, BulletList | OrderedList):
            items = tuple(
                item.model_copy(update={"content": tuple(
                    p for p in (container(paragraph) for paragraph in item.content) if isinstance(p, Paragraph)
                )})
                for item in block.content
            )
            return block.model_copy(update={"content": items})
        return block

    return body.model_copy(update={"content": tuple(paragraphs(block) for block in body.content)})


# Typed numbers flagged rather than refused.

UNVERIFIED: Mark = "unverified"


def is_unverified(node: Text) -> bool:
    return any(mark.type == UNVERIFIED for mark in node.marks)


def _without_flag(node: Text) -> Text:
    return node.model_copy(update={"marks": tuple(m for m in node.marks if m.type != UNVERIFIED)})


def strip_flags(body: SectionBody, *, edited: bool = False) -> SectionBody:
    """``body`` without any "unverified" mark, so only ``flag_typed_numbers`` sets one; a person's edited
    paragraphs keep theirs unless ``edited``."""
    return _map_inlines(body, lambda content: tuple(
        _without_flag(node) if isinstance(node, Text) and is_unverified(node) else node for node in content
    ), edited=edited)


def _flag_spans(text: str) -> list[tuple[int, int]]:
    """Where ``text`` types a number or writes a count from two up as a word, merged and in order."""
    spans: list[tuple[int, int]] = []
    for token, at, length in _typed_number_spans(text):
        start = at + max(text[at:at + length].find(token), 0)
        spans.append((start, start + len(token)))
    spans.extend((match.start(), match.end()) for match in _NUMBER_WORDS.finditer(text))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _flag_run(nodes: list[Text]) -> list[Inline]:
    """Adjacent text nodes split so each typed number or count word, found in their joined text, is marked."""
    text = "".join(node.text for node in nodes)
    spans = _flag_spans(text)
    if not spans:
        return list(nodes)
    flagged: list[Inline] = []
    end_of = 0
    for node in nodes:
        start, end = end_of, end_of + len(node.text)
        end_of = end
        cuts = sorted({start, end} | {edge for span in spans for edge in span if start < edge < end})
        for left, right in pairwise(cuts):
            inside = any(s <= left and right <= e for s, e in spans)
            marks = node.marks + ((MarkNode(type=UNVERIFIED),) if inside else ())
            flagged.append(Text(text=text[left:right], marks=marks))
    return flagged


def flag_typed_numbers(body: SectionBody, *, edited: bool = False) -> SectionBody:
    """``body`` with each typed number and each count from two up written as a word marked "unverified", in
    place of refusing them. A person's edited paragraphs are left as they are unless ``edited``."""

    def change(content: tuple[Inline, ...]) -> tuple[Inline, ...]:
        out: list[Inline] = []
        run: list[Text] = []
        for node in content:
            if isinstance(node, Text):
                run.append(node)
                continue
            out.extend(_flag_run(run))
            run = []
            out.append(node)
        out.extend(_flag_run(run))
        return tuple(out)

    return _map_inlines(body, change, edited=edited)


def _joined(content: tuple[Inline, ...]) -> tuple[Inline, ...]:
    """``content`` with neighbouring text of the same marks as one text."""
    out: list[Inline] = []
    for node in content:
        last = out[-1] if out else None
        if isinstance(node, Text) and isinstance(last, Text) and last.marks == node.marks:
            out[-1] = last.model_copy(update={"text": last.text + node.text})
        else:
            out.append(node)
    return tuple(out)


def _paragraphs(body: SectionBody) -> Iterator[Paragraph]:
    for _, container in _containers(body):
        if isinstance(container, Paragraph):
            yield container


def mark_edited(body: SectionBody, current: SectionBody | None) -> SectionBody:
    """A person's ``body``, without "unverified" marks and its neighbouring text joined, with each paragraph
    not in ``current`` marked edited; one that is keeps the edited mark it has there."""
    body = _map_inlines(strip_flags(body, edited=True), _joined, edited=True)
    before: dict[str, bool] = {}
    if current is not None:
        for kept in _paragraphs(_map_inlines(strip_flags(current, edited=True), _joined, edited=True)):
            before[_content_key(kept)] = before.get(_content_key(kept), False) or kept.attrs.edited

    def paragraph(block: Paragraph) -> Paragraph:
        edited = before.get(_content_key(block), True)
        return block.model_copy(update={"attrs": ParagraphAttrs(edited=edited)})

    def visit(block: Block) -> Block:
        if isinstance(block, Paragraph):
            return paragraph(block)
        if isinstance(block, BulletList | OrderedList):
            return block.model_copy(update={"content": tuple(
                item.model_copy(update={"content": tuple(paragraph(p) for p in item.content)}) for item in block.content
            )})
        return block

    return body.model_copy(update={"content": tuple(visit(block) for block in body.content)})


def _plain_key(paragraph: Paragraph) -> str:
    """The paragraph's words and references with every mark dropped, as a writer reads it back."""
    bare = tuple(node.model_copy(update={"marks": ()}) if isinstance(node, Text) else node for node in paragraph.content)
    return json.dumps([node.model_dump(mode="json") for node in _joined(bare)], sort_keys=True)


def keep_persons_paragraphs(body: SectionBody, current: SectionBody | None) -> SectionBody:
    """A model's ``body`` with each paragraph that repeats one of a person's in ``current`` word for word replaced
    by that paragraph as stored, edited mark, bold, italic and unverified marks included. A writer reads the
    current text without marks, so this is how a paragraph it kept stays the person's."""
    if current is None:
        return body
    theirs = {_plain_key(p): p for p in _paragraphs(current) if p.attrs.edited}
    if not theirs:
        return body

    def paragraph(block: Paragraph) -> Paragraph:
        return theirs.get(_plain_key(block), block)

    def visit(block: Block) -> Block:
        if isinstance(block, Paragraph):
            return paragraph(block)
        if isinstance(block, BulletList | OrderedList):
            return block.model_copy(update={"content": tuple(
                item.model_copy(update={"content": tuple(paragraph(p) for p in item.content)}) for item in block.content
            )})
        return block

    return body.model_copy(update={"content": tuple(visit(block) for block in body.content)})


def _content_key(paragraph: Paragraph) -> str:
    """The paragraph's content as text, marks in name order, since an editor may give them in any order."""
    nodes = []
    for node in paragraph.content:
        dumped = node.model_dump(mode="json")
        if isinstance(node, Text):
            dumped["marks"] = sorted(mark.type for mark in node.marks)
        nodes.append(dumped)
    return json.dumps(nodes, sort_keys=True)


def flagged_numbers(body: SectionBody) -> int:
    """How many stretches of ``body``'s text are marked "unverified"."""
    count = 0
    for _, container in _containers(body):
        before = False
        for node in container.content:
            now = isinstance(node, Text) and is_unverified(node)
            if now and not before:
                count += 1
            before = now
    return count


# Walking the body.

Container = Paragraph | Heading


def _containers(body: SectionBody) -> Iterator[tuple[str, Container]]:
    """Each paragraph and heading with its path, list items' paragraphs included."""
    for i, block in enumerate(body.content):
        path = f"/content/{i}"
        if isinstance(block, Paragraph | Heading):
            yield path, block
        elif isinstance(block, BulletList | OrderedList):
            for j, item in enumerate(block.content):
                for k, paragraph in enumerate(item.content):
                    yield f"{path}/content/{j}/content/{k}", paragraph


def _text_runs(container: Container) -> Iterator[str]:
    """The text of adjacent text nodes joined, so marks cannot split a number across nodes."""
    run: list[str] = []
    for node in container.content:
        if isinstance(node, Text):
            # Text code marked unverified was let through on purpose.
            run.append(" " * len(node.text) if is_unverified(node) else node.text)
        else:
            if run:
                yield "".join(run)
            run = []
    if run:
        yield "".join(run)


def _is_empty(body: SectionBody) -> bool:
    return all(isinstance(block, Paragraph) and not block.content for block in body.content)


# The checks.

def _status_failure(run_id: str, result: Result, section: Section) -> CheckFailure | None:
    if result.status != "done":
        return CheckFailure("mode", f"Run {run_id} ended {result.status}; only a finished run's result can be referred to.")
    if _MODE_RANK[result.mode.kind] < _MODE_RANK[section.min_mode]:
        return CheckFailure(
            "mode",
            f"Run {run_id} is {result.mode.kind}; this section accepts only {section.min_mode} results or better.",
        )
    return None


async def check_revision(
    body: SectionBody,
    *,
    user_id: str,
    author_kind: AuthorKind,
    run_ids: Sequence[str],
    section: Section,
    document_keys: Collection[str],
    reader: ReferenceReader,
    current: SectionBody | None = None,
) -> list[CheckFailure]:
    """Every failure of ``body`` as a revision of ``section``; empty when it passes.

    ``current`` is the body of the section's current revision, if it has one.
    """
    failures: list[CheckFailure] = []
    declared = list(dict.fromkeys(run_ids))
    results = dict(await reader.results(user_id, declared)) if declared else {}

    if _is_empty(body):
        failures.append(CheckFailure("shape", "The section body is empty."))

    for run_id in declared:
        if run_id not in results:
            failures.append(CheckFailure("ownership", f"Run {run_id} has no result you can read."))

    # Results a reference points to, checked for status and mode once each.
    referenced: dict[str, str] = {}

    def refer(run_id: str, path: str) -> None:
        referenced.setdefault(run_id, path)

    for path, container in _containers(body):
        for n, node in enumerate(container.content):
            node_path = f"{path}/content/{n}"
            if isinstance(node, FindingRef):
                failures.extend(_check_finding(node, node_path, declared, results, refer))
                if author_kind in MODEL_AUTHORS:
                    failures.extend(_check_unit_after(container, n, node, node_path, results))
            elif isinstance(node, SectionRef) and node.attrs.key not in document_keys:
                failures.append(
                    CheckFailure("references", f"The document has no section {node.attrs.key!r}.", node_path)
                )

    # Which of the revision's results list each chart or table, in run order.
    made_by: dict[str, list[str]] = {}
    for run_id, result in results.items():
        for artifact_id in result.charts:
            made_by.setdefault(artifact_id, []).append(run_id)

    def pick(artifact_id: str, path: str) -> None:
        runs = made_by[artifact_id]
        good = [r for r in runs if _status_failure(r, results[r], section) is None]
        for run_id in good[:1] or runs:
            refer(run_id, path)

    chart_paths: dict[str, str] = {}
    table_paths: dict[str, str] = {}
    # Tables named in a figure, which must be map tables.
    figure_tables: dict[str, str] = {}
    for i, block in enumerate(body.content):
        path = f"/content/{i}"
        if isinstance(block, FigureRef):
            for chart_id in block.attrs.charts:
                if chart_id not in made_by:
                    noun = "Table" if is_table_id(chart_id) else "Chart"
                    failures.append(CheckFailure("references", f"{noun} {chart_id} was not made by this revision's runs.", path))
                elif is_table_id(chart_id):
                    pick(chart_id, path)
                    figure_tables.setdefault(chart_id, path)
                else:
                    pick(chart_id, path)
                    chart_paths.setdefault(chart_id, path)
        elif isinstance(block, TableRef):
            table_id = block.attrs.table
            if not is_table_id(table_id):
                failures.append(CheckFailure("references", f"{table_id} is not a table.", path))
            elif table_id not in made_by:
                failures.append(CheckFailure("references", f"Table {table_id} was not made by this revision's runs.", path))
            else:
                pick(table_id, path)
                table_paths.setdefault(table_id, path)
        elif isinstance(block, ExternalFigure) and author_kind in MODEL_AUTHORS:
            failures.append(CheckFailure("references", "An external figure can only be added by a person.", path))

    if chart_paths:
        owned = set(await reader.charts(user_id, list(chart_paths)))
        failures.extend(
            CheckFailure("ownership", f"Chart {chart_id} cannot be read.", path)
            for chart_id, path in chart_paths.items() if chart_id not in owned
        )
    if table_paths or figure_tables:
        tables = await reader.tables(user_id, list(dict.fromkeys([*table_paths, *figure_tables])))
        failures.extend(
            CheckFailure("ownership", f"Table {table_id} cannot be read.", path)
            for table_id, path in table_paths.items() if table_id not in tables
        )
        for table_id, path in figure_tables.items():
            if table_id not in tables:
                failures.append(CheckFailure("ownership", f"Table {table_id} cannot be read.", path))
            elif not is_map_table(tables[table_id].get("metadata")):
                failures.append(CheckFailure(
                    "references", f"{table_id} is a table, not a map; a figure refers to charts and map tables.", path,
                ))

    for run_id, path in referenced.items():
        failure = _status_failure(run_id, results[run_id], section)
        if failure is not None:
            failures.append(CheckFailure(failure.check, failure.message, path))

    if author_kind in MODEL_AUTHORS:
        failures.extend(_check_model_text(body, current))
    return failures


def _check_finding(
    node: FindingRef, path: str, declared: list[str], results: Mapping[str, Result],
    refer: Callable[[str, str], None],
) -> list[CheckFailure]:
    run_id, name = node.attrs.run_id, node.attrs.name
    if run_id not in declared:
        return [CheckFailure("references", f"Finding {name!r} is from run {run_id}, which this revision does not name.", path)]
    result = results.get(run_id)
    if result is None:
        # Reported once for the run, as ownership.
        return []
    matches = sum(1 for finding in result.findings if finding.name == name)
    if matches == 0:
        return [CheckFailure("references", f"Run {run_id} has no finding named {name!r}.", path)]
    if matches > 1:
        return [CheckFailure("references", f"Run {run_id} has {matches} findings named {name!r}; a reference must pick out one.", path)]
    refer(run_id, path)
    return []


def _check_unit_after(
    container: Container, n: int, node: FindingRef, path: str, results: Mapping[str, Result],
) -> list[CheckFailure]:
    result = results.get(node.attrs.run_id)
    found = [f for f in result.findings if f.name == node.attrs.name] if result is not None else []
    unit = shown_unit(found[0].value, found[0].unit) if len(found) == 1 else ""
    if not unit:
        return []
    following: list[str] = []
    for later in container.content[n + 1:]:
        if not isinstance(later, Text):
            break
        following.append(later.text)
    if not repeats_unit(unit, "".join(following)):
        return []
    after = "".join(following)
    return [CheckFailure(
        "references",
        f"Finding {node.attrs.name!r} prints with its unit, {unit!r}; the words after it, "
        f"{_around(after, 0, min(len(after), _CONTEXT_CHARS))}, repeat the unit.",
        path,
    )]


# How many characters either side of a refused word are quoted with it.
_CONTEXT_CHARS = 30


def _around(text: str, at: int, length: int) -> str:
    """The words around ``text[at:at + length]``, quoted, so a writer can find what was refused."""
    if at < 0:
        return '"' + " ".join(text.split())[: 2 * _CONTEXT_CHARS] + '"'
    left, right = max(0, at - _CONTEXT_CHARS), min(len(text), at + length + _CONTEXT_CHARS)
    # Whole words only: drop a word the cut falls inside.
    if left > 0 and not text[left - 1].isspace():
        space = next((i for i in range(left, at) if text[i].isspace()), -1)
        left = space + 1 if space >= 0 else left
    if right < len(text) and not text[right].isspace():
        space = next((i for i in range(right - 1, at + length - 1, -1) if text[i].isspace()), -1)
        right = space if space >= 0 else right
    snippet = " ".join(text[left:right].split())
    return '"' + ("…" if left > 0 else "") + snippet + ("…" if right < len(text) else "") + '"'


# A sentence's last mark, then any closing quotes or brackets.
_SENTENCE_END = re.compile(r"[.!?:…][\"'”’)\]]*\s*$")
UNFINISHED = "The paragraph does not end with a full stop; finish its last sentence, with a full stop after any finding."


def ends_sentence(paragraph: Paragraph) -> bool:
    """Whether ``paragraph`` ends on a sentence's last mark; one ending on a reference does not."""
    if not paragraph.content:
        return True
    last = paragraph.content[-1]
    return isinstance(last, Text) and bool(_SENTENCE_END.search(last.text))


def _paragraph_key(paragraph: Paragraph) -> str:
    return paragraph.model_dump_json()


def _check_model_text(body: SectionBody, current: SectionBody | None) -> list[CheckFailure]:
    """A model's text: edited paragraphs it did not carry through, numbers it typed, and paragraphs it
    left unfinished. Only top-level paragraphs must end a sentence; list items may be fragments."""
    failures: list[CheckFailure] = []
    # A person's paragraphs in the current revision, which a model may carry through unchanged.
    carried = {
        _paragraph_key(container)
        for _, container in (_containers(current) if current is not None else ())
        if isinstance(container, Paragraph) and container.attrs.edited
    }

    def check(text: str, path: str) -> None:
        for token, at, length in _typed_number_spans(text):
            failures.append(CheckFailure(
                "numbers",
                f"{token!r}, in {_around(text, at, length)}, is a number typed as text; "
                "a value must be a finding reference.",
                path,
            ))
        failures.extend(
            CheckFailure(
                "numbers",
                f"{match.group(0)!r}, in {_around(text, match.start(), len(match.group(0)))}, is a count written "
                "as a word; a count must be a finding reference.",
                path,
            )
            for match in _NUMBER_WORDS.finditer(text)
        )

    for path, container in _containers(body):
        if isinstance(container, Paragraph) and container.attrs.edited:
            if _paragraph_key(container) in carried:
                continue
            failures.append(CheckFailure(
                "shape", "Only a person can mark a paragraph as edited; this one is not in the section's current text.", path,
            ))
        for text in _text_runs(container):
            check(text, path)
    for i, block in enumerate(body.content):
        if isinstance(block, Paragraph):
            if block.attrs.edited and _paragraph_key(block) in carried:
                continue
            if not ends_sentence(block):
                failures.append(CheckFailure("shape", UNFINISHED, f"/content/{i}"))
        # Captions and gaps are model-written sentences too.
        elif isinstance(block, FigureRef | TableRef) and block.attrs.caption is not None:
            check(block.attrs.caption, f"/content/{i}")
        elif isinstance(block, GapNode):
            check(block.attrs.missing, f"/content/{i}")
            check(block.attrs.reason, f"/content/{i}")
    return failures
