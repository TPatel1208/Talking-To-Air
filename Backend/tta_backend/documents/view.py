"""A document as the app shows it: its sections' blocks as JSON, each figure drawn when the page asks for it.

``document_view`` gives every section in order, numbered as the Word export
numbers them (a section the Word file leaves out has no number and says so),
with its blocks: headings, paragraphs and lists whose findings
are their printed values (each naming the run and finding it came from),
figures with their captions and panels but no pictures, report tables in full,
gaps and notices. Wordings and captions are the Word export's (``resolve``). A
table with no rows, which the Word file leaves out, is a muted line here and is
not numbered. A wide table's daily values are under ``appendix``, after the
sections, in the parts the Word file prints.

Each section also carries its comments and its pending suggestions, a
suggestion's blocks shown as the section's would be, its figures and tables
numbered from where the section's own start; a wide table's daily values follow
it in the suggestion's blocks. The document carries its latest consistency
review (``review_view``) and its pending structural changes (``change_view``),
a proposed new section shown as a suggestion would be.

``methods_view`` gives the references and the methods appendix. A figure's or
table's ``entry`` is its line in the lists of figures and tables.

``contents_view`` gives the contents with the pages of the Word file, which it
builds and lays out to find them.

``edit_view`` gives one section's stored text for the editor, with what each
part a person cannot type shows: findings, section references, figures,
tables and gaps.

``figure_view`` draws one figure's panels, and the key its maps share, at
VIEW_DPI, as the page reaches it, through a FigureCache so a figure seen again
is not drawn again; a figure of a suggestion is asked for by the suggestion's
id.
"""
from __future__ import annotations

import base64
import threading
from collections import OrderedDict
from collections.abc import Collection, Iterable, Iterator, Mapping, MutableMapping, Sequence
from typing import Any

from tta_backend.documents.checks import flagged_numbers
from tta_backend.documents.methods import MethodsReader, document_methods, printed_uses
from tta_backend.documents.methods_text import REFERENCES_TITLE, Part, methods_appendix
from tta_backend.documents.model import (
    ACTIVE_REVIEW,
    ACTIVE_REWRITE,
    Comment,
    Document,
    DocumentChange,
    ReviewJob,
    Revision,
    RewriteJob,
    Section,
)
from tta_backend.documents.nodes import (
    BulletList,
    ExternalFigure,
    FigureRef,
    FindingRef,
    GapNode,
    Heading,
    OrderedList,
    Paragraph,
    SectionBody,
    SectionRef,
    TableRef,
    Text,
    figure_refs,
    inline_nodes,
    table_refs,
)
from tta_backend.documents.page_numbers import PageNumbers
from tta_backend.documents.print_figures import Frame, print_png
from tta_backend.documents.render_docx import Entry, document_front
from tta_backend.documents.report_tables import ReportTable
from tta_backend.documents.resolve import (
    APPENDIX_LETTER,
    APPENDIX_TITLE,
    EXTERNAL_FIGURE_PLACEHOLDER,
    LEFT_OUT_NOTE,
    NOT_WRITTEN,
    UNVERIFIED_NOTE,
    Lineage,
    Panel,
    RenderReader,
    Resolved,
    ResolvedTable,
    appendix_captions,
    appendix_entry,
    bodies,
    draw_figure_plan,
    empty_note,
    figure_caption,
    figure_entry,
    figure_sources,
    has_daily,
    is_empty,
    letter,
    plan_figure,
    prints,
    resolve,
    section_numbers,
    table_caption,
    table_entry,
    unavailable,
    undrawn,
    with_period,
    word_sections,
)

# Screen resolution: half the print's, so a full-width figure is about 975 pixels wide.
VIEW_DPI = 150
# How many bytes of drawn figures the cache keeps, least recently used dropped first.
FIGURE_CACHE_BYTES = 64 * 1024 * 1024

WITHOUT_DOI = (
    "NASA's catalogue could not be read just now, so these references have no DOI: {names}. "
    "Refresh the document to add them."
)

Json = dict[str, Any]


class FigureCache:
    """Drawn panels by (user, artifact, width, extent), kept within a byte budget; safe across threads."""

    def __init__(self, max_bytes: int = FIGURE_CACHE_BYTES) -> None:
        self._max_bytes = max_bytes
        self._bytes = 0
        self._entries: OrderedDict[tuple[Any, ...], bytes | None] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[Any, ...]) -> tuple[bool, bytes | None]:
        with self._lock:
            if key not in self._entries:
                return False, None
            self._entries.move_to_end(key)
            return True, self._entries[key]

    def put(self, key: tuple[Any, ...], png: bytes | None) -> None:
        size = len(png) if png is not None else 0
        if size > self._max_bytes:
            return
        with self._lock:
            old = self._entries.pop(key, None)
            self._bytes -= len(old) if old is not None else 0
            self._entries[key] = png
            self._bytes += size
            while self._bytes > self._max_bytes:
                _, dropped = self._entries.popitem(last=False)
                self._bytes -= len(dropped) if dropped is not None else 0

    def for_user(self, user_id: str) -> MutableMapping[tuple[str, float, Frame], bytes | None]:
        """The cache as draw_panels reads and fills it, for one user's figures."""
        return _UserCache(self, user_id)


class StaleFigure(Exception):
    """The figure was asked for from a version of the section that is no longer its current one."""


class _UserCache(MutableMapping[tuple[str, float, Frame], bytes | None]):
    def __init__(self, cache: FigureCache, user_id: str) -> None:
        self._cache = cache
        self._user_id = user_id

    def __contains__(self, key: object) -> bool:
        return isinstance(key, tuple) and self._cache.get((self._user_id, VIEW_DPI, *key))[0]

    def __getitem__(self, key: tuple[str, float, Frame]) -> bytes | None:
        found, png = self._cache.get((self._user_id, VIEW_DPI, *key))
        if not found:
            raise KeyError(key)
        return png

    def __setitem__(self, key: tuple[str, float, Frame], png: bytes | None) -> None:
        self._cache.put((self._user_id, VIEW_DPI, *key), png)

    def __delitem__(self, key: tuple[str, float, Frame]) -> None:
        raise NotImplementedError

    def __iter__(self) -> Iterator[tuple[str, float, Frame]]:
        return iter(())

    def __len__(self) -> int:
        return 0


def _shown(sections: Sequence[Section]) -> list[Section]:
    return [s for s in sections if s.status != "excluded"]


class _Blocks:
    """Each section's blocks as JSON, figures and tables numbered through the document as the export numbers them."""

    def __init__(
        self, resolved: Resolved, numbers: Mapping[str, int], *, before: tuple[int, int, int] = (0, 0, 0),
        inline_appendix: bool = False,
    ) -> None:
        self.resolved = resolved
        self.numbers = numbers
        # How many figures, numbered tables and appendix tables the document has before the first of these.
        self.figures_before, self.tables_before, self.appendix_before = before
        # Daily values right after their table, as a suggestion shows them, rather than in ``appendix``.
        self.inline_appendix = inline_appendix
        self.figures = 0
        # Tables numbered so far, and tables of the bodies met so far, numbered or not.
        self.tables = 0
        self.table_refs = 0
        # Each part of the daily values of the tables met so far, as table blocks.
        self.appendix: list[Json] = []
        self.appendix_tables = 0

    def inlines(self, nodes: Iterable[Text | FindingRef | SectionRef]) -> list[Json]:
        out: list[Json] = []
        for node in nodes:
            if isinstance(node, Text):
                marks = {m.type for m in node.marks}
                out.append({
                    "type": "text", "text": node.text,
                    "bold": "bold" in marks, "italic": "italic" in marks, "unverified": "unverified" in marks,
                })
            elif isinstance(node, FindingRef):
                key = (node.attrs.run_id, node.attrs.name)
                shown = self.resolved.findings.get(key)
                if shown is None:
                    what = "ambiguous" if key in self.resolved.ambiguous else "missing"
                    shown = f"[{what} finding: {node.attrs.name}]"
                out.append({
                    "type": "finding", "text": shown, "found": self.resolved.findings.get(key) is not None,
                    "run_id": node.attrs.run_id, "name": node.attrs.name,
                })
            else:
                number = self.numbers.get(node.attrs.key)
                out.append({
                    "type": "section_ref", "key": node.attrs.key, "found": number is not None,
                    "text": f"Section {number}" if number is not None else f"[missing section: {node.attrs.key}]",
                })
        return out

    def body(self, body: SectionBody) -> list[Json]:
        blocks: list[Json] = []
        in_section = 0
        for block in body.content:
            if isinstance(block, Heading):
                blocks.append({"type": "heading", "level": block.attrs.level, "content": self.inlines(block.content)})
            elif isinstance(block, Paragraph):
                blocks.append({"type": "paragraph", "content": self.inlines(block.content)})
            elif isinstance(block, BulletList | OrderedList):
                blocks.append({
                    "type": "list", "ordered": isinstance(block, OrderedList),
                    "items": [[self.inlines(p.content) for p in item.content] for item in block.content],
                })
            elif isinstance(block, FigureRef):
                blocks.append(self.figure(block, in_section))
                in_section += 1
            elif isinstance(block, TableRef):
                blocks.extend(self.table(block))
            elif isinstance(block, ExternalFigure):
                blocks.append({"type": "notice", "text": EXTERNAL_FIGURE_PLACEHOLDER})
            elif isinstance(block, GapNode):
                blocks.append({
                    "type": "gap", "missing": with_period(block.attrs.missing), "reason": with_period(block.attrs.reason),
                })
        return blocks

    def figure(self, block: FigureRef, index: int) -> Json:
        figure = self.resolved.figures[self.figures]
        self.figures += 1
        number = self.figures_before + self.figures
        many = len(figure.panels) > 1
        return {
            "type": "figure",
            "number": number,
            "index": index,
            "caption": f"Figure {number}{figure_caption(figure, block.attrs.caption)}",
            "entry": f"Figure {number}{figure_entry(figure, block.attrs.caption)}",
            "panels": [_panel(panel, position, many) for position, panel in enumerate(figure.panels)],
        }

    def table(self, block: TableRef) -> list[Json]:
        """The table's block, a muted note when it has no rows; with ``inline_appendix``, its daily values after it."""
        shown = self.resolved.tables[self.table_refs]
        self.table_refs += 1
        if is_empty(shown):
            return [{"type": "note", "text": empty_note(shown)}]
        self.tables += 1
        number = self.tables_before + self.tables
        daily: list[Json] = []
        appendix_number: int | None = None
        if has_daily(shown):
            self.appendix_tables += 1
            appendix_number = self.appendix_before + self.appendix_tables
            daily = _daily_blocks(shown, number, appendix_number)
        found: Json = {
            "type": "table",
            "number": number,
            "label": f"Table {number}",
            "caption": f"Table {number}{table_caption(shown, block.attrs.caption, appendix_number)}",
            "entry": f"Table {number}{table_entry(shown, block.attrs.caption)}",
            "problem": None, "notice": shown.notice, "headers": [], "rows": [],
        }
        if shown.report is None:
            found["problem"] = f"Table not available: table {shown.table_id} was not found."
        else:
            found.update(_report(shown.report))
        if self.inline_appendix:
            return [found, *daily]
        self.appendix.extend(daily)
        return [found]


def _daily_blocks(shown: ResolvedTable, number: int, appendix_number: int) -> list[Json]:
    """The parts of a table's daily values as table blocks, captioned as the Word file captions them."""
    assert shown.report is not None and shown.report.daily is not None
    captions = appendix_captions(shown, number, appendix_number)
    return [
        {
            "type": "table", "number": None, "label": f"Table {APPENDIX_LETTER}{appendix_number}", "caption": caption,
            # The table is listed once, at its first part.
            "entry": appendix_entry(shown, number, appendix_number) if index == 0 else None,
            "problem": None, "notice": None, **_report(part),
        }
        for index, (caption, part) in enumerate(zip(captions, shown.report.daily.parts, strict=True))
    ]


def _panel(panel: Panel, index: int, many: bool) -> Json:
    title = panel.payload.get("title") if panel.payload is not None else None
    return {
        "label": f"({letter(index)})" if many else None,
        "artifact_id": panel.artifact_id,
        "title": str(title) if title else None,
        "problem": unavailable(panel),
    }


def _report(report: ReportTable) -> Json:
    return {
        "headers": list(report.headers),
        "rows": [[{"text": c.text, "emphasis": c.emphasis, "numeric": c.numeric} for c in row] for row in report.rows],
    }


def _comment(comment: Comment) -> Json:
    return {
        "id": comment.id,
        "body": comment.body,
        "quote": comment.quote,
        "category": comment.category,
        "status": comment.status,
        "author_kind": comment.author_kind,
        "resolved_by_revision": comment.resolved_by_revision,
        "created_at": comment.created_at.isoformat(),
    }


def rewrite_view(job: RewriteJob) -> Json:
    """A rewrite as the page shows it."""
    return {
        "id": job.id,
        "comment_id": job.comment_id,
        "status": job.status,
        "active": job.status in ACTIVE_REWRITE,
        "question": job.question,
        "reason": job.reason,
        "suggestion_id": job.suggestion_id,
        "runs": len(job.run_ids),
        "started_at": job.started_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
    }


def review_view(job: ReviewJob) -> Json:
    """A consistency review as the page shows it."""
    return {
        "id": job.id,
        "status": job.status,
        "active": job.status in ACTIVE_REVIEW,
        "reason": job.reason,
        "started_at": job.started_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
        "conflicts": [
            {
                "section_id": c.section_id,
                "other_section_id": c.other_section_id,
                "quote": c.quote,
                "other_quote": c.other_quote,
                "reason": c.reason,
                "comment_id": c.comment_id,
                "rewrite_id": c.rewrite_id,
                "note": c.note,
            }
            for c in job.conflicts
        ],
    }


async def _suggestion(
    suggestion: Revision, section: Section, numbers: Mapping[str, int], figures_before: int, tables_before: int,
    appendix_before: int, *, user_id: str, reader: RenderReader,
) -> Json:
    resolved = await resolve([suggestion.body], user_id=user_id, reader=reader)
    blocks = _Blocks(
        resolved, numbers, before=(figures_before, tables_before, appendix_before), inline_appendix=True,
    )
    return {
        "id": suggestion.id,
        "comment_id": suggestion.comment_id,
        "author_kind": suggestion.author_kind,
        "created_at": suggestion.created_at.isoformat(),
        # Written from an older text than the section's current one, so it can only be rejected.
        "stale": suggestion.base_version != section.version,
        "flagged": flagged_numbers(suggestion.body),
        "blocks": blocks.body(suggestion.body),
    }


def _section_json(
    section: Section, revision: Revision | None, section_blocks: list[Json], number: int | None, *,
    comments: list[Json], suggestions: list[Json], rewrite: Json | None,
) -> Json:
    flagged = flagged_numbers(revision.body) if revision is not None else 0
    return {
        "id": section.id,
        "key": section.key,
        # The version its figures are asked for at, so a figure is never drawn from a later text.
        "version": revision.version if revision is not None else None,
        "number": number,
        "title": section.title,
        "guidance": section.guidance,
        "written": revision is not None,
        "blocks": section_blocks,
        "notice": (
            NOT_WRITTEN if revision is None else UNVERIFIED_NOTE if flagged
            else None if prints(revision) else LEFT_OUT_NOTE
        ),
        "flagged": flagged,
        "comments": comments,
        "suggestions": suggestions,
        "rewrite": rewrite,
    }


def change_view(change: DocumentChange, sections: Sequence[Section]) -> Json:
    """A pending structural change as the page shows it, naming its sections by key and title; ``after_key`` None
    places a move or an add first."""
    by_id = {s.id: s for s in sections}
    section = by_id.get(change.section_id)
    anchor = by_id.get(change.after_section_id) if change.after_section_id is not None else None
    return {
        "id": change.id,
        "kind": change.kind,
        "section_key": section.key if section is not None else None,
        "section_title": section.title if section is not None else None,
        "after_key": anchor.key if anchor is not None else None,
        "after_title": anchor.title if anchor is not None else None,
        "title": change.title,
        "request": change.request,
        "created_at": change.created_at.isoformat(),
    }


async def _numbered_before(
    earlier: Sequence[SectionBody], *, user_id: str, reader: RenderReader,
) -> tuple[int, int, int]:
    """How many figures, numbered tables and appendix tables ``earlier`` holds, as ``_Blocks`` starts from them."""
    # Earlier tables are read to know which are numbered: one with no rows is not.
    before = await resolve(earlier, user_id=user_id, reader=reader) if any(table_refs(b) for b in earlier) else Resolved()
    return (
        sum(len(figure_refs(b)) for b in earlier),
        sum(not is_empty(t) for t in before.tables),
        sum(has_daily(t) and not is_empty(t) for t in before.tables),
    )


async def _proposed_section(
    section: Section, sections: Sequence[Section], revisions: Mapping[str, Revision], numbers: Mapping[str, int], *,
    user_id: str, reader: RenderReader,
) -> Json:
    """A hidden section a pending add would show, in a shown section's shape, unnumbered; its figures and tables
    are numbered from where the shown sections before it end, a wide table's daily values right after it."""
    revision = revisions.get(section.id)
    earlier = [revisions[s.id].body for s in _shown(sections) if s.position < section.position and s.id in revisions]
    section_blocks: list[Json] = []
    if revision is not None:
        resolved = await resolve([revision.body], user_id=user_id, reader=reader)
        blocks = _Blocks(
            resolved, numbers, before=await _numbered_before(earlier, user_id=user_id, reader=reader),
            inline_appendix=True,
        )
        section_blocks = blocks.body(revision.body)
    return _section_json(section, revision, section_blocks, None, comments=[], suggestions=[], rewrite=None)


async def document_view(
    document: Document, sections: Sequence[Section], revisions: Mapping[str, Revision], *,
    user_id: str, reader: RenderReader, comments: Sequence[Comment] = (), suggestions: Sequence[Revision] = (),
    rewrites: Sequence[RewriteJob] = (), review: ReviewJob | None = None, changes: Sequence[DocumentChange] = (),
) -> Json:
    """The document as the page shows it; figures carry no pictures, which figure_view draws. ``review`` is the
    document's latest consistency review, if any. ``changes`` are its pending structural changes, oldest first;
    an add carries the hidden section it would show as ``section``."""
    shown = _shown(sections)
    numbers = section_numbers(sections, revisions)
    resolved = await resolve(bodies(shown, revisions), user_id=user_id, reader=reader)
    blocks = _Blocks(resolved, numbers)
    # Each section's latest rewrite; rewrites come oldest first.
    latest = {job.section_id: job for job in rewrites}
    out: list[Json] = []
    for section in shown:
        revision = revisions.get(section.id)
        figures_before, tables_before, appendix_before = blocks.figures, blocks.tables, blocks.appendix_tables
        section_blocks = blocks.body(revision.body) if revision is not None else []
        pending = [
            await _suggestion(
                s, section, numbers, figures_before, tables_before, appendix_before, user_id=user_id, reader=reader,
            )
            for s in suggestions if s.section_id == section.id
        ]
        out.append(_section_json(
            section, revision, section_blocks, numbers.get(section.key),
            comments=[_comment(c) for c in comments if c.section_id == section.id], suggestions=pending,
            rewrite=rewrite_view(latest[section.id]) if section.id in latest else None,
        ))
    by_id = {s.id: s for s in sections}
    proposed: list[Json] = []
    for change in changes:
        entry = change_view(change, sections)
        hidden = by_id.get(change.section_id)
        if change.kind == "add" and hidden is not None:
            entry["section"] = await _proposed_section(
                hidden, sections, revisions, numbers, user_id=user_id, reader=reader,
            )
        proposed.append(entry)
    return {
        "id": document.id,
        "title": document.title,
        "updated_at": document.updated_at.isoformat(),
        "sections": out,
        "appendix": {"title": APPENDIX_TITLE, "tables": blocks.appendix} if blocks.appendix else None,
        "review": review_view(review) if review is not None else None,
        "changes": proposed,
    }


def _part_block(part: Part) -> Json:
    def plain(text: str) -> list[Json]:
        return [{"type": "text", "text": text, "bold": False, "italic": False, "unverified": False}]

    if part.kind == "heading":
        return {"type": "heading", "level": 2, "content": plain(part.text)}
    if part.kind in ("bullets", "steps"):
        return {"type": "list", "ordered": part.kind == "steps", "items": [[plain(item)] for item in part.items]}
    return {"type": "paragraph", "content": plain(part.text)}


async def methods_view(
    sections: Sequence[Section], revisions: Mapping[str, Revision], *,
    user_id: str, reader: RenderReader, methods: MethodsReader,
) -> Json:
    """The references and the methods appendix the Word file ends with, each None when it has none. Read apart
    from ``document_view``, since citations come from the data service."""
    printed = word_sections(sections, revisions)
    resolved = await resolve(bodies(printed, revisions), user_id=user_id, reader=reader)
    uses = printed_uses(printed, revisions, section_numbers(sections, revisions), resolved)
    found = await document_methods(uses, user_id=user_id, reader=methods)
    appendix = methods_appendix(found, after_daily=any(has_daily(t) and not is_empty(t) for t in resolved.tables))
    return {
        "references": {
            "title": REFERENCES_TITLE,
            "items": [{"number": number, "text": text} for number, text in enumerate(found.references, start=1)],
            "notice": WITHOUT_DOI.format(names="; ".join(found.without_doi)) if found.without_doi else None,
        } if found.references else None,
        "methods": {
            "title": appendix.title, "blocks": [_part_block(part) for part in appendix.parts],
        } if appendix is not None else None,
    }


async def contents_view(
    document: Document, sections: Sequence[Section], revisions: Mapping[str, Revision], *,
    user_id: str, reader: RenderReader, methods: MethodsReader, pages: PageNumbers, cache: FigureCache,
) -> Json:
    """The Word file's contents and lists of figures and tables, each entry with its page there, None when the
    file could not be laid out."""
    front, numbered = await document_front(
        document, sections, revisions, user_id=user_id, reader=reader, methods=methods, pages=pages,
        draw=_draw, drawn=cache.for_user(user_id),
    )

    def lines(entries: Sequence[Entry]) -> list[Json]:
        return [{"text": e.text, "level": e.level, "page": numbered.get(e.bookmark)} for e in entries]

    return {"contents": lines(front.contents), "figures": lines(front.figures), "tables": lines(front.tables)}


async def edit_view(
    sections: Sequence[Section], revisions: Mapping[str, Revision], section: Section, *,
    user_id: str, reader: RenderReader,
) -> Json:
    """``section``'s stored text and version for the editor, with each finding's printed value, each section
    reference's wording, and a line for each figure, table, gap and uploaded figure, by its place in the body."""
    shown = _shown(sections)
    numbers = section_numbers(sections, revisions)
    revision = revisions.get(section.id)
    body = revision.body if revision is not None else SectionBody()
    # Matched by id: ``section`` may have been read before ``sections``.
    place = next((i for i, s in enumerate(shown) if s.id == section.id), 0)
    earlier = [revisions[s.id].body for s in shown[:place] if s.id in revisions]
    resolved = await resolve([body], user_id=user_id, reader=reader)
    blocks = _Blocks(resolved, numbers, before=await _numbered_before(earlier, user_id=user_id, reader=reader))
    rendered = blocks.body(body)
    lines: list[str | None] = []
    for block in rendered:
        if block["type"] in ("figure", "table"):
            lines.append(block["caption"])
        elif block["type"] == "gap":
            lines.append(f"Missing: {block['missing']} {block['reason']}")
        elif block["type"] in ("notice", "note"):
            lines.append(block["text"])
        else:
            lines.append(None)
    findings: dict[tuple[str, str], Json] = {}
    references: dict[str, str] = {}
    for _, node in inline_nodes(body):
        if isinstance(node, FindingRef):
            [shown_finding] = blocks.inlines([node])
            findings.setdefault((node.attrs.run_id, node.attrs.name), {
                "run_id": node.attrs.run_id, "name": node.attrs.name, "text": shown_finding["text"],
                "found": shown_finding["found"],
            })
        elif isinstance(node, SectionRef):
            references[node.attrs.key] = blocks.inlines([node])[0]["text"]
    return {
        "section_id": section.id,
        "title": section.title,
        "guidance": section.guidance,
        "version": section.version,
        "body": body.to_json(),
        "findings": list(findings.values()),
        "sections": references,
        "blocks": lines,
    }


async def _draw(payload: Mapping[str, Any], width_in: float, frame: Frame) -> bytes | None:
    return await print_png(payload, width_in=width_in, extent=frame.extent, legend=frame.legend, dpi=VIEW_DPI)


async def figure_view(
    sections: Sequence[Section], revisions: Mapping[str, Revision], section_id: str, index: int, *,
    user_id: str, reader: RenderReader, cache: FigureCache, version: int | None = None,
    suggestion: Revision | None = None, proposed: Collection[str] = (),
) -> Json | None:
    """The ``index``-th figure of the section's current text, its panels and key drawn as PNG data URLs (``key``
    None when the panels keep their own legends); None when the
    section is not shown or has no such figure. StaleFigure when ``version`` is given and the section's current
    text is another version, since its figures may then be other figures. With ``suggestion``, a pending
    suggestion on the section, the figure is the suggestion's and ``version`` is not compared. ``proposed`` are
    hidden sections a pending add would show, whose figures are drawn as a shown section's are."""
    section = next(
        (s for s in sections if s.id == section_id and (s.status != "excluded" or s.id in proposed)), None,
    )
    if suggestion is not None:
        ok = section is not None and suggestion.section_id == section_id and suggestion.state == "suggested"
        revision = suggestion if ok else None
    else:
        revision = revisions.get(section_id) if section is not None else None
        if version is not None and (revision is None or revision.version != version):
            raise StaleFigure(section_id)
    refs = figure_refs(revision.body) if revision is not None else []
    if not 0 <= index < len(refs):
        return None
    chart_ids, table_ids = figure_sources([refs[index]])
    charts = await reader.charts(user_id, chart_ids)
    tables = await reader.tables(user_id, table_ids) if table_ids else {}
    area = await Lineage(reader, user_id).figure_area(refs[index], charts, tables)
    plan = plan_figure(refs[index], charts, tables, area)
    drawn, key = await draw_figure_plan(plan, _draw, cache.for_user(user_id))
    many = len(drawn) > 1
    return {
        "panels": [
            {**_panel(panel, position, many), "problem": undrawn(panel), "image": _data_url(panel.png)}
            for position, panel in enumerate(drawn)
        ],
        "key": None if key is None else {"image": _data_url(key.png), "problem": None if key.png else "Key not drawn."},
    }


def _data_url(png: bytes | None) -> str | None:
    return f"data:image/png;base64,{base64.b64encode(png).decode('ascii')}" if png else None


__all__ = [
    "FIGURE_CACHE_BYTES", "VIEW_DPI", "FigureCache", "StaleFigure", "change_view", "contents_view",
    "document_view", "figure_view",
    "methods_view", "review_view",
]
