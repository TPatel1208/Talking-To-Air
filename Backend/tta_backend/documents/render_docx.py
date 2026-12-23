"""A document as a Word file, built from its sections' current revisions.

Everything a body refers to is read first (``resolve``): the results its findings belong
to, the handles behind each finding (for the pollutant whose reporting
precision formats it), the charts and map tables its figures draw, each drawn
to a print PNG (``print_figures``), and the tables it shows, read in full from
each table's source handle when that is still stored. The file is then built
with python-docx off the event loop.

A figure of several charts is a panel figure: its panels sit two across in a
borderless table, labelled (a), (b) and so on, under one caption; maps of one
kind share an extent, and their shared key spans the table's last row.
Captions are ``resolve.figure_caption`` and
``resolve.table_caption``: the lineage's what, where and when, the writer's
sentence, then the source.

A table with no rows is left out, caption and number too. A wide table's
daily values print after the last section, in a landscape "Appendix A. Daily
values", in parts that fit the page, its header row repeated on each page.

Given a ``MethodsReader``, the file ends with where its results come from
(``methods``): the numbered "References" for the data after the last section,
and a "Methods" appendix, on portrait pages after the daily values, giving
each data source its reference number and each analysis its recorded steps
and the figures, tables and sections it is behind. A document that draws on
no run has neither.

Notes for reviewers stay in the document view: a gap prints nothing, a
typed number prints as plain text, and no section carries the typed-number
notice. A section with nothing to print (``resolve.prints``) is left out,
heading and number too.

Section, figure, table and contents numbers are computed here and never
stored. The contents and the lists of figures and tables are Word TOC fields
whose cached result is their entries, written here, each a link to its heading
or caption with the page ``page_numbers`` found it on, so they read correctly
when the file opens; a list with no entries is left out. Each caption number is a SEQ field whose
cached result is the computed number, an appendix table's restarting at 1
after its letter, so Word lists it too; the caption of a continued part holds
no field, so its table is listed once. Nothing asks Word to update fields on
open. With python-docx's default template the margins are 1 in all round, so
the text is TEXT_WIDTH_IN wide.

A finding, section or chart that cannot be found renders as a visible notice;
rendering never fails on stale references. Every string written passes
through ``clean_text``, so characters XML cannot hold never reach the file.
"""
from __future__ import annotations

import asyncio
import io
import logging
import re
from dataclasses import dataclass
from xml.sax.saxutils import escape
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

from docx import Document as open_docx
from docx.document import Document as DocxDocument
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt, RGBColor
from docx.table import Table as DocxTable
from docx.table import _Cell
from docx.text.paragraph import Paragraph as DocxParagraph
from docx.text.run import Run as DocxRun

from tta_backend.documents.methods import Methods, MethodsReader, document_methods, printed_uses
from tta_backend.documents.methods_text import REFERENCES_TITLE, methods_appendix
from tta_backend.documents.model import Document, Revision, Section
from tta_backend.documents.numbers import format_value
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
)
from tta_backend.documents.page_numbers import PageNumbers
from tta_backend.documents.print_figures import TEXT_WIDTH_IN, Frame, print_png
from tta_backend.documents.resolve import (
    APPENDIX_LETTER,
    APPENDIX_TITLE,
    EXTERNAL_FIGURE_PLACEHOLDER,
    NOT_WRITTEN,
    STORED_COPY_NOTICE,
    ChartSource,
    Draw,
    Panel,
    RenderReader,
    Resolved,
    ResolvedFigure,
    ResolvedTable,
    StoresReader,
    TableSource,
    appendix_captions,
    appendix_entry,
    bodies,
    figure_caption,
    figure_entry,
    finding_pollutant,
    has_daily,
    is_empty,
    letter,
    pollutant_named,
    resolve,
    section_numbers,
    table_caption,
    table_entry,
    undrawn,
    word_sections,
)
from tta_backend.documents.report_tables import ReportCell, ReportTable

logger = logging.getLogger(__name__)

CONTENTS_TITLE = "Contents"
FIGURES_TITLE = "List of figures"
TABLES_TITLE = "List of tables"
WITHOUT_DOI = (
    "NASA's catalogue could not be read when this file was made, so these references have no DOI: {names}. "
    "Export the document again to add them."
)
TOC_INSTRUCTION = 'TOC \\o "1-3" \\h \\z \\u'
FIGURES_INSTRUCTION = 'TOC \\h \\z \\c "Figure"'
TABLES_INSTRUCTION = 'TOC \\h \\z \\c "Table"'
SEQ_INSTRUCTION = "SEQ Figure \\* ARABIC"
TABLE_SEQ_INSTRUCTION = "SEQ Table \\* ARABIC"
# The first appendix table's number, which restarts the count.
APPENDIX_SEQ_INSTRUCTION = f"{TABLE_SEQ_INSTRUCTION} \\r 1"
# A notice's shading and border, light enough to print.
_NOTICE_FILL = "F2F2F2"
_BORDER_COLOR = "7F7F7F"
# The margins set on python-docx's default template, whose own are 1.25 in at the sides.
_MARGIN = Inches(1)
# The styles of the contents' entries by heading level, and of the lists of figures and tables, as Word names them.
_TOC_STYLES = {1: "TOC 1", 2: "TOC 2", 3: "TOC 3"}
_FIGURES_STYLE = "Table of Figures"
_TOC_INDENT = Inches(0.25)
# Bookmarks are named _Toc and a number, from this one, as Word names them.
BOOKMARK_BASE = 100000000
# The look on python-docx's default template.
FONT = "Calibri"
_ACCENT = RGBColor(0x1F, 0x38, 0x64)
_INK = RGBColor(0x1F, 0x23, 0x28)
_MUTED = RGBColor(0x59, 0x59, 0x59)
# The footer gives a longer title cut to this.
_FOOTER_CHARS = 90
# How far a reference's lines after the first are set in, past its number.
_REFERENCE_INDENT = Inches(0.4)
# A report table's header shading, and an exceedance cell's.
_HEADER_FILL = "DCE3EE"
_GRID_COLOR = "A6A6A6"
_EXCEEDANCE_FILL = "F4B183"
_TABLE_FONT = Pt(8)
# The space above and below a cell's text.
_CELL_SPACE = Pt(2)
# A table of up to this many rows is kept on one page; a longer one starts with at least two rows after its header.
_WHOLE_TABLE_ROWS = 20

# The elements the schema puts after each one inserted, so it goes in its place.
_AFTER_SHD = (
    "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct", "w:topLinePunct",
    "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
    "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment",
    "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange",
)
_AFTER_PBDR = ("w:shd", *_AFTER_SHD)

# Carriage returns, vertical tabs and form feeds, each written as a line break.
_BREAKS = re.compile("\r\n|[\r\x0b\x0c]")
# Anything XML 1.0 cannot hold: C0 controls but tab and newline, lone surrogates, U+FFFE and U+FFFF.
_NOT_XML = re.compile(r"[\x00-\x08\x0b-\x1f\ud800-\udfff\ufffe\uffff]")
# A picture's height is capped at this share of the page's text height, leaving room for its caption.
_PICTURE_HEIGHT_SHARE = 0.85
_PANELS_ACROSS = 2


# Building the Word file


def _style(doc: DocxDocument, name: str) -> str | None:
    """``name`` when the template has that style, else None for the default paragraph style."""
    try:
        doc.styles[name]
    except KeyError:
        return None
    return name


def _element(tag: str, **attrs: str) -> Any:
    element = OxmlElement(tag)
    for key, value in attrs.items():
        element.set(qn(f"w:{key}"), value)
    return element


def _field_char(paragraph: DocxParagraph, kind: str) -> None:
    paragraph.add_run()._r.append(_element("w:fldChar", fldCharType=kind))


def _field_code(paragraph: DocxParagraph, instruction: str) -> None:
    code = _element("w:instrText")
    code.set(qn("xml:space"), "preserve")
    code.text = clean_text(f" {instruction} ")
    paragraph.add_run()._r.append(code)


def clean_text(text: str) -> str:
    """``text`` as Word can hold it: tabs kept, every line or page break a line
    break, and characters XML cannot hold dropped."""
    return _NOT_XML.sub("", _BREAKS.sub("\n", text))


def _run(paragraph: DocxParagraph, text: str = "") -> DocxRun:
    """A run of ``text``; the one way text is added to the file."""
    return paragraph.add_run(clean_text(text))


def _paragraph(doc: DocxDocument, text: str = "", style: str | None = None) -> DocxParagraph:
    paragraph = doc.add_paragraph(style=style)
    if text:
        _run(paragraph, text)
    return paragraph


def add_field(paragraph: DocxParagraph, instruction: str, result: str) -> DocxRun:
    """A complex field: its code, then ``result`` as the value shown until Word updates it."""
    _field_char(paragraph, "begin")
    _field_code(paragraph, instruction)
    _field_char(paragraph, "separate")
    shown = _run(paragraph, result)
    _field_char(paragraph, "end")
    return shown


@dataclass(frozen=True)
class Entry:
    """A line of the contents or of a list: its text, its heading level and the bookmark of what it leads to."""

    text: str
    level: int
    bookmark: str


@dataclass(frozen=True)
class FrontMatter:
    contents: tuple[Entry, ...] = ()
    figures: tuple[Entry, ...] = ()
    tables: tuple[Entry, ...] = ()


def _bookmark(paragraph: DocxParagraph, number: int) -> str:
    """Bookmark ``paragraph``'s content as Word bookmarks what a contents entry leads to; the bookmark's name."""
    name = f"_Toc{BOOKMARK_BASE + number}"
    start = _element("w:bookmarkStart", id=str(number), name=name)
    ppr = paragraph._p.pPr
    paragraph._p.insert(0 if ppr is None else 1, start)
    paragraph._p.append(_element("w:bookmarkEnd", id=str(number)))
    return name


def _listing(
    anchor: DocxParagraph, instruction: str, entries: Sequence[tuple[Entry, str | None]], pages: Mapping[str, int],
) -> None:
    """A field whose cached result is ``entries``, each a paragraph in its style, written before ``anchor`` as Word
    writes a table of contents: a link to the entry's bookmark holding its text and, when ``pages`` has the
    bookmark, a tab and the page. The field begins in the first entry's paragraph and ends in the last's."""
    paragraphs = [anchor.insert_paragraph_before(style=style) for _, style in entries]
    _field_char(paragraphs[0], "begin")
    _field_code(paragraphs[0], instruction)
    _field_char(paragraphs[0], "separate")
    for paragraph, (entry, _) in zip(paragraphs, entries, strict=True):
        before = len(paragraph._p)
        _run(paragraph, entry.text)
        page = pages.get(entry.bookmark)
        if page is not None:
            paragraph.add_run("\t")
            add_field(paragraph, f"PAGEREF {entry.bookmark} \\h", str(page))
        link = _element("w:hyperlink", anchor=entry.bookmark, history="1")
        for run in list(paragraph._p)[before:]:
            link.append(run)
        paragraph._p.append(link)
    _field_char(paragraphs[-1], "end")


def _list_style(doc: DocxDocument, name: str, level: int = 1, *, contents: bool = False) -> str:
    """``name``, added as a paragraph style on Normal when the template lacks it; Word takes it for its own. The
    page number stands at the right margin after a dotted leader."""
    if _style(doc, name) is None:
        style: Any = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        normal = _style(doc, "Normal")
        if normal is not None:
            style.base_style = doc.styles[normal]
        shape = style.paragraph_format
        shape.left_indent = Emu(int(_TOC_INDENT) * (level - 1))
        main = contents and level == 1
        shape.space_before, shape.space_after = Pt(6 if main else 0), Pt(2)
        shape.line_spacing = 1.0
        shape.tab_stops.add_tab_stop(Emu(_text_width(doc)), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        style.font.size = Pt(11 if main else 10)
        style.font.bold = main
    return name


def _font(style: Any, *, size: float, color: RGBColor | None = None, bold: bool = False, italic: bool = False) -> None:
    """Set a style's font to FONT, dropping the theme fonts and colour that would win over it."""
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    fonts.attrib.clear()
    for script in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{script}"), FONT)
    style.font.size, style.font.bold, style.font.italic = Pt(size), bold, italic
    style.font.color.rgb = color or RGBColor(0, 0, 0)


def _report_styles(doc: DocxDocument) -> None:
    """A report's look on python-docx's default template: one typeface, dark blue headings and quiet captions."""
    styles: Any = doc.styles
    _font(styles["Normal"], size=11, color=_INK)
    styles["Normal"].paragraph_format.space_after = Pt(8)
    styles["Normal"].paragraph_format.line_spacing = 1.1
    _font(styles["Title"], size=26, color=_ACCENT, bold=True)
    for rule in styles["Title"].element.iter(qn("w:bottom")):
        rule.attrib.pop(qn("w:themeColor"), None)
        rule.set(qn("w:color"), str(_ACCENT))
    styles["Title"].paragraph_format.space_after = Pt(18)
    for name, size, before, after in (
        ("Heading 1", 17, 24, 8), ("Heading 2", 13, 16, 4), ("Heading 3", 11.5, 12, 4), ("TOC Heading", 15, 18, 6),
    ):
        _font(styles[name], size=size, color=_ACCENT, bold=True)
        styles[name].paragraph_format.space_before = Pt(before)
        styles[name].paragraph_format.space_after = Pt(after)
    _font(styles["Caption"], size=9, color=_MUTED)
    styles["Caption"].paragraph_format.space_after = Pt(12)
    for name in ("List Bullet", "List Number"):
        styles[name].paragraph_format.space_after = Pt(4)
    # The template asks for an older Word's layout, which Word calls compatibility mode.
    for setting in doc.settings.element.iter(qn("w:compatSetting")):
        if setting.get(qn("w:name")) == "compatibilityMode":
            setting.set(qn("w:val"), "15")


def _footer(doc: DocxDocument, title: str) -> None:
    """The title and page number at the foot of every page but the first, which holds the title itself."""
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    paragraph = section.footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    title = clean_text(title).replace("\n", " ")
    short = title if len(title) <= _FOOTER_CHARS else title[: _FOOTER_CHARS - 1].rstrip() + "…"
    _run(paragraph, f"{short}  |  Page ")
    add_field(paragraph, "PAGE", "2")
    for run in paragraph.runs:
        run.font.size = Pt(8.5)
        run.font.color.rgb = _MUTED


def _box(paragraph: DocxParagraph, fill: str) -> None:
    """Shade ``paragraph`` and draw a border round it, so it stands out on screen and in print."""
    ppr: Any = paragraph._p.get_or_add_pPr()
    borders = _element("w:pBdr")
    for side in ("top", "left", "bottom", "right"):
        borders.append(_element(f"w:{side}", val="single", sz="8", space="4", color=_BORDER_COLOR))
    ppr.insert_element_before(borders, *_AFTER_PBDR)
    ppr.insert_element_before(_element("w:shd", val="clear", color="auto", fill=fill), *_AFTER_SHD)


def _notice_run(paragraph: DocxParagraph, text: str) -> DocxRun:
    run = _run(paragraph, text)
    run.bold = True
    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return run


def _notice(doc: DocxDocument, text: str) -> DocxParagraph:
    paragraph = doc.add_paragraph()
    run = _run(paragraph, text)
    run.bold = True
    run.italic = True
    _box(paragraph, _NOTICE_FILL)
    return paragraph


def _text_width(doc: DocxDocument) -> int:
    """Between the margins of the first section, which holds the contents and the body."""
    section = doc.sections[0]
    if section.page_width is None or section.left_margin is None or section.right_margin is None:
        return int(Inches(6))
    return int(section.page_width - section.left_margin - section.right_margin)


def _text_height(doc: DocxDocument) -> int:
    section = doc.sections[-1]
    if section.page_height is None or section.top_margin is None or section.bottom_margin is None:
        return int(Inches(9))
    return int(section.page_height - section.top_margin - section.bottom_margin)


class _Builder:
    def __init__(
        self, doc: DocxDocument, resolved: Resolved, numbers: Mapping[str, int],
    ) -> None:
        self.doc = doc
        self.resolved = resolved
        self.numbers = numbers
        self.figures = 0
        # Tables numbered so far, and tables of the bodies met so far, numbered or not.
        self.tables = 0
        self.table_refs = 0
        # The numbered tables whose daily values print in the appendix, by their number.
        self.appendix: list[tuple[int, ResolvedTable]] = []
        # Entries for the contents, by heading level, and for the lists of figures and tables, in order.
        self.contents: list[Entry] = []
        self.figure_entries: list[Entry] = []
        self.table_entries: list[Entry] = []
        self.appendix_entries: list[Entry] = []
        self.bookmarks = 0
        self.width = _text_width(doc)
        self.height = int(_text_height(doc) * _PICTURE_HEIGHT_SHARE)
        self.normal = _style(doc, "Normal")

    def entry(self, paragraph: DocxParagraph, text: str, level: int = 1) -> Entry:
        """``paragraph``'s entry in the contents or a list, bookmarked for it to lead to."""
        self.bookmarks += 1
        return Entry(text, level, _bookmark(paragraph, self.bookmarks))

    def inlines(self, paragraph: DocxParagraph, nodes: Iterable[Text | FindingRef | SectionRef]) -> None:
        for node in nodes:
            if isinstance(node, Text):
                run = _run(paragraph, node.text)
                marks = {m.type for m in node.marks}
                run.bold = True if "bold" in marks else None
                run.italic = True if "italic" in marks else None
            elif isinstance(node, FindingRef):
                key = (node.attrs.run_id, node.attrs.name)
                shown = self.resolved.findings.get(key)
                if shown is not None:
                    _run(paragraph, shown)
                elif key in self.resolved.ambiguous:
                    _notice_run(paragraph, f"[ambiguous finding: {node.attrs.name}]")
                else:
                    _notice_run(paragraph, f"[missing finding: {node.attrs.name}]")
            else:
                number = self.numbers.get(node.attrs.key)
                if number is None:
                    _notice_run(paragraph, f"[missing section: {node.attrs.key}]")
                else:
                    _run(paragraph, f"Section {number}")

    def body(self, body: SectionBody) -> None:
        for block in body.content:
            if isinstance(block, Heading):
                heading = self.doc.add_paragraph(style=_style(self.doc, f"Heading {block.attrs.level}"))
                self.inlines(heading, block.content)
                if block.attrs.level in _TOC_STYLES:
                    self.contents.append(self.entry(heading, heading.text, block.attrs.level))
            elif isinstance(block, Paragraph):
                self.inlines(self.doc.add_paragraph(style=self.normal), block.content)
            elif isinstance(block, BulletList):
                self.items(block, "List Bullet", restart=False)
            elif isinstance(block, OrderedList):
                self.items(block, "List Number", restart=True)
            elif isinstance(block, FigureRef):
                self.figure(block)
            elif isinstance(block, TableRef):
                self.table(block)
            elif isinstance(block, ExternalFigure):
                _notice(self.doc, EXTERNAL_FIGURE_PLACEHOLDER)
            elif isinstance(block, GapNode):
                # A note for reviewers, shown in the document view only.
                continue

    def items(self, block: BulletList | OrderedList, style_name: str, *, restart: bool) -> None:
        style = _style(self.doc, style_name)
        num_id = self._restarted_numbering(style) if restart and style is not None else None
        continued = _style(self.doc, "List Continue") or self.normal
        for item in block.content:
            for index, paragraph in enumerate(item.content):
                target = self.doc.add_paragraph(style=style if index == 0 else continued)
                if index == 0:
                    self._numbered(target, num_id)
                self.inlines(target, paragraph.content)

    @staticmethod
    def _numbered(paragraph: DocxParagraph, num_id: int | None) -> None:
        """Put ``paragraph`` in the list numbered ``num_id``, when there is one."""
        if num_id is not None:
            numbering: Any = paragraph._p.get_or_add_pPr().get_or_add_numPr()
            numbering.get_or_add_ilvl().val = 0
            numbering.get_or_add_numId().val = num_id

    def _restarted_numbering(self, style_name: str) -> int | None:
        """A numbering instance of ``style_name``'s list that starts again at 1, or None when the style has none."""
        try:
            style: Any = self.doc.styles[style_name]
            num_id = style.element.pPr.numPr.numId.val
            numbering: Any = self.doc.part.numbering_part.element
            abstract = numbering.num_having_numId(num_id).abstractNumId.val
            num = numbering.add_num(abstract)
            num.add_lvlOverride(ilvl=0).add_startOverride(1)
            return int(num.numId)
        except (AttributeError, KeyError, NotImplementedError):
            # NotImplementedError: python-docx cannot add a numbering part to a template without one.
            return None

    def figure(self, block: FigureRef) -> None:
        figure = self.resolved.figures[self.figures]
        self.figures += 1
        if len(figure.panels) > 1:
            self.panels(figure)
        else:
            for panel in figure.panels:
                problem = undrawn(panel)
                if problem is not None:
                    _notice(self.doc, problem)
                elif panel.png is not None and not self.picture(panel.png):
                    _notice(self.doc, f"Figure not drawn: the image of {panel.artifact_id} could not be read.")
        caption = self.doc.add_paragraph(style=_style(self.doc, "Caption"))
        _run(caption, "Figure ")
        add_field(caption, SEQ_INSTRUCTION, str(self.figures))
        _run(caption, figure_caption(figure, block.attrs.caption))
        self.figure_entries.append(self.entry(caption, f"Figure {self.figures}{figure_entry(figure, block.attrs.caption)}"))

    def panels(self, figure: ResolvedFigure) -> None:
        """The panels two across in a borderless table, each labelled (a), (b), ... above its picture."""
        count = len(figure.panels)
        rows = -(-count // _PANELS_ACROSS)
        table = self.doc.add_table(rows=rows, cols=_PANELS_ACROSS)
        _borderless(table)
        table.autofit = False
        column = Emu(self.width // _PANELS_ACROSS)
        for cells in (row.cells for row in table.rows):
            for cell in cells:
                cell.width = column
        for row in table.rows:
            _row_property(row, "w:cantSplit")
        for index, panel in enumerate(figure.panels):
            cell = table.cell(index // _PANELS_ACROSS, index % _PANELS_ACROSS)
            label = cell.paragraphs[0]
            label.paragraph_format.keep_with_next = True
            _run(label, f"({letter(index)})").bold = True
            problem = undrawn(panel)
            picture = cell.add_paragraph()
            if problem is not None:
                _run(picture, problem).italic = True
                continue
            assert panel.png is not None
            try:
                shape = picture.add_run().add_picture(io.BytesIO(panel.png), width=Emu(int(column) - int(Inches(0.1))))
            except Exception as exc:
                logger.warning("document_picture_failed", extra={"_error": type(exc).__name__})
                _run(picture, f"Figure not drawn: the image of {panel.artifact_id} could not be read.").italic = True
                continue
            _fit_height(shape, self.height)
        if figure.key is not None:
            self.key(table, figure.key)
        # The caption stays on the page of the panels' last row.
        for cell in table.rows[-1].cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True

    def key(self, table: Any, key: Panel) -> None:
        """The panels' shared key in a last row spanning the table, at its drawn width."""
        row = table.add_row()
        _row_property(row, "w:cantSplit")
        cells = row.cells
        cell = cells[0].merge(cells[-1])
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if key.png is None:
            _run(paragraph, "Key not drawn.").italic = True
            return
        try:
            paragraph.add_run().add_picture(io.BytesIO(key.png), width=Emu(min(self.width, int(Inches(TEXT_WIDTH_IN)))))
        except Exception as exc:
            logger.warning("document_picture_failed", extra={"_error": type(exc).__name__})
            _run(paragraph, "Key not drawn.").italic = True

    def table(self, block: TableRef) -> None:
        shown = self.resolved.tables[self.table_refs]
        self.table_refs += 1
        if is_empty(shown):
            return
        self.tables += 1
        appendix_number: int | None = None
        if has_daily(shown):
            self.appendix.append((self.tables, shown))
            appendix_number = len(self.appendix)
        caption = self.doc.add_paragraph(style=_style(self.doc, "Caption"))
        caption.paragraph_format.keep_with_next = True
        _run(caption, "Table ")
        add_field(caption, TABLE_SEQ_INSTRUCTION, str(self.tables))
        _run(caption, table_caption(shown, block.attrs.caption, appendix_number))
        self.table_entries.append(self.entry(caption, f"Table {self.tables}{table_entry(shown, block.attrs.caption)}"))
        if shown.report is None:
            _notice(self.doc, f"Table not available: table {shown.table_id} was not found.")
            return
        self.report(shown.report)
        if shown.notice:
            _notice(self.doc, shown.notice)

    def report(self, report: ReportTable) -> None:
        """A report table: its header row repeated on each page, exceedances bold and shaded."""
        table = self.doc.add_table(rows=0, cols=len(report.headers))
        grid = _style(self.doc, "Table Grid")
        if grid is not None:
            table.style = grid
        _borders(table, val="single", sz="4", color=_GRID_COLOR)
        row = table.add_row()
        _row_property(row, "w:cantSplit")
        _row_property(row, "w:tblHeader")
        for cell, text in zip(_cells(row, table), report.headers, strict=True):
            _shade(cell, _HEADER_FILL)
            run = _run(cell.paragraphs[0], text)
            run.font.size = _TABLE_FONT
            run.bold = True
            shape = cell.paragraphs[0].paragraph_format
            shape.space_before = shape.space_after = _CELL_SPACE
            shape.line_spacing = 1.0
            shape.keep_with_next = True
        _append_rows(table, report.rows)
        self.after_table()

    def after_table(self) -> None:
        """Clear space below a table, whose last row otherwise touches what follows."""
        paragraph = self.doc.add_paragraph(style=self.normal)
        paragraph.paragraph_format.space_before = paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = Pt(8)

    def front(self) -> FrontMatter:
        """What the contents and the lists of figures and tables hold; the appendix's tables follow the body's."""
        return FrontMatter(
            tuple(self.contents), tuple(self.figure_entries), (*self.table_entries, *self.appendix_entries),
        )

    def front_matter(self, anchor: DocxParagraph, pages: Mapping[str, int]) -> None:
        """The contents and the lists of figures and tables, before ``anchor``, each left out when empty."""
        heading = _style(self.doc, "TOC Heading") or _style(self.doc, "Heading 1")
        front = self.front()
        for title, instruction, entries in (
            (CONTENTS_TITLE, TOC_INSTRUCTION, front.contents),
            (FIGURES_TITLE, FIGURES_INSTRUCTION, front.figures),
            (TABLES_TITLE, TABLES_INSTRUCTION, front.tables),
        ):
            if not entries:
                continue
            anchor.insert_paragraph_before(clean_text(title), style=heading)
            styled = [
                (e, _list_style(self.doc, _TOC_STYLES[e.level], e.level, contents=True) if title == CONTENTS_TITLE
                 else _list_style(self.doc, _FIGURES_STYLE))
                for e in entries
            ]
            _listing(anchor, instruction, styled, pages)

    def appendix_section(self) -> None:
        """The daily values of wide tables, after the last section on landscape pages: per table, its parts
        each under a caption."""
        if not self.appendix:
            return
        self.pages(WD_ORIENT.LANDSCAPE)
        self.titled(APPENDIX_TITLE, 1)
        for appendix_number, (number, shown) in enumerate(self.appendix, start=1):
            assert shown.report is not None and shown.report.daily is not None
            texts = appendix_captions(shown, number, appendix_number)
            for index, (text, part) in enumerate(zip(texts, shown.report.daily.parts, strict=True)):
                caption = self.doc.add_paragraph(style=_style(self.doc, "Caption"))
                caption.paragraph_format.keep_with_next = True
                if index == 0:
                    lead = f"Table {APPENDIX_LETTER}"
                    _run(caption, lead)
                    instruction = APPENDIX_SEQ_INSTRUCTION if appendix_number == 1 else TABLE_SEQ_INSTRUCTION
                    add_field(caption, instruction, str(appendix_number))
                    text = text.removeprefix(f"{lead}{appendix_number}")
                _run(caption, text)
                if index == 0:
                    self.appendix_entries.append(self.entry(caption, appendix_entry(shown, number, appendix_number)))
                self.report(part)

    def pages(self, orientation: WD_ORIENT) -> None:
        """A new section of pages turned to ``orientation``."""
        section = self.doc.add_section(WD_SECTION.NEW_PAGE)
        section.orientation = orientation
        width, height = section.page_width, section.page_height
        if width is not None and height is not None and (width < height) == (orientation == WD_ORIENT.LANDSCAPE):
            section.page_width, section.page_height = height, width

    def titled(self, text: str, level: int) -> DocxParagraph:
        """A heading of the file's own, with its entry in the contents."""
        heading = _paragraph(self.doc, text, _style(self.doc, f"Heading {level}"))
        self.contents.append(self.entry(heading, heading.text, level))
        return heading

    def references(self, methods: Methods) -> None:
        """The numbered references, after the last section."""
        if not methods.references:
            return
        self.titled(REFERENCES_TITLE, 1)
        for number, text in enumerate(methods.references, start=1):
            paragraph = _paragraph(self.doc, f"[{number}]\t{text}", self.normal)
            paragraph.paragraph_format.left_indent = _REFERENCE_INDENT
            paragraph.paragraph_format.first_line_indent = -_REFERENCE_INDENT
            paragraph.paragraph_format.tab_stops.add_tab_stop(_REFERENCE_INDENT)
        if methods.without_doi:
            _notice(self.doc, WITHOUT_DOI.format(names="; ".join(methods.without_doi)))

    def methods(self, methods: Methods) -> None:
        """The methods appendix, on portrait pages."""
        appendix = methods_appendix(methods, after_daily=bool(self.appendix))
        if appendix is None:
            return
        if self.appendix:
            self.pages(WD_ORIENT.PORTRAIT)
        self.titled(appendix.title, 1).paragraph_format.page_break_before = not self.appendix
        for part in appendix.parts:
            if part.kind == "heading":
                self.titled(part.text, 2)
            elif part.kind == "bullets":
                self.bullets(part.items)
            elif part.kind == "steps":
                self.steps(part.items)
            else:
                _paragraph(self.doc, part.text, self.normal).paragraph_format.keep_with_next = part.kind == "lead" or None

    def steps(self, items: Iterable[str]) -> None:
        """A numbered list of its own."""
        style = _style(self.doc, "List Number")
        num_id = self._restarted_numbering(style) if style is not None else None
        for item in items:
            self._numbered(_paragraph(self.doc, item, style), num_id)

    def bullets(self, items: Iterable[str]) -> None:
        style = _style(self.doc, "List Bullet")
        for item in items:
            _paragraph(self.doc, item, style)

    def picture(self, png: bytes) -> bool:
        """``png`` at the text width, or shorter to fit the page's height, keeping its shape; False when unreadable."""
        paragraph = self.doc.add_paragraph(style=self.normal)
        paragraph.paragraph_format.keep_with_next = True
        try:
            shape = paragraph.add_run().add_picture(io.BytesIO(png), width=self.width)
        except Exception as exc:
            logger.warning("document_picture_failed", extra={"_error": type(exc).__name__})
            paragraph._p.getparent().remove(paragraph._p)
            return False
        _fit_height(shape, self.height)
        return True


def _cell_text_xml(text: str) -> str:
    """A cell's text as w:t runs, each line break a w:br and each tab a w:tab."""
    lines = []
    for line in clean_text(text).split("\n"):
        parts = [f'<w:t xml:space="preserve">{escape(part)}</w:t>' if part else "" for part in line.split("\t")]
        lines.append("<w:tab/>".join(parts))
    return "<w:br/>".join(lines)


def _append_rows(table: DocxTable, rows: Sequence[Sequence[ReportCell]]) -> None:
    """The body rows of a report table, written as XML in one parse: python-docx's per-element calls take
    seconds for a table of thousands of rows. Each row is kept whole on a page, as the header rows are."""
    widths = [str(col.w.twips) if col.w is not None else "0" for col in table._tbl.tblGrid.gridCol_lst]
    size = str(int(_TABLE_FONT.pt * 2))
    xml: list[str] = [f"<w:tbl {nsdecls('w')}>"]
    space = f'<w:spacing w:before="{int(_CELL_SPACE.pt * 20)}" w:after="{int(_CELL_SPACE.pt * 20)}" w:line="240" w:lineRule="auto"/>'
    last = len(rows) - 1
    kept = last if len(rows) <= _WHOLE_TABLE_ROWS else 1
    for index, values in enumerate(rows):
        keep = "<w:keepNext/>" if index < kept else ""
        xml.append('<w:tr><w:trPr><w:cantSplit w:val="true"/></w:trPr>')
        for width, value in zip(widths, values, strict=True):
            shade = f'<w:shd w:val="clear" w:color="auto" w:fill="{_EXCEEDANCE_FILL}"/>' if value.emphasis else ""
            align = f'<w:pPr>{keep}{space}{'<w:jc w:val="right"/>' if value.numeric else ""}</w:pPr>'
            bold = "<w:b/>" if value.emphasis else ""
            xml.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{shade}</w:tcPr>'
                f'<w:p>{align}<w:r><w:rPr>{bold}<w:sz w:val="{size}"/></w:rPr>{_cell_text_xml(value.text)}</w:r></w:p></w:tc>'
            )
        xml.append("</w:tr>")
    xml.append("</w:tbl>")
    for row in list(parse_xml("".join(xml))):
        table._tbl.append(row)


def _cells(row: Any, table: DocxTable) -> list[_Cell]:
    """A row's cells read from the row alone; ``row.cells`` walks the whole table, which is slow row by row."""
    return [_Cell(tc, table) for tc in row._tr.tc_lst]


def _fit_height(shape: Any, height: int) -> None:
    """Shrink a picture taller than ``height`` to it, keeping its shape."""
    if shape.height > height:
        shape.width = Emu(int(shape.width * height / shape.height))
        shape.height = Emu(height)


def _row_property(row: Any, tag: str) -> None:
    """Set a row property such as w:cantSplit or w:tblHeader, in the schema's order."""
    trpr: Any = row._tr.get_or_add_trPr()
    if trpr.find(qn(tag)) is None:
        order = ("w:cantSplit", "w:trHeight", "w:tblHeader", "w:tblCellSpacing", "w:jc", "w:hidden")
        later = order[order.index(tag) + 1:]
        trpr.insert_element_before(_element(tag, val="true"), *later)


def _shade(cell: Any, fill: str) -> None:
    tcpr: Any = cell._tc.get_or_add_tcPr()
    tcpr.insert_element_before(
        _element("w:shd", val="clear", color="auto", fill=fill),
        "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark",
    )


def _borderless(table: DocxTable) -> None:
    """No borders on the table or its cells, whatever the template's default table style draws."""
    _borders(table, val="nil")


def _borders(table: DocxTable, **line: str) -> None:
    tblpr: Any = table._tbl.tblPr
    borders = _element("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        borders.append(_element(f"w:{side}", **line))
    tblpr.insert_element_before(
        borders, "w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription",
    )


def _open(template_path: str | Path | None) -> DocxDocument:
    """The template with its body emptied, keeping its styles and page setup; python-docx's default without one,
    with 1 in margins."""
    if template_path is None:
        doc = open_docx()
        for section in doc.sections:
            section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = _MARGIN
        _report_styles(doc)
        return doc
    doc = open_docx(str(template_path))
    body: Any = doc.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    return doc


def _build(
    document: Document, sections: Sequence[Section], revisions: Mapping[str, Revision],
    numbers: Mapping[str, int], resolved: Resolved, methods: Methods, template_path: str | Path | None,
    pages: Mapping[str, int],
) -> tuple[bytes, FrontMatter]:
    """The file and its front matter, its entries numbered with the ``pages`` their bookmarks are on."""
    doc = _open(template_path)
    doc.core_properties.title = clean_text(document.title)[:255]
    doc.core_properties.author = doc.core_properties.comments = ""
    _paragraph(doc, document.title, _style(doc, "Title"))
    builder = _Builder(doc, resolved, numbers)
    # The front matter goes before this page break once the body has given its entries; with no section printed
    # nothing follows the title, so there is neither.
    anchor = doc.add_paragraph() if sections else None
    if anchor is not None:
        anchor.add_run().add_break(WD_BREAK.PAGE)
    heading = _style(doc, "Heading 1")
    for section in sections:
        title = _paragraph(doc, f"{numbers[section.key]} {section.title}", heading)
        builder.contents.append(builder.entry(title, title.text))
        revision = revisions.get(section.id)
        if revision is None:
            _notice(doc, NOT_WRITTEN)
        else:
            builder.body(revision.body)
    builder.references(methods)
    builder.appendix_section()
    builder.methods(methods)
    if anchor is not None:
        builder.front_matter(anchor, pages)
    _footer(doc, document.title)
    output = io.BytesIO()
    doc.save(output)
    return output.getvalue(), builder.front()


async def _draw(payload: Mapping[str, Any], width_in: float, frame: Frame) -> bytes | None:
    return await print_png(payload, width_in=width_in, extent=frame.extent, legend=frame.legend)


async def render_docx(
    document: Document, sections: Sequence[Section], revisions: Mapping[str, Revision], *,
    user_id: str, reader: RenderReader, methods: MethodsReader | None = None,
    pages: PageNumbers | None = None, template_path: str | Path | None = None,
) -> bytes:
    """The document as .docx bytes.

    ``sections`` are the document's sections in order and ``revisions`` each
    one's current revision by section id. Excluded sections, and sections with
    nothing to print, are left out; the rest are numbered 1, 2, 3 by their place
    among those rendered. ``methods`` reads the runs and citations behind them;
    without it the file has no references or methods appendix. ``pages`` lays the file out to number the
    contents' entries, which have no page numbers without it. Styles are looked up by name in ``template_path``, a
    .docx, or in python-docx's default document.
    """
    data, _, _ = await _rendered(
        document, sections, revisions, user_id=user_id, reader=reader, methods=methods, pages=pages,
        template_path=template_path, draw=_draw,
    )
    return data


async def document_front(
    document: Document, sections: Sequence[Section], revisions: Mapping[str, Revision], *,
    user_id: str, reader: RenderReader, methods: MethodsReader, pages: PageNumbers, draw: Draw,
    drawn: MutableMapping[tuple[str, float, Frame], bytes | None],
) -> tuple[FrontMatter, Mapping[str, int]]:
    """The Word file's contents and lists, and the page each entry's bookmark is on. ``draw`` may draw figures at
    any resolution, reusing those ``drawn`` holds: they are placed by width, so the pages are the same."""
    _, front, numbered = await _rendered(
        document, sections, revisions, user_id=user_id, reader=reader, methods=methods, pages=pages,
        template_path=None, draw=draw, drawn=drawn, fill=False,
    )
    return front, numbered


async def _rendered(
    document: Document, sections: Sequence[Section], revisions: Mapping[str, Revision], *,
    user_id: str, reader: RenderReader, methods: MethodsReader | None, pages: PageNumbers | None,
    template_path: str | Path | None, draw: Draw,
    drawn: MutableMapping[tuple[str, float, Frame], bytes | None] | None = None, fill: bool = True,
) -> tuple[bytes, FrontMatter, Mapping[str, int]]:
    """The file, its front matter and its entries' pages; with ``fill`` False the file is left without the pages."""
    rendered = word_sections(sections, revisions)
    numbers = section_numbers(sections, revisions)
    resolved = await resolve(bodies(rendered, revisions), user_id=user_id, reader=reader, draw=draw, drawn=drawn)
    found = Methods()
    if methods is not None:
        found = await document_methods(
            printed_uses(rendered, revisions, numbers, resolved), user_id=user_id, reader=methods,
        )

    async def build(pages: Mapping[str, int]) -> tuple[bytes, FrontMatter]:
        return await asyncio.to_thread(
            _build, document, rendered, revisions, numbers, resolved, found, template_path, pages,
        )

    data, front = await build({})
    numbered: Mapping[str, int] = await pages(data) if pages is not None and front.contents else {}
    if numbered and fill:
        # Entries wrap clear of their page numbers, so adding them moves nothing.
        data, front = await build(numbered)
    return data, front, numbered


__all__ = [
    "EXTERNAL_FIGURE_PLACEHOLDER",
    "NOT_WRITTEN",
    "STORED_COPY_NOTICE",
    "ChartSource",
    "RenderReader",
    "StoresReader",
    "TableSource",
    "add_field",
    "clean_text",
    "document_front",
    "finding_pollutant",
    "format_value",
    "pollutant_named",
    "render_docx",
]
