"""The pages a Word export's contents give: found by laying the file out, written into the entries, and shown in the view."""
from __future__ import annotations

import asyncio
import io
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest import mock

from docx import Document as open_docx
from docx.oxml.ns import qn
from pypdf import PdfReader, PdfWriter

from tests.test_documents_render_docx import NOW, USER, FakeCharts, para, revision, section, text
from tta_backend.documents import page_numbers as layout
from tta_backend.documents.model import Document
from tta_backend.documents.nodes import SectionBody
from tta_backend.documents.render_docx import StoresReader, render_docx
from tta_backend.documents.view import FigureCache, contents_view
from tta_backend.harness.storage import memory_stores

# Set where LibreOffice is installed, so its absence fails the run rather than skips its test.
if shutil.which("soffice") is None and os.environ.get("TTA_REQUIRE_SOFFICE") == "1":
    raise RuntimeError("TTA_REQUIRE_SOFFICE=1 but soffice is not installed; refusing to skip the layout test.")

NAMES = ("_Toc100000001", "_Toc100000002")


def pdf(*names: str) -> bytes:
    """A PDF with a page per name, each page named as LibreOffice writes a bookmark's name."""
    writer = PdfWriter()
    for index, name in enumerate(names):
        writer.add_blank_page(100, 100)
        writer.add_named_destination(name.replace("_", "/5F"), index)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def found_program(path: str | None) -> Any:
    """In place of the module's own ``shutil``, so nothing else sees it."""
    return mock.patch.object(layout, "shutil", mock.Mock(which=mock.Mock(return_value=path)))


def packed(text: str, year: int = 2026) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as parts:
        parts.writestr(zipfile.ZipInfo("word/document.xml", (year, 1, 1, 0, 0, 0)), text)
    return out.getvalue()


def running(pid: str) -> bool:
    """Whether the process lives; one that is dead and not yet reaped does not."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


class LayoutTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        layout._known.clear()

    def test_each_bookmark_is_on_its_named_page(self):
        self.assertEqual(layout.bookmark_pages(pdf(*NAMES)), {NAMES[0]: 1, NAMES[1]: 2})

    async def test_without_libreoffice_or_when_it_fails_there_are_no_pages(self):
        with found_program(None):
            self.assertEqual(await layout.page_numbers(b""), {})
        with (found_program("soffice"),
              mock.patch.object(layout, "_pdf", side_effect=TimeoutError)):
            self.assertEqual(await layout.page_numbers(packed("one")), {})

    async def test_without_libreoffice_or_when_it_fails_there_is_no_pdf(self):
        with found_program(None), self.assertRaises(layout.LayoutFailed):
            await layout.pdf_file(b"")
        with (found_program("soffice"),
              mock.patch.object(layout, "_pdf", side_effect=FileNotFoundError),
              self.assertRaises(layout.LayoutFailed)):
            await layout.pdf_file(packed("one"))

    async def test_a_file_is_laid_out_once_whenever_it_was_written(self):
        with (found_program("soffice"),
              mock.patch.object(layout, "_pdf", return_value=pdf(*NAMES)) as drawn):
            for data in (packed("one"), packed("one", 2027), packed("two")):
                self.assertEqual(await layout.page_numbers(data), {NAMES[0]: 1, NAMES[1]: 2})
        self.assertEqual(drawn.await_count, 2)

    @unittest.skipIf(sys.platform == "win32", "process groups are POSIX")
    async def test_a_layout_out_of_time_leaves_nothing_running(self):
        """``soffice`` hands the work to a child, which must stop with it."""
        with tempfile.TemporaryDirectory() as folder:
            program, child = Path(folder) / "soffice", Path(folder) / "child"
            program.write_text(f"#!/bin/sh\nsleep 60 &\necho $! > {child}\nwait\n")
            program.chmod(0o755)
            with found_program(str(program)), mock.patch.object(layout, "LAYOUT_SECONDS", 2):
                self.assertEqual(await layout.page_numbers(packed("one")), {})
            pid = child.read_text().strip()
            for _ in range(50):
                if not running(pid):
                    return
                await asyncio.sleep(0.1)
            self.fail("the child is still running")

    async def test_a_caller_waits_only_so_long_for_its_turn(self):
        with (found_program("soffice"),
              mock.patch.object(layout, "LAYOUT_SECONDS", 0.05)):
            async with layout._one_at_a_time:
                self.assertEqual(await asyncio.wait_for(layout.page_numbers(packed("one")), 5), {})


class ContentsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.document = Document(id="doc_" + "0" * 32, user_id=USER, title="Report", created_at=NOW, updated_at=NOW)
        self.reader = StoresReader(memory_stores(), FakeCharts({}))  # type: ignore[arg-type]

    def report(self):
        sections = [section("one", "First", 0), section("two", "Second", 1)]
        words = SectionBody(content=tuple(para(text("Words that fill the page. " * 40)) for _ in range(6)))
        return sections, {s.id: revision(s, words) for s in sections}

    async def exported(self, pages) -> list[tuple[str, str | None]]:
        """Each contents entry's text as shown, and the bookmark it links to."""
        sections, revisions = self.report()
        data = await render_docx(self.document, sections, revisions, user_id=USER, reader=self.reader, pages=pages)
        doc = open_docx(io.BytesIO(data))
        bookmarks = {b.get(qn("w:name")) for b in doc.element.body.iter(qn("w:bookmarkStart"))}
        links = [(p.text, link.get(qn("w:anchor"))) for p in doc.paragraphs for link in p._p.iter(qn("w:hyperlink"))]
        self.assertLessEqual({anchor for _, anchor in links}, bookmarks)
        return links

    async def test_entries_link_to_their_headings_and_give_their_pages(self):
        async def found(data: bytes) -> Mapping[str, int]:
            return {NAMES[0]: 2, NAMES[1]: 7}

        async def nothing(data: bytes) -> Mapping[str, int]:
            return {}

        self.assertEqual(await self.exported(found), [("1 First\t2", NAMES[0]), ("2 Second\t7", NAMES[1])])
        for pages in (nothing, None):
            self.assertEqual(await self.exported(pages), [("1 First", NAMES[0]), ("2 Second", NAMES[1])])

    async def test_the_view_gives_the_word_files_entries_and_pages(self):
        async def found(data: bytes) -> Mapping[str, int]:
            return {NAMES[0]: 2}

        sections, revisions = self.report()
        methods = mock.AsyncMock()
        methods.run.return_value = None
        shown = await contents_view(
            self.document, sections, revisions, user_id=USER, reader=self.reader, methods=methods, pages=found,
            cache=FigureCache(),
        )
        self.assertEqual(shown, {
            "contents": [{"text": "1 First", "level": 1, "page": 2}, {"text": "2 Second", "level": 1, "page": None}],
            "figures": [], "tables": [],
        })

    @unittest.skipUnless(shutil.which("soffice"), "LibreOffice is not installed")
    async def test_libreoffice_finds_the_pages(self):
        entries = await self.exported(layout.page_numbers)
        self.assertEqual(entries[0][0], "1 First\t2")
        self.assertGreater(int(entries[1][0].split("\t")[1]), 2)

    @unittest.skipUnless(shutil.which("soffice"), "LibreOffice is not installed")
    async def test_the_pdfs_contents_and_outline_lead_to_the_pages_the_contents_give(self):
        sections, revisions = self.report()
        data = await render_docx(
            self.document, sections, revisions, user_id=USER, reader=self.reader, pages=layout.page_numbers,
        )
        pages = await layout.page_numbers(data)
        reader = PdfReader(io.BytesIO(await layout.pdf_file(data)))
        expected = [pages[name] for name in NAMES]
        contents = reader.pages[0]
        links = [note.get_object() for note in contents["/Annots"]]
        numbers = {page.indirect_reference.idnum: number for number, page in enumerate(reader.pages, start=1)}
        # An entry's text and its page number may each be a link.
        led = sorted({numbers[link["/Dest"][0].idnum] for link in links if link["/Subtype"] == "/Link"})
        self.assertEqual(led, expected)
        outline = [(item.title, reader.get_destination_page_number(item) + 1) for item in reader.outline]
        self.assertEqual(outline, [("1 First", expected[0]), ("2 Second", expected[1])])
        self.assertEqual(reader.trailer["/Root"]["/PageMode"], "/UseOutlines")
