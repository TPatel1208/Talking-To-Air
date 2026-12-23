"""The page each bookmark of a Word file is on, from laying the file out with LibreOffice.

A Word file does not hold where its pages break. LibreOffice, installed in the
backend's image with fonts of Calibri's and Cambria's widths, lays it out as a
PDF whose named destinations are the file's bookmarks. Where it is missing,
fails or takes too long there are no page numbers, and the contents are
written without them.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
import re
import shutil
import signal
import sys
import tempfile
import zipfile
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)

# How long a caller waits for its pages, its turn included, before going on without them.
LAYOUT_SECONDS = 60.0
_KEPT_FILES = 256
_PROGRAM = "soffice"
_FILTER = 'pdf:writer_pdf_Export:{"ExportBookmarksToPDFDestination":{"type":"boolean","value":"true"}}'
# LibreOffice writes a name's punctuation as its code, "_Toc1" as "/5FToc1".
_ESCAPED = re.compile(r"[/#]([0-9A-Fa-f]{2})")
# Layouts run one at a time: each holds a few hundred megabytes while it runs.
_one_at_a_time = asyncio.Semaphore(1)
# The pages of files laid out lately, by the digest of what each holds.
_known: OrderedDict[str, Mapping[str, int]] = OrderedDict()

PageNumbers = Callable[[bytes], Awaitable[Mapping[str, int]]]


def bookmark_pages(pdf: bytes) -> dict[str, int]:
    """The page, from 1, of each named destination of ``pdf``."""
    reader = PdfReader(io.BytesIO(pdf))
    found: dict[str, int] = {}
    for name, destination in reader.named_destinations.items():
        page = reader.get_destination_page_number(destination)
        if page is not None and page >= 0:
            found[_ESCAPED.sub(lambda m: chr(int(m[1], 16)), str(name))] = page + 1
    return found


def _digest(docx: bytes) -> str:
    """Of the file's parts, not its bytes, which hold the time it was written."""
    digest = hashlib.sha256()
    with zipfile.ZipFile(io.BytesIO(docx)) as parts:
        for name in sorted(parts.namelist()):
            digest.update(hashlib.sha256(name.encode()).digest() + hashlib.sha256(parts.read(name)).digest())
    return digest.hexdigest()


def _stop(process: asyncio.subprocess.Process) -> None:
    """Kill the process and those it started: ``soffice`` only starts the program that does the work."""
    try:
        if sys.platform == "win32":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


async def _pdf(docx: bytes, program: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="layout-", ignore_cleanup_errors=True) as folder:
        source = Path(folder) / "document.docx"
        await asyncio.to_thread(source.write_bytes, docx)
        # A profile and temporary files of its own, so runs share nothing and leave nothing behind.
        process = await asyncio.create_subprocess_exec(
            program, f"-env:UserInstallation={(Path(folder) / 'profile').as_uri()}", "--headless", "--norestore",
            "--convert-to", _FILTER, "--outdir", folder, str(source),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL, start_new_session=True,
            env={**os.environ, "TMPDIR": folder},
        )
        try:
            await process.wait()
        finally:
            if process.returncode is None:
                _stop(process)
                await process.wait()
        return await asyncio.to_thread((Path(folder) / "document.pdf").read_bytes)


async def page_numbers(docx: bytes) -> Mapping[str, int]:
    """The page each of the file's bookmarks is on, by name; empty when the file could not be laid out."""
    program = shutil.which(_PROGRAM)
    if program is None:
        logger.warning("document_layout_unavailable")
        return {}
    try:
        key = await asyncio.to_thread(_digest, docx)
        async with asyncio.timeout(LAYOUT_SECONDS), _one_at_a_time:
            if key not in _known:
                _known[key] = await asyncio.to_thread(bookmark_pages, await _pdf(docx, program))
                if len(_known) > _KEPT_FILES:
                    _known.popitem(last=False)
            _known.move_to_end(key)
            return _known[key]
    except Exception as exc:
        logger.warning("document_layout_failed", extra={"_error": type(exc).__name__})
        return {}


__all__ = ["PageNumbers", "bookmark_pages", "page_numbers"]
