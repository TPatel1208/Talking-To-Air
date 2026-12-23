"""Run inside the backend image: fails unless its LibreOffice finds the pages of a Word file's bookmarks."""
import asyncio
import io
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from tta_backend.documents.page_numbers import page_numbers

EXPECTED = {"_Toc100000001": 1, "_Toc100000002": 2}

document = Document()
for number, name in enumerate(EXPECTED):
    if number:
        document.add_page_break()
    paragraph = document.add_paragraph(f"Part {number + 1}")
    for tag in ("w:bookmarkStart", "w:bookmarkEnd"):
        mark = OxmlElement(tag)
        mark.set(qn("w:id"), str(number))
        if tag == "w:bookmarkStart":
            mark.set(qn("w:name"), name)
        paragraph._p.append(mark)
data = io.BytesIO()
document.save(data)

found = dict(asyncio.run(page_numbers(data.getvalue())))
if found != EXPECTED:
    sys.exit(f"Word layout gave {found}, not {EXPECTED}")
print(f"Word layout works: {found}")
