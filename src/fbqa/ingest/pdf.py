"""Turn a PDF into page-tagged chunks.

Design rule: a chunk never crosses a page boundary. So every chunk has exactly one
page number, and a citation to a chunk is a citation to one page.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from fbqa import config


@dataclass
class Chunk:
    doc_name: str
    page: int  # 0-indexed
    chunk_index: int
    text: str


def clean_page_text(text: str) -> str:
    """Collapse runs of spaces, strip each line, drop empty lines. Keep line breaks:
    in financial tables, one line is often one cell, and line order carries the row.
    NUL bytes are removed: some PDFs contain them, and Postgres text cannot store them."""
    text = text.replace("\x00", "")
    lines =(re.sub(r"[ \t ]+", " ", ln).strip() for ln in text.splitlines())
    return "\n".join(ln for ln in lines if ln)


def split_text(text: str, size: int = config.CHUNK_CHARS, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split text into windows of about `size` characters that overlap by `overlap`.
    Each cut moves back to the nearest line break or space, so no word is cut in half."""
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    if len(text) <= size:
        return [text] if text else []
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start + size // 2, end), text.rfind(" ", start + size // 2, end))
            if cut > start:
                end = cut
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        # Start the next window at a word boundary.
        while start < end and not text[start - 1].isspace():
            start += 1
    return [c for c in out if c]


def page_texts(path: Path) -> list[str]:
    """Cleaned text of every page, in order."""
    with pymupdf.open(path) as doc:
        return [clean_page_text(page.get_text()) for page in doc]


def chunk_pdf(path: Path) -> tuple[list[str], list[Chunk]]:
    """Returns (page texts, chunks)."""
    pages = page_texts(path)
    chunks = [Chunk(path.stem, page_no, i, piece)
              for page_no, text in enumerate(pages)
              for i, piece in enumerate(split_text(text))]
    return pages, chunks
