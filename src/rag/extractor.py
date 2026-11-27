"""Document text and metadata extraction for PDF, Markdown, and text files."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import pymupdf


@dataclass(frozen=True)
class PageContent:
    """Extracted text and metadata for a single page."""

    source: str
    page: int
    text: str
    char_count: int


@dataclass(frozen=True)
class ExtractedDocument:
    """Extracted document content paired with provenance metadata."""

    path: Path
    filename: str
    doc_id: str
    source: str
    title: str
    version: str
    date: str
    page_count: int
    pages: list[PageContent]
    full_text: str
    content_sha256: str
    extraction_error: str | None = None


def _clean_text(raw: str) -> str:
    """Normalize horizontal whitespace and blank lines."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """Parse optional YAML-style frontmatter from Markdown or text files."""
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta: dict[str, str] = {}
    for line in parts[1].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, parts[2].strip()


def _load_sidecar_meta(doc_path: Path) -> dict[str, Any]:
    """Load optional `<filename>.meta.json` sidecar metadata if present."""
    sidecar = Path(f"{doc_path}.meta.json")
    if sidecar.exists():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    return {}


def extract_pdf_pages(pdf_path: Path) -> list[PageContent]:
    """Extract cleaned text page by page from a PDF file using PyMuPDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: list[PageContent] = []
    with pymupdf.open(pdf_path) as doc:
        if doc.page_count == 0:
            raise ValueError(f"PDF has 0 pages: {pdf_path}")
        for idx in range(doc.page_count):
            raw_text = doc[idx].get_text("text") or ""
            cleaned = _clean_text(raw_text)
            pages.append(
                PageContent(
                    source=pdf_path.name,
                    page=idx + 1,
                    text=cleaned,
                    char_count=len(cleaned),
                )
            )
    return pages


def extract_document(doc_path: Path) -> ExtractedDocument:
    """Extract text and metadata from PDF, Markdown, or TXT documents."""
    if not doc_path.exists():
        raise FileNotFoundError(f"Document not found: {doc_path}")

    meta: dict[str, Any] = _load_sidecar_meta(doc_path)
    pages: list[PageContent] = []
    extraction_error: str | None = None

    try:
        suffix = doc_path.suffix.lower()
        if suffix == ".pdf":
            pages = extract_pdf_pages(doc_path)
            with pymupdf.open(doc_path) as pdf_doc:
                pdf_meta = pdf_doc.metadata or {}
            if "title" not in meta and pdf_meta.get("title"):
                meta["title"] = str(pdf_meta["title"]).strip()
        elif suffix in {".md", ".txt"}:
            raw = doc_path.read_text(encoding="utf-8", errors="replace")
            fm, body = _parse_frontmatter(raw)
            meta = {**fm, **meta}
            cleaned = _clean_text(body)
            if cleaned:
                pages = [
                    PageContent(
                        source=doc_path.name,
                        page=1,
                        text=cleaned,
                        char_count=len(cleaned),
                    )
                ]
        else:
            extraction_error = f"Unsupported file extension: {suffix}"
    except Exception as exc:
        extraction_error = f"{type(exc).__name__}: {exc}"

    full_text = "\n\n".join(p.text for p in pages if p.text).strip()
    content_sha256 = hashlib.sha256(full_text.encode("utf-8")).hexdigest() if full_text else ""

    return ExtractedDocument(
        path=doc_path,
        filename=doc_path.name,
        doc_id=str(meta.get("doc_id") or doc_path.stem),
        source=str(meta.get("source") or ""),
        title=str(meta.get("title") or ""),
        version=str(meta.get("version") or ""),
        date=str(meta.get("date") or ""),
        page_count=len(pages),
        pages=pages,
        full_text=full_text,
        content_sha256=content_sha256,
        extraction_error=extraction_error,
    )
