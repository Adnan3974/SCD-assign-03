"""Text chunking and verification with deterministic IDs and provenance metadata."""

from dataclasses import dataclass
import hashlib

from src.rag.extractor import PageContent


@dataclass(frozen=True)
class TextChunk:
    """A verified text chunk ready for embedding and vector indexing."""

    chunk_id: str
    doc_id: str
    doc_version: str
    title: str
    source: str
    page: int
    chunk_index: int
    text: str
    char_count: int


def _make_chunk_id(doc_id: str, doc_version: str, page: int, chunk_index: int, text: str) -> str:
    digest = hashlib.sha256(
        f"{doc_id}:{doc_version}:{page}:{chunk_index}:{text}".encode("utf-8")
    ).hexdigest()[:12]
    return f"{doc_id}::v{doc_version}::p{page}::c{chunk_index}::{digest}"


def chunk_pages(
    pages: list[PageContent],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    min_chunk_chars: int = 25,
    *,
    doc_id: str = "doc",
    doc_version: str = "1.0.0",
    title: str = "",
) -> list[TextChunk]:
    """Split extracted pages into overlapping chunks preserving doc_id, version, and page."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    chunks: list[TextChunk] = []
    step = chunk_size - chunk_overlap

    for page in pages:
        text = page.text.strip()
        if len(text) < min_chunk_chars:
            continue

        if len(text) <= chunk_size:
            chunks.append(
                TextChunk(
                    chunk_id=_make_chunk_id(doc_id, doc_version, page.page, 0, text),
                    doc_id=doc_id,
                    doc_version=doc_version,
                    title=title,
                    source=page.source,
                    page=page.page,
                    chunk_index=0,
                    text=text,
                    char_count=len(text),
                )
            )
            continue

        start = 0
        chunk_idx = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                split_at = text.rfind(" ", start + chunk_size // 2, end)
                if split_at > start:
                    end = split_at

            segment = text[start:end].strip()
            if len(segment) >= min_chunk_chars:
                chunks.append(
                    TextChunk(
                        chunk_id=_make_chunk_id(doc_id, doc_version, page.page, chunk_idx, segment),
                        doc_id=doc_id,
                        doc_version=doc_version,
                        title=title,
                        source=page.source,
                        page=page.page,
                        chunk_index=chunk_idx,
                        text=segment,
                        char_count=len(segment),
                    )
                )
                chunk_idx += 1

            if end >= len(text):
                break
            start = max(start + step, end - chunk_overlap)

    return chunks
