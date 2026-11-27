"""Unit tests for document extraction and text chunking."""

from pathlib import Path

import pytest

from src.rag.chunker import chunk_pages
from src.rag.extractor import PageContent, extract_document, extract_pdf_pages


def test_chunk_pages_preserves_short_page():
    pages = [PageContent(source="doc.pdf", page=4, text="LLMs are stateless functions.", char_count=29)]
    chunks = chunk_pages(
        pages, chunk_size=500, chunk_overlap=100, min_chunk_chars=10, doc_id="d1", doc_version="1.0.0"
    )
    assert len(chunks) == 1
    assert chunks[0].page == 4
    assert chunks[0].doc_id == "d1"


def test_chunk_pages_splits_long_page_with_overlap():
    text = " ".join(f"word{i}" for i in range(150))
    pages = [PageContent(source="doc.pdf", page=12, text=text, char_count=len(text))]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=40, min_chunk_chars=20)
    assert len(chunks) >= 4
    assert all(c.page == 12 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunk_pages_rejects_invalid_overlap():
    pages = [PageContent(source="doc.pdf", page=1, text="hello world enough text", char_count=23)]
    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=100, chunk_overlap=100)


def test_extract_lecture_pdf_and_metadata():
    pdf_path = Path("data/batch_a/Lecture 6 AI Engineering.pptx.pdf")
    pages = extract_pdf_pages(pdf_path)
    assert len(pages) == 148
    doc = extract_document(pdf_path)
    assert doc.doc_id == "lec06_ai_eng"
    assert doc.version == "1.0.0"
    assert doc.extraction_error is None
