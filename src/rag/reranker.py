"""Lightweight hybrid reranker combining vector similarity and query term overlap."""

from __future__ import annotations

import re

from src.rag.vectorstore import RetrievedChunk

_STOPWORDS = frozenset(
    {"what", "is", "are", "the", "a", "an", "in", "of", "to", "for", "and", "or", "how", "why", "do", "does"}
)


def _keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}


def rerank_chunks(query: str, chunks: list[RetrievedChunk], weight_lexical: float = 0.20) -> list[RetrievedChunk]:
    """Rerank retrieved chunks using weighted vector similarity + lexical keyword overlap."""
    if len(chunks) <= 1:
        return chunks

    q_terms = _keywords(query)
    if not q_terms:
        return chunks

    def score(chunk: RetrievedChunk) -> float:
        c_terms = _keywords(chunk.text)
        overlap = len(q_terms.intersection(c_terms)) / len(q_terms)
        return (1.0 - weight_lexical) * chunk.similarity + weight_lexical * overlap

    return sorted(chunks, key=score, reverse=True)
