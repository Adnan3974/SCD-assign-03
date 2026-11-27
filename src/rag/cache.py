"""Semantic + exact response cache for the RAG pipeline (Lecture 10)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

from src.rag.embeddings import Embedder


@dataclass
class CachedEntry:
    """Cached grounded answer keyed by query embedding and metadata."""

    question: str
    vector: list[float]
    answer: str
    citations: list[dict[str, Any]]
    abstained: bool
    model: str
    collection_version: str
    created_at: float


class SemanticResponseCache:
    """In-memory semantic cache matching queries above cosine similarity threshold."""

    def __init__(self, embedder: Embedder, similarity_threshold: float = 0.92) -> None:
        self._embedder = embedder
        self._threshold = similarity_threshold
        self._entries: list[CachedEntry] = []

    def clear(self) -> None:
        self._entries.clear()

    def lookup(
        self,
        question: str,
        *,
        collection_version: str,
        model: str,
        query_vector: list[float] | None = None,
    ) -> tuple[CachedEntry | None, float]:
        """Return matching cached entry and similarity if >= threshold."""
        if not self._entries:
            return None, 0.0

        q_vec = query_vector or self._embedder.embed_query(question)
        q_norm = math.sqrt(sum(x * x for x in q_vec)) or 1.0

        best_entry: CachedEntry | None = None
        best_sim = 0.0
        for entry in self._entries:
            if entry.collection_version != collection_version or entry.model != model:
                continue
            dot = sum(a * b for a, b in zip(q_vec, entry.vector))
            e_norm = math.sqrt(sum(x * x for x in entry.vector)) or 1.0
            sim = dot / (q_norm * e_norm)
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self._threshold:
            return best_entry, round(best_sim, 4)
        return None, round(best_sim, 4)

    def store(
        self,
        *,
        question: str,
        answer: str,
        citations: list[dict[str, Any]],
        abstained: bool,
        model: str,
        collection_version: str,
        query_vector: list[float] | None = None,
    ) -> None:
        """Store only non-abstained grounded answers in cache (Lecture 10 rule)."""
        if abstained:
            return
        vec = query_vector or self._embedder.embed_query(question)
        self._entries.append(
            CachedEntry(
                question=question,
                vector=vec,
                answer=answer,
                citations=citations,
                abstained=abstained,
                model=model,
                collection_version=collection_version,
                created_at=time.time(),
            )
        )
