"""ChromaDB vector store supporting local persistence and Kubernetes StatefulSet HTTP mode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from src.rag.chunker import TextChunk
from src.rag.embeddings import Embedder


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved document chunk with provenance metadata and similarity score."""

    chunk_id: str
    doc_id: str
    doc_version: str
    text: str
    source: str
    page: int
    similarity: float
    is_active: bool = True


class ChromaVectorStore:
    """ChromaDB collection wrapper supporting incremental updates, archival, and metadata filtering."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str,
        embedder: Embedder,
        *,
        host: str = "",
        port: int = 8000,
    ) -> None:
        self._persist_dir = Path(persist_dir)
        self._collection_name = collection_name
        self._embedder = embedder
        if host:
            self._client = chromadb.HttpClient(host=host, port=port)
        else:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self._persist_dir))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        """Delete and recreate the collection."""
        try:
            self._client.delete_collection(name=self._collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection()

    def count(self, active_only: bool = False) -> int:
        """Return total (or active-only) indexed chunks in ChromaDB."""
        if not active_only:
            return int(self._collection.count())
        res = self._collection.get(where={"is_active": True}, include=[])
        return len(res["ids"])

    def count_by_doc_id(self, doc_id: str, active_only: bool = False) -> int:
        """Count chunks belonging to a given doc_id (proving zero orphans on deletion)."""
        where: dict[str, Any] = (
            {"$and": [{"doc_id": doc_id}, {"is_active": True}]}
            if active_only
            else {"doc_id": doc_id}
        )
        res = self._collection.get(where=where, include=[])
        return len(res["ids"])

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all chunks for a doc_id and return how many were removed."""
        res = self._collection.get(where={"doc_id": doc_id}, include=[])
        ids = res["ids"]
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def set_doc_version_active(self, doc_id: str, doc_version: str, is_active: bool) -> int:
        """Toggle metadata `is_active` for a specific doc_id + doc_version (archive/restore)."""
        res = self._collection.get(
            where={"$and": [{"doc_id": doc_id}, {"doc_version": doc_version}]},
            include=["metadatas"],
        )
        ids = res["ids"]
        metas = res["metadatas"]
        if not ids:
            return 0
        updated_metas = [{**m, "is_active": is_active} for m in metas]
        self._collection.update(ids=ids, metadatas=updated_metas)
        return len(ids)

    def upsert_chunks(
        self,
        chunks: list[TextChunk],
        doc_hash: str,
        batch_size: int = 64,
        is_active: bool = True,
    ) -> int:
        """Embed and upsert chunks into ChromaDB with provenance metadata."""
        if not chunks:
            return 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.text for c in batch]
            embeddings = self._embedder.embed_documents(texts)
            metadatas: list[dict[str, Any]] = [
                {
                    "doc_id": c.doc_id,
                    "doc_version": c.doc_version,
                    "title": c.title,
                    "source": c.source,
                    "page": c.page,
                    "chunk_index": c.chunk_index,
                    "doc_hash": doc_hash,
                    "is_active": is_active,
                }
                for c in batch
            ]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
        return len(chunks)

    def query(
        self,
        question: str,
        top_k: int = 5,
        *,
        include_archived: bool = False,
        extra_filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k active chunks for a user question."""
        total = self.count(active_only=not include_archived)
        if total == 0:
            return []

        q_vec = self._embedder.embed_query(question)
        n_results = min(top_k, total)

        clauses: list[dict[str, Any]] = []
        if not include_archived:
            clauses.append({"is_active": True})
        if extra_filters:
            for k, v in extra_filters.items():
                clauses.append({k: v})

        where: dict[str, Any] | None = None
        if len(clauses) == 1:
            where = clauses[0]
        elif len(clauses) > 1:
            where = {"$and": clauses}

        res = self._collection.query(
            query_embeddings=[q_vec],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        distances = res["distances"][0]

        results: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, distances):
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=str(meta.get("doc_id", "unknown")),
                    doc_version=str(meta.get("doc_version", "1.0.0")),
                    text=doc,
                    source=str(meta.get("source", "unknown")),
                    page=int(meta.get("page", 0)),
                    similarity=round(similarity, 4),
                    is_active=bool(meta.get("is_active", True)),
                )
            )
        return results
