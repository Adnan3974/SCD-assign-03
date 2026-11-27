"""Part A: Data Management (A1 Verification + A2 Incremental Update, Archival & Rollback)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np

from src.rag.chunker import chunk_pages
from src.rag.embeddings import Embedder
from src.rag.extractor import ExtractedDocument, extract_document
from src.rag.vectorstore import ChromaVectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckResult:
    """Pass/fail result and reason for one verification check."""

    passed: bool
    reason: str


@dataclass(frozen=True)
class VerificationRecord:
    """Full A1 verification outcome for a single ingested document."""

    filename: str
    doc_id: str
    version: str
    date: str
    content_sha256: str
    page_count: int
    char_count: int
    status: str  # "PASS" | "FAIL"
    checks: dict[str, dict[str, Any]]
    quarantined_to: str | None = None


def _parse_version_tuple(version: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", version or "0")]
    return tuple(nums) if nums else (0,)


def _is_garbled(text: str) -> tuple[bool, str]:
    """Detect empty, replacement-char-heavy, or non-alphanumeric garbled extractions."""
    if not text or not text.strip():
        return True, "Extracted text is empty."
    total = len(text)
    bad_chars = text.count("\ufffd") + sum(1 for ch in text if ord(ch) < 9 or (13 < ord(ch) < 32))
    if bad_chars / total > 0.05:
        return True, f"High control/replacement character ratio ({bad_chars}/{total})."
    alnum = sum(1 for ch in text if ch.isalnum())
    if alnum / total < 0.35:
        return True, f"Low alphanumeric density ({alnum}/{total}); likely garbled binary text."
    return False, "Extraction is readable and well-formed."


def _is_truncated(text: str, min_chars: int = 120) -> tuple[bool, str]:
    """Detect truncated text by marker patterns or abnormally short non-sentence endings."""
    stripped = text.strip()
    if len(stripped) < min_chars:
        return True, f"Document text too short ({len(stripped)} < {min_chars} chars)."
    lowered = stripped.lower()
    if "[truncated" in lowered or lowered.endswith("...") or lowered.endswith("…"):
        return True, "Text ends with explicit truncation marker."
    return False, "Text is complete and untruncated."


def _cosine_sim(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    denom = (np.linalg.norm(va) * np.linalg.norm(vb)) or 1.0
    return float(np.dot(va, vb) / denom)


def verify_document(
    doc: ExtractedDocument,
    *,
    existing_docs: dict[str, dict[str, Any]],
    existing_hashes: dict[str, str],
    existing_vectors: list[tuple[str, list[float]]],
    embedder: Embedder,
    near_dup_threshold: float = 0.85,
) -> tuple[VerificationRecord, list[float] | None]:
    """Run all 4 A1 verification checks (quality, completeness, recency, uniqueness)."""
    # 1. Quality
    if doc.extraction_error:
        q_res = CheckResult(False, f"Extraction failed: {doc.extraction_error}")
    else:
        garbled, g_reason = _is_garbled(doc.full_text)
        q_res = CheckResult(not garbled, g_reason)

    # 2. Completeness
    missing_fields: list[str] = []
    if not doc.source:
        missing_fields.append("source")
    if not doc.title:
        missing_fields.append("title")
    if not doc.date and not doc.version:
        missing_fields.append("date_or_version")
    if doc.page_count <= 0:
        missing_fields.append("page_count")

    if missing_fields:
        c_res = CheckResult(False, f"Missing required metadata: {', '.join(missing_fields)}.")
    elif not q_res.passed:
        c_res = CheckResult(False, "Skipped truncation check because quality failed.")
    else:
        truncated, t_reason = _is_truncated(doc.full_text)
        c_res = CheckResult(not truncated, t_reason)

    # 3. Recency
    r_res = CheckResult(True, "New document or newest known version.")
    if doc.doc_id in existing_docs:
        prev = existing_docs[doc.doc_id]
        prev_ver = _parse_version_tuple(prev.get("version", "0"))
        cur_ver = _parse_version_tuple(doc.version or "0")
        prev_date = prev.get("date", "")
        cur_date = doc.date or ""
        if cur_ver < prev_ver or (cur_ver == prev_ver and cur_date and prev_date and cur_date < prev_date):
            r_res = CheckResult(
                False,
                f"Stale version ({doc.version or doc.date}) is older than active ({prev.get('version')} / {prev_date}).",
            )
        elif cur_ver > prev_ver or (cur_date and prev_date and cur_date > prev_date):
            r_res = CheckResult(
                True,
                f"Newer version ({doc.version or doc.date}) supersedes active ({prev.get('version')} / {prev_date}).",
            )
        else:
            r_res = CheckResult(True, "Matches active version/date.")

    # 4. Uniqueness (exact SHA-256 hash + near-duplicate embedding cosine similarity)
    doc_vec: list[float] | None = None
    u_res = CheckResult(True, "No exact or near-duplicate detected.")
    if q_res.passed and doc.content_sha256:
        dup_of = existing_hashes.get(doc.content_sha256)
        if dup_of and dup_of != doc.doc_id:
            u_res = CheckResult(False, f"Exact duplicate (SHA-256) of '{dup_of}'.")
        else:
            doc_vec = embedder.embed_query(doc.full_text[:2000])
            for other_id, other_vec in existing_vectors:
                if other_id == doc.doc_id:
                    continue
                sim = _cosine_sim(doc_vec, other_vec)
                if sim >= near_dup_threshold:
                    u_res = CheckResult(
                        False,
                        f"Near-duplicate of '{other_id}' (cosine_similarity={sim:.3f} >= {near_dup_threshold}).",
                    )
                    break

    checks = {
        "quality": asdict(q_res),
        "completeness": asdict(c_res),
        "recency": asdict(r_res),
        "uniqueness": asdict(u_res),
    }
    passed_all = all(c["passed"] for c in checks.values())
    record = VerificationRecord(
        filename=doc.filename,
        doc_id=doc.doc_id,
        version=doc.version or "0.0.0",
        date=doc.date,
        content_sha256=doc.content_sha256,
        page_count=doc.page_count,
        char_count=len(doc.full_text),
        status="PASS" if passed_all else "FAIL",
        checks=checks,
    )
    return record, doc_vec


def load_manifest(manifest_path: Path) -> dict[str, Any] | None:
    """Load the data lake manifest if present."""
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Write data lake manifest JSON to disk."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _iter_source_files(docs_dir: Path) -> list[Path]:
    supported = {".pdf", ".md", ".txt"}
    return sorted(
        p for p in docs_dir.iterdir()
        if p.is_file() and p.suffix.lower() in supported and not p.name.endswith(".meta.json")
    )


def ingest_batch(
    *,
    docs_dir: Path,
    datalake_dir: Path,
    quarantine_dir: Path,
    archive_dir: Path,
    manifest_path: Path,
    vector_store: ChromaVectorStore,
    embedder: Embedder,
    embedding_model: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    min_chunk_chars: int = 25,
    near_dup_threshold: float = 0.85,
    eval_results_dir: Path | None = None,
    batch_name: str | None = None,
    sync_deletions: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Run A1 verification and A2 incremental update on a document batch."""
    files = _iter_source_files(docs_dir)
    if not files:
        raise FileNotFoundError(f"No supported documents (.pdf, .md, .txt) found in {docs_dir}")

    datalake_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(manifest_path) or {
        "dataset_version": "v1.0.0",
        "version_number": 0,
        "pipeline_config": {},
        "active_docs": {},
        "archived_docs": [],
    }
    active_docs: dict[str, dict[str, Any]] = manifest.get("active_docs", {})
    archived_docs: list[dict[str, Any]] = manifest.get("archived_docs", [])

    # Build lookup structures from active data lake for uniqueness/recency checks
    existing_hashes: dict[str, str] = {
        meta["content_sha256"]: doc_id
        for doc_id, meta in active_docs.items()
        if meta.get("content_sha256")
    }
    existing_vectors: list[tuple[str, list[float]]] = [
        (doc_id, meta["summary_vector"])
        for doc_id, meta in active_docs.items()
        if meta.get("summary_vector")
    ]

    pipeline_sig = {
        "embedding_model": embedding_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "min_chunk_chars": min_chunk_chars,
    }
    config_changed = bool(manifest.get("pipeline_config")) and manifest["pipeline_config"] != pipeline_sig

    verification_records: list[dict[str, Any]] = []
    chunks_embedded = 0
    docs_added = 0
    docs_updated = 0
    docs_unchanged = 0
    docs_quarantined = 0
    docs_deleted = 0
    superseded_events: list[dict[str, Any]] = []

    seen_doc_ids: set[str] = set()

    for path in files:
        doc = extract_document(path)
        record, doc_vec = verify_document(
            doc,
            existing_docs=active_docs,
            existing_hashes=existing_hashes,
            existing_vectors=existing_vectors,
            embedder=embedder,
            near_dup_threshold=near_dup_threshold,
        )

        if record.status == "FAIL":
            q_dest = quarantine_dir / doc.filename
            shutil.copy2(doc.path, q_dest)
            rec_dict = asdict(record)
            rec_dict["quarantined_to"] = str(q_dest)
            verification_records.append(rec_dict)
            docs_quarantined += 1
            continue

        verification_records.append(asdict(record))
        seen_doc_ids.add(doc.doc_id)

        if doc_vec is None:
            doc_vec = embedder.embed_query(doc.full_text[:2000])

        existing = active_docs.get(doc.doc_id)
        is_unchanged = (
            not force
            and not config_changed
            and existing is not None
            and existing.get("content_sha256") == doc.content_sha256
            and existing.get("version") == record.version
            and vector_store.count_by_doc_id(doc.doc_id, active_only=True) > 0
        )

        if is_unchanged:
            docs_unchanged += 1
            continue

        # Handle update / supersession (A2)
        if existing is not None:
            old_ver = existing.get("version", "0.0.0")
            old_file = Path(existing.get("datalake_path", ""))
            arch_dir = archive_dir / doc.doc_id / f"v{old_ver}"
            arch_dir.mkdir(parents=True, exist_ok=True)
            if old_file.exists():
                shutil.copy2(old_file, arch_dir / old_file.name)

            if old_ver == record.version:
                # Same version edited -> replace only its own chunks
                vector_store.delete_by_doc_id(doc.doc_id)
            else:
                # Newer version -> mark old version archived in Chroma metadata (excluded from retrieval)
                archived_chunks = vector_store.set_doc_version_active(doc.doc_id, old_ver, is_active=False)
                archived_entry = {
                    "doc_id": doc.doc_id,
                    "version": old_ver,
                    "filename": existing.get("filename"),
                    "archive_path": str(arch_dir / old_file.name) if old_file.exists() else "",
                    "chunks_archived": archived_chunks,
                    "archived_at": datetime.now(tz=timezone.utc).isoformat(),
                }
                archived_docs.append(archived_entry)
                superseded_events.append(archived_entry)
            docs_updated += 1
        else:
            docs_added += 1

        # Copy verified doc into data lake and chunk/embed incrementally
        dl_path = datalake_dir / doc.filename
        shutil.copy2(doc.path, dl_path)

        chunks = chunk_pages(
            doc.pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_chars=min_chunk_chars,
            doc_id=doc.doc_id,
            doc_version=record.version,
            title=doc.title,
        )
        embedded = vector_store.upsert_chunks(chunks, doc_hash=doc.content_sha256, is_active=True)
        chunks_embedded += embedded

        active_docs[doc.doc_id] = {
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "title": doc.title,
            "source": doc.source,
            "version": record.version,
            "date": doc.date,
            "page_count": doc.page_count,
            "char_count": len(doc.full_text),
            "content_sha256": doc.content_sha256,
            "datalake_path": str(dl_path),
            "chunk_count": embedded,
            "summary_vector": doc_vec,
            "updated_at": datetime.now(tz=timezone.utc).isoformat(),
        }
        existing_hashes[doc.content_sha256] = doc.doc_id
        existing_vectors = [(d, v) for d, v in existing_vectors if d != doc.doc_id]
        existing_vectors.append((doc.doc_id, doc_vec))

    # Optional deletion sync (A2): remove docs absent from corpus dir
    deleted_proofs: list[dict[str, Any]] = []
    if sync_deletions:
        to_delete = [did for did in list(active_docs.keys()) if did not in seen_doc_ids]
        for did in to_delete:
            proof = delete_document(
                doc_id=did,
                manifest_path=manifest_path,
                vector_store=vector_store,
                active_docs_override=active_docs,
            )
            deleted_proofs.append(proof)
            docs_deleted += 1

    version_num = int(manifest.get("version_number", 0)) + (1 if chunks_embedded > 0 or docs_deleted > 0 else 0)
    if version_num == 0:
        version_num = 1

    updated_manifest = {
        "dataset_version": f"v1.{version_num}.0",
        "version_number": version_num,
        "updated_at": datetime.now(tz=timezone.utc).isoformat(),
        "pipeline_config": pipeline_sig,
        "total_active_chunks": vector_store.count(active_only=True),
        "total_stored_chunks": vector_store.count(active_only=False),
        "active_docs": active_docs,
        "archived_docs": archived_docs,
    }
    save_manifest(manifest_path, updated_manifest)

    report = {
        "batch": batch_name or docs_dir.name,
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "dataset_version": updated_manifest["dataset_version"],
        "counts": {
            "files_scanned": len(files),
            "passed": len(files) - docs_quarantined,
            "quarantined": docs_quarantined,
            "added": docs_added,
            "updated": docs_updated,
            "unchanged": docs_unchanged,
            "deleted": docs_deleted,
            "chunks_embedded": chunks_embedded,
            "total_active_chunks": updated_manifest["total_active_chunks"],
            "total_stored_chunks": updated_manifest["total_stored_chunks"],
        },
        "superseded_versions": superseded_events,
        "deleted_proofs": deleted_proofs,
        "verification_results": verification_records,
    }

    if eval_results_dir is not None:
        eval_results_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        rpath = eval_results_dir / f"verification_{report['batch']}_{ts}.json"
        rpath.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["report_file"] = str(rpath)

    logger.info(
        "Batch ingestion finished",
        extra={
            "event": "batch_ingest",
            "batch": report["batch"],
            "chunks_embedded": chunks_embedded,
            "quarantined": docs_quarantined,
        },
    )
    return report


def delete_document(
    *,
    doc_id: str,
    manifest_path: Path,
    vector_store: ChromaVectorStore,
    active_docs_override: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Delete a document from data lake + vector store and prove 0 orphan chunks remain."""
    manifest = load_manifest(manifest_path) or {"active_docs": {}}
    active_docs = active_docs_override if active_docs_override is not None else manifest.get("active_docs", {})

    removed_meta = active_docs.pop(doc_id, None)
    if removed_meta and removed_meta.get("datalake_path"):
        dl_file = Path(removed_meta["datalake_path"])
        if dl_file.exists():
            dl_file.unlink()

    removed_chunks = vector_store.delete_by_doc_id(doc_id)
    remaining_chunks = vector_store.count_by_doc_id(doc_id)

    if active_docs_override is None:
        manifest["active_docs"] = active_docs
        manifest["total_active_chunks"] = vector_store.count(active_only=True)
        manifest["total_stored_chunks"] = vector_store.count(active_only=False)
        save_manifest(manifest_path, manifest)

    return {
        "doc_id": doc_id,
        "removed_chunks": removed_chunks,
        "remaining_chunks_by_doc_id": remaining_chunks,
        "zero_orphans": remaining_chunks == 0,
    }


def restore_archived_version(
    *,
    doc_id: str,
    target_version: str,
    manifest_path: Path,
    vector_store: ChromaVectorStore,
) -> dict[str, Any]:
    """Rollback demo (A2): reactivate an archived version and exclude the newer version via metadata."""
    manifest = load_manifest(manifest_path)
    if not manifest:
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    active_docs = manifest.get("active_docs", {})
    current = active_docs.get(doc_id)
    if not current:
        raise ValueError(f"Document '{doc_id}' is not in active_docs.")

    current_version = current["version"]
    deactivated = vector_store.set_doc_version_active(doc_id, current_version, is_active=False)
    reactivated = vector_store.set_doc_version_active(doc_id, target_version, is_active=True)
    if reactivated == 0:
        # Undo deactivation if target version wasn't found in vector store
        vector_store.set_doc_version_active(doc_id, current_version, is_active=True)
        raise ValueError(f"Archived version '{target_version}' for '{doc_id}' not found in vector store.")

    current["version"] = target_version
    current["chunk_count"] = reactivated
    current["restored_from_version"] = current_version
    current["updated_at"] = datetime.now(tz=timezone.utc).isoformat()
    manifest["total_active_chunks"] = vector_store.count(active_only=True)
    save_manifest(manifest_path, manifest)

    return {
        "doc_id": doc_id,
        "previous_active_version": current_version,
        "restored_version": target_version,
        "chunks_deactivated": deactivated,
        "chunks_reactivated": reactivated,
        "active_chunks_for_doc": vector_store.count_by_doc_id(doc_id, active_only=True),
    }


def ingest_documents(
    *,
    docs_dir: Path,
    manifest_path: Path,
    vector_store: ChromaVectorStore,
    embedding_model: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    min_chunk_chars: int = 25,
    force: bool = False,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Convenience wrapper preserving compatibility with API /ingest endpoint."""
    emb = embedder or vector_store._embedder
    return ingest_batch(
        docs_dir=docs_dir,
        datalake_dir=docs_dir.parent / "datalake",
        quarantine_dir=docs_dir.parent / "quarantine",
        archive_dir=docs_dir.parent / "archive",
        manifest_path=manifest_path,
        vector_store=vector_store,
        embedder=emb,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_chars=min_chunk_chars,
        force=force,
    )
