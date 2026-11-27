"""Tests for Part A: A1 verification (4 checks + quarantine) and A2 incremental update."""

from pathlib import Path
import shutil

from src.rag.vectorstore import ChromaVectorStore
from src.ragops.data_manager import (
    delete_document,
    ingest_batch,
    load_manifest,
    restore_archived_version,
)
from tests.conftest import DeterministicHashEmbedder


def test_batch_a_and_batch_b_verification_and_incremental_lifecycle(tmp_path: Path):
    embedder = DeterministicHashEmbedder()
    store = ChromaVectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="test_part_a",
        embedder=embedder,
    )
    batch_a = tmp_path / "batch_a"
    shutil.copytree("data/batch_a", batch_a)
    # Remove 148-page PDF here to keep unit test fast while testing all md/sidecar mechanics
    (batch_a / "Lecture 6 AI Engineering.pptx.pdf").unlink()
    (batch_a / "Lecture 6 AI Engineering.pptx.pdf.meta.json").unlink()

    common = dict(
        datalake_dir=tmp_path / "datalake",
        quarantine_dir=tmp_path / "quarantine",
        archive_dir=tmp_path / "archive",
        manifest_path=tmp_path / "manifest.json",
        vector_store=store,
        embedder=embedder,
        embedding_model="test-hash-embedder",
        eval_results_dir=tmp_path / "results",
    )

    rep_a = ingest_batch(docs_dir=batch_a, batch_name="batch_a", **common)
    assert rep_a["counts"]["added"] == 3
    assert rep_a["counts"]["quarantined"] == 0
    assert rep_a["counts"]["chunks_embedded"] > 0

    # Unchanged re-run embeds ZERO chunks
    rep_a2 = ingest_batch(docs_dir=batch_a, batch_name="batch_a_rerun", **common)
    assert rep_a2["counts"]["chunks_embedded"] == 0
    assert rep_a2["counts"]["unchanged"] == 3

    # Batch B with planted problems
    batch_b = tmp_path / "batch_b"
    shutil.copytree("data/batch_b", batch_b)
    rep_b = ingest_batch(docs_dir=batch_b, batch_name="batch_b", **common)
    assert rep_b["counts"]["quarantined"] >= 6
    assert rep_b["counts"]["updated"] >= 1
    assert len(list((tmp_path / "quarantine").iterdir())) >= 6

    # Rollback superseded doc scd_arch_notes from 2.0.0 back to 1.0.0
    rb = restore_archived_version(
        doc_id="scd_arch_notes",
        target_version="1.0.0",
        manifest_path=tmp_path / "manifest.json",
        vector_store=store,
    )
    assert rb["restored_version"] == "1.0.0"
    assert load_manifest(tmp_path / "manifest.json")["active_docs"]["scd_arch_notes"]["version"] == "1.0.0"

    # Delete a doc and prove 0 orphan chunks remain
    del_proof = delete_document(
        doc_id="scd_prompts_notes",
        manifest_path=tmp_path / "manifest.json",
        vector_store=store,
    )
    assert del_proof["zero_orphans"] is True
    assert del_proof["remaining_chunks_by_doc_id"] == 0
