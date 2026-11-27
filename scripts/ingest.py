"""Part A CLI: verify documents (A1), run incremental updates (A2), delete, or rollback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.rag.embeddings import SentenceTransformerEmbedder
from src.rag.vectorstore import ChromaVectorStore
from src.ragops.data_manager import delete_document, ingest_batch, restore_archived_version
from src.ragops.logging_config import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Part A: Verified ingestion, incremental update, deletion, and rollback.")
    parser.add_argument("--dir", type=Path, default=None, help="Batch directory to ingest (default: DOCS_DIR).")
    parser.add_argument("--batch-name", type=str, default=None, help="Label for verification report.")
    parser.add_argument("--force", action="store_true", help="Force re-embedding even if unchanged.")
    parser.add_argument("--sync-deletions", action="store_true", help="Delete docs missing from --dir.")
    parser.add_argument("--delete-doc", type=str, default=None, help="Delete a specific doc_id and prove 0 orphans.")
    parser.add_argument(
        "--restore",
        nargs=2,
        metavar=("DOC_ID", "VERSION"),
        default=None,
        help="Rollback a superseded doc_id to an archived version.",
    )
    args = parser.parse_args()

    cfg = get_settings()
    configure_logging(cfg.log_level)

    embedder = SentenceTransformerEmbedder(cfg.embedding_model)
    store = ChromaVectorStore(
        persist_dir=cfg.chroma_dir,
        collection_name=cfg.collection_name,
        embedder=embedder,
        host=cfg.chroma_host,
        port=cfg.chroma_port,
    )

    if args.delete_doc:
        res = delete_document(
            doc_id=args.delete_doc,
            manifest_path=cfg.manifest_path,
            vector_store=store,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.restore:
        doc_id, target_ver = args.restore
        res = restore_archived_version(
            doc_id=doc_id,
            target_version=target_ver,
            manifest_path=cfg.manifest_path,
            vector_store=store,
        )
        print(json.dumps(res, indent=2))
        return 0

    target_dir = args.dir or cfg.docs_dir
    report = ingest_batch(
        docs_dir=target_dir,
        datalake_dir=cfg.datalake_dir,
        quarantine_dir=cfg.quarantine_dir,
        archive_dir=cfg.archive_dir,
        manifest_path=cfg.manifest_path,
        vector_store=store,
        embedder=embedder,
        embedding_model=cfg.embedding_model,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        min_chunk_chars=cfg.min_chunk_chars,
        near_dup_threshold=cfg.near_dup_threshold,
        eval_results_dir=cfg.eval_results_dir,
        batch_name=args.batch_name,
        sync_deletions=args.sync_deletions,
        force=args.force,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
