"""Interactive terminal interface for querying the SCD Lecture RAGOps Assistant."""

from __future__ import annotations

import uuid

from src.config import get_settings
from src.rag.cache import SemanticResponseCache
from src.rag.embeddings import SentenceTransformerEmbedder
from src.rag.generator import GeminiGenerator, MockGeminiGenerator
from src.rag.pipeline import RAGPipeline
from src.rag.vectorstore import ChromaVectorStore
from src.ragops.data_manager import ingest_batch
from src.ragops.logging_config import configure_logging, set_request_id
from src.ragops.metrics import MetricsRegistry


def main() -> None:
    """Run an interactive terminal Q&A session."""
    cfg = get_settings()
    configure_logging("WARNING")

    embedder = SentenceTransformerEmbedder(cfg.embedding_model)
    store = ChromaVectorStore(
        persist_dir=cfg.chroma_dir,
        collection_name=cfg.collection_name,
        embedder=embedder,
        host=cfg.chroma_host,
        port=cfg.chroma_port,
    )
    if store.count(active_only=True) == 0:
        print("Vector store is empty. Running verified ingestion from", cfg.docs_dir)
        ingest_batch(
            docs_dir=cfg.docs_dir,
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
        )

    generator = (
        MockGeminiGenerator()
        if cfg.mock_llm
        else GeminiGenerator(
            api_key=cfg.gemini_api_key,
            model=cfg.gemini_model,
            temperature=cfg.temperature,
            max_output_tokens=cfg.max_output_tokens,
        )
    )
    metrics = MetricsRegistry(query_log_path=cfg.traces_path)
    cache = SemanticResponseCache(embedder, similarity_threshold=cfg.cache_similarity_threshold)
    pipeline = RAGPipeline(
        vector_store=store,
        generator=generator,
        metrics=metrics,
        top_k=cfg.top_k,
        min_similarity=cfg.min_similarity,
        embedding_version=cfg.embedding_version,
        collection_version=cfg.collection_version,
        reranker_enabled=cfg.reranker_enabled,
        cache=cache,
        prompt_template_version=cfg.prompt_template_version,
        temperature=cfg.temperature,
        max_output_tokens=cfg.max_output_tokens,
    )

    print("SCD AI Engineering RAGOps Assistant (type 'exit' to quit)\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        tid = str(uuid.uuid4())[:12]
        set_request_id(tid)
        result = pipeline.answer(question)
        cache_tag = " [CACHE HIT]" if result.cache_hit else ""
        print(f"\nAssistant ({result.model}, trace={result.trace_id}{cache_tag}, {result.total_ms:.0f} ms):\n{result.answer}\n")
        if result.citations:
            pages = ", ".join(f"{c.doc_id} v{c.doc_version} p.{c.page} ({c.similarity:.2f})" for c in result.citations)
            print(f"Citations: {pages}\n")


if __name__ == "__main__":
    main()
