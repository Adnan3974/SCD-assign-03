"""FastAPI application entrypoint with RAGOps tracing, guardrails, cache, and probes."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import uuid

from fastapi import FastAPI, HTTPException, Request, Response

from src.api.schemas import AskRequest, AskResponse, CitationSchema, HealthResponse, IngestRequest
from src.config import Settings, get_settings
from src.rag.cache import SemanticResponseCache
from src.rag.embeddings import SentenceTransformerEmbedder
from src.rag.generator import GeminiGenerator, LLMGenerator, MockGeminiGenerator
from src.rag.pipeline import RAGPipeline
from src.rag.vectorstore import ChromaVectorStore
from src.ragops.data_manager import ingest_batch, load_manifest
from src.ragops.logging_config import configure_logging, get_request_id, set_request_id
from src.ragops.metrics import MetricsRegistry

logger = logging.getLogger(__name__)


def build_generator(settings: Settings) -> LLMGenerator:
    """Create the configured LLM generator (Gemini API or offline mock)."""
    if settings.mock_llm:
        return MockGeminiGenerator()
    return GeminiGenerator(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        temperature=settings.temperature,
        max_output_tokens=settings.max_output_tokens,
    )


def create_app(
    settings: Settings | None = None,
    *,
    vector_store: ChromaVectorStore | None = None,
    generator: LLMGenerator | None = None,
    metrics: MetricsRegistry | None = None,
) -> FastAPI:
    """Application factory supporting dependency injection for tests."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        embedder = (
            vector_store._embedder
            if vector_store is not None
            else SentenceTransformerEmbedder(cfg.embedding_model)
        )
        store = vector_store or ChromaVectorStore(
            persist_dir=cfg.chroma_dir,
            collection_name=cfg.collection_name,
            embedder=embedder,
            host=cfg.chroma_host,
            port=cfg.chroma_port,
        )
        metrics_reg = metrics or MetricsRegistry(query_log_path=cfg.traces_path)
        cache = (
            SemanticResponseCache(embedder, similarity_threshold=cfg.cache_similarity_threshold)
            if cfg.cache_enabled
            else None
        )

        app.state.settings = cfg
        app.state.vector_store = store
        app.state.metrics = metrics_reg
        app.state.cache = cache
        app.state.generator = generator
        logger.info(
            "FastAPI RAG service started",
            extra={
                "event": "startup",
                "version": cfg.app_version,
                "collection": cfg.collection_name,
                "collection_version": cfg.collection_version,
            },
        )
        yield
        logger.info("FastAPI RAG service stopped", extra={"event": "shutdown"})

    app = FastAPI(
        title="SCD AI Engineering RAGOps Assistant",
        description="RAGOps-enabled assistant grounded in Lecture 6 and CS4032 Batch A/B corpus.",
        version=cfg.app_version,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:12]
        set_request_id(req_id)
        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    def _get_pipeline() -> RAGPipeline:
        if app.state.generator is None:
            try:
                app.state.generator = build_generator(app.state.settings)
            except ValueError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        cfg_cur: Settings = app.state.settings
        return RAGPipeline(
            vector_store=app.state.vector_store,
            generator=app.state.generator,
            metrics=app.state.metrics,
            top_k=cfg_cur.top_k,
            min_similarity=cfg_cur.min_similarity,
            embedding_version=cfg_cur.embedding_version,
            collection_version=cfg_cur.collection_version,
            reranker_enabled=cfg_cur.reranker_enabled,
            cache=app.state.cache,
            prompt_template_version=cfg_cur.prompt_template_version,
            temperature=cfg_cur.temperature,
            max_output_tokens=cfg_cur.max_output_tokens,
        )

    @app.get("/", tags=["ops"])
    def root():
        """Root info endpoint with links to interactive docs and operational routes."""
        return {
            "service": "SCD AI Engineering RAGOps Assistant",
            "version": app.state.settings.app_version,
            "collection_name": app.state.settings.collection_name,
            "collection_version": app.state.settings.collection_version,
            "docs": "/docs",
            "health": "/health",
            "ready": "/ready",
            "ask": "POST /ask",
            "metrics": "/metrics",
        }

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        """Kubernetes liveness probe."""
        cfg_cur: Settings = app.state.settings
        return HealthResponse(
            status="ok",
            version=cfg_cur.app_version,
            collection_name=cfg_cur.collection_name,
            collection_version=cfg_cur.collection_version,
            embedding_model=cfg_cur.embedding_model,
            embedding_version=cfg_cur.embedding_version,
            mock_llm=cfg_cur.mock_llm,
        )

    @app.get("/ready", tags=["ops"])
    def ready():
        """Kubernetes readiness probe verifying active ChromaDB index availability."""
        chunks_count = app.state.vector_store.count(active_only=True)
        manifest = load_manifest(app.state.settings.manifest_path)
        if chunks_count <= 0:
            raise HTTPException(
                status_code=503,
                detail="Vector store has 0 active chunks. Run the ingestion Job first.",
            )
        return {
            "status": "ready",
            "active_chunks": chunks_count,
            "dataset_version": manifest.get("dataset_version") if manifest else None,
        }

    @app.post("/ask", response_model=AskResponse, tags=["rag"])
    def ask(payload: AskRequest) -> AskResponse:
        """Answer a question grounded in active verified documents."""
        if app.state.vector_store.count(active_only=True) == 0:
            raise HTTPException(
                status_code=503,
                detail="Knowledge base is not indexed yet. Run scripts/ingest.py.",
            )
        pipeline = _get_pipeline()
        try:
            result = pipeline.answer(payload.question, top_k=payload.top_k)
        except Exception as exc:
            app.state.metrics.record_error()
            logger.exception("Failed to answer query", extra={"event": "rag_error"})
            raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

        return AskResponse(
            trace_id=result.trace_id,
            request_id=get_request_id(),
            question=result.question,
            answer=result.answer,
            citations=[
                CitationSchema(
                    doc_id=c.doc_id,
                    doc_version=c.doc_version,
                    source=c.source,
                    page=c.page,
                    similarity=c.similarity,
                    excerpt=c.excerpt,
                )
                for c in result.citations
            ],
            abstained=result.abstained,
            cache_hit=result.cache_hit,
            model=result.model,
            top_similarity=result.top_similarity,
            retrieval_ms=result.retrieval_ms,
            generation_ms=result.generation_ms,
            total_ms=result.total_ms,
            guardrail_actions=result.guardrail_actions,
        )

    @app.post("/ingest", tags=["ops"])
    def ingest(payload: IngestRequest | None = None):
        """Run A1 verification and A2 incremental ingestion (blocked when ALLOW_API_INGEST=false)."""
        cfg_cur: Settings = app.state.settings
        if not cfg_cur.allow_api_ingest:
            raise HTTPException(
                status_code=403,
                detail="API ingestion is disabled; the Kubernetes Ingestion Job is the sole writer.",
            )
        force = payload.force if payload else False
        try:
            return ingest_batch(
                docs_dir=cfg_cur.docs_dir,
                datalake_dir=cfg_cur.datalake_dir,
                quarantine_dir=cfg_cur.quarantine_dir,
                archive_dir=cfg_cur.archive_dir,
                manifest_path=cfg_cur.manifest_path,
                vector_store=app.state.vector_store,
                embedder=app.state.vector_store._embedder,
                embedding_model=cfg_cur.embedding_model,
                chunk_size=cfg_cur.chunk_size,
                chunk_overlap=cfg_cur.chunk_overlap,
                min_chunk_chars=cfg_cur.min_chunk_chars,
                near_dup_threshold=cfg_cur.near_dup_threshold,
                eval_results_dir=cfg_cur.eval_results_dir,
                force=force,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/metrics", tags=["ops"])
    def metrics_endpoint():
        """Expose D3 operational metrics for monitoring and Kubernetes port-forward."""
        snapshot = app.state.metrics.snapshot()
        manifest = load_manifest(app.state.settings.manifest_path)
        snapshot["active_chunks"] = app.state.vector_store.count(active_only=True)
        snapshot["total_stored_chunks"] = app.state.vector_store.count(active_only=False)
        snapshot["dataset_version"] = manifest.get("dataset_version") if manifest else None
        snapshot["collection_name"] = app.state.settings.collection_name
        snapshot["collection_version"] = app.state.settings.collection_version
        return snapshot

    return app


app = create_app()
