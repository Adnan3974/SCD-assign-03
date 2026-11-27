"""End-to-end RAG pipeline with guardrails, reranking, caching, and full D1 tracing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import logging
import time
import uuid
from typing import Any

from src.rag.cache import SemanticResponseCache
from src.rag.generator import ABSTENTION_TEXT, LLMGenerator, build_prompt_bundle
from src.rag.reranker import rerank_chunks
from src.rag.vectorstore import ChromaVectorStore, RetrievedChunk
from src.ragops.guardrails import apply_output_rail, apply_retrieval_rail, check_input_rail
from src.ragops.logging_config import get_request_id
from src.ragops.metrics import MetricsRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Citation:
    """Source citation attached to an assistant response."""

    doc_id: str
    doc_version: str
    source: str
    page: int
    similarity: float
    excerpt: str


@dataclass(frozen=True)
class RAGAnswer:
    """Complete structured output from the RAG pipeline."""

    trace_id: str
    question: str
    answer: str
    citations: list[Citation]
    abstained: bool
    cache_hit: bool
    model: str
    top_similarity: float
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    guardrail_actions: list[dict[str, Any]]


class RAGPipeline:
    """Coordinates guardrails, semantic cache, retrieval, reranking, generation, and D1 tracing."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        generator: LLMGenerator,
        metrics: MetricsRegistry,
        *,
        top_k: int = 5,
        min_similarity: float = 0.35,
        embedding_version: str = "1.0.0",
        collection_version: str = "1.0.0",
        reranker_enabled: bool = True,
        cache: SemanticResponseCache | None = None,
        prompt_template_version: str = "v1",
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> None:
        self._store = vector_store
        self._generator = generator
        self._metrics = metrics
        self._top_k = top_k
        self._min_similarity = min_similarity
        self._embedding_version = embedding_version
        self._collection_version = collection_version
        self._reranker_enabled = reranker_enabled
        self._cache = cache
        self._prompt_template_version = prompt_template_version
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens

    def answer(self, question: str, top_k: int | None = None) -> RAGAnswer:
        """Process a query end-to-end and emit a complete D1 JSON trace record."""
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Question must not be empty.")

        t_start = time.perf_counter()
        trace_id = get_request_id()
        if not trace_id or trace_id == "-":
            trace_id = str(uuid.uuid4())[:12]

        k = top_k or self._top_k
        guardrail_actions: list[dict[str, Any]] = []
        filters_applied = {"is_active": True}

        # 1. Input Rail
        t_guard_start = time.perf_counter()
        input_ok, input_action = check_input_rail(cleaned_q)
        guardrail_actions.append(input_action.to_dict())
        guardrail_ms = (time.perf_counter() - t_guard_start) * 1000.0

        if not input_ok:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            blocked_msg = "Request blocked by input safety guardrail due to prompt-injection attempt."
            trace_rec = self._build_trace(
                trace_id=trace_id,
                question=cleaned_q,
                rewritten_query=cleaned_q,
                chunks=[],
                reranked_order=[],
                filters_applied=filters_applied,
                prompt_bundle={"prompt_hash": "", "full_prompt": "", "context_block": ""},
                model=self._generator.model_name,
                response_text=blocked_msg,
                citations=[],
                abstained=True,
                cache_hit=False,
                guardrail_actions=guardrail_actions,
                latencies={
                    "embedding": 0.0,
                    "retrieval": 0.0,
                    "rerank": 0.0,
                    "guardrail": round(guardrail_ms, 2),
                    "generation": 0.0,
                    "total": round(total_ms, 2),
                },
            )
            self._emit_trace(trace_rec)
            return RAGAnswer(
                trace_id=trace_id,
                question=cleaned_q,
                answer=blocked_msg,
                citations=[],
                abstained=True,
                cache_hit=False,
                model=self._generator.model_name,
                top_similarity=0.0,
                retrieval_ms=0.0,
                generation_ms=0.0,
                total_ms=round(total_ms, 2),
                guardrail_actions=guardrail_actions,
            )

        # 2. Embed query once for cache lookup & retrieval timing
        t_emb_start = time.perf_counter()
        q_vec = self._store._embedder.embed_query(cleaned_q)
        embedding_ms = (time.perf_counter() - t_emb_start) * 1000.0

        # 3. Semantic Cache lookup
        if self._cache is not None:
            hit, cache_sim = self._cache.lookup(
                cleaned_q,
                collection_version=self._collection_version,
                model=self._generator.model_name,
                query_vector=q_vec,
            )
            if hit is not None:
                total_ms = (time.perf_counter() - t_start) * 1000.0
                cits = [Citation(**c) for c in hit.citations]
                trace_rec = self._build_trace(
                    trace_id=trace_id,
                    question=cleaned_q,
                    rewritten_query=cleaned_q,
                    chunks=[],
                    reranked_order=[],
                    filters_applied=filters_applied,
                    prompt_bundle={"prompt_hash": "cache_hit", "full_prompt": "", "context_block": ""},
                    model=hit.model,
                    response_text=hit.answer,
                    citations=[asdict(c) for c in cits],
                    abstained=hit.abstained,
                    cache_hit=True,
                    guardrail_actions=guardrail_actions,
                    latencies={
                        "embedding": round(embedding_ms, 2),
                        "retrieval": 0.0,
                        "rerank": 0.0,
                        "guardrail": round(guardrail_ms, 2),
                        "generation": 0.0,
                        "total": round(total_ms, 2),
                    },
                    top_similarity=cache_sim,
                )
                self._emit_trace(trace_rec)
                return RAGAnswer(
                    trace_id=trace_id,
                    question=cleaned_q,
                    answer=hit.answer,
                    citations=cits,
                    abstained=hit.abstained,
                    cache_hit=True,
                    model=hit.model,
                    top_similarity=cache_sim,
                    retrieval_ms=0.0,
                    generation_ms=0.0,
                    total_ms=round(total_ms, 2),
                    guardrail_actions=guardrail_actions,
                )

        # 4. Retrieval from ChromaDB (only active non-archived versions via metadata filter)
        t_ret_start = time.perf_counter()
        chunks: list[RetrievedChunk] = self._store.query(cleaned_q, top_k=k, include_archived=False)
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        top_similarity = chunks[0].similarity if chunks else 0.0

        # 5. Retrieval Rail (filter out chunks containing prompt injections)
        t_rguard_start = time.perf_counter()
        safe_chunks, ret_actions = apply_retrieval_rail(chunks)
        guardrail_actions.extend(a.to_dict() for a in ret_actions)
        guardrail_ms += (time.perf_counter() - t_rguard_start) * 1000.0

        # 6. Reranking
        t_rerank_start = time.perf_counter()
        ordered_chunks = rerank_chunks(cleaned_q, safe_chunks) if self._reranker_enabled else safe_chunks
        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0
        reranked_order = [c.chunk_id for c in ordered_chunks]

        # 7. Similarity threshold gate + Prompt construction + Generation
        relevant_chunks = [c for c in ordered_chunks if c.similarity >= self._min_similarity]
        prompt_bundle = (
            build_prompt_bundle(cleaned_q, relevant_chunks, prompt_version=self._prompt_template_version)
            if relevant_chunks
            else {"prompt_hash": "", "full_prompt": "", "context_block": ""}
        )

        t_gen_start = time.perf_counter()
        if not relevant_chunks:
            gen_answer = ABSTENTION_TEXT
            abstained = True
            model_name = self._generator.model_name
        else:
            gen_result = self._generator.generate(
                cleaned_q,
                relevant_chunks,
                prompt_version=self._prompt_template_version,
            )
            gen_answer = gen_result.answer
            abstained = gen_result.abstained
            model_name = gen_result.model

            # Output Rail
            t_oguard_start = time.perf_counter()
            gen_answer, out_action = apply_output_rail(gen_answer)
            guardrail_actions.append(out_action.to_dict())
            if out_action.action == "block":
                abstained = True
            guardrail_ms += (time.perf_counter() - t_oguard_start) * 1000.0

        generation_ms = (time.perf_counter() - t_gen_start) * 1000.0

        citations = (
            []
            if abstained
            else [
                Citation(
                    doc_id=c.doc_id,
                    doc_version=c.doc_version,
                    source=c.source,
                    page=c.page,
                    similarity=c.similarity,
                    excerpt=c.text[:180].replace("\n", " "),
                )
                for c in relevant_chunks
            ]
        )

        if self._cache is not None and not abstained:
            self._cache.store(
                question=cleaned_q,
                answer=gen_answer,
                citations=[asdict(c) for c in citations],
                abstained=abstained,
                model=model_name,
                collection_version=self._collection_version,
                query_vector=q_vec,
            )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        trace_rec = self._build_trace(
            trace_id=trace_id,
            question=cleaned_q,
            rewritten_query=cleaned_q,
            chunks=relevant_chunks if relevant_chunks else ordered_chunks,
            reranked_order=reranked_order,
            filters_applied=filters_applied,
            prompt_bundle=prompt_bundle,
            model=model_name,
            response_text=gen_answer,
            citations=[asdict(c) for c in citations],
            abstained=abstained,
            cache_hit=False,
            guardrail_actions=guardrail_actions,
            latencies={
                "embedding": round(embedding_ms, 2),
                "retrieval": round(retrieval_ms, 2),
                "rerank": round(rerank_ms, 2),
                "guardrail": round(guardrail_ms, 2),
                "generation": round(generation_ms, 2),
                "total": round(total_ms, 2),
            },
            top_similarity=top_similarity,
        )
        self._emit_trace(trace_rec)

        return RAGAnswer(
            trace_id=trace_id,
            question=cleaned_q,
            answer=gen_answer,
            citations=citations,
            abstained=abstained,
            cache_hit=False,
            model=model_name,
            top_similarity=round(top_similarity, 4),
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            total_ms=round(total_ms, 2),
            guardrail_actions=guardrail_actions,
        )

    def _build_trace(
        self,
        *,
        trace_id: str,
        question: str,
        rewritten_query: str,
        chunks: list[RetrievedChunk],
        reranked_order: list[str],
        filters_applied: dict[str, Any],
        prompt_bundle: dict[str, str],
        model: str,
        response_text: str,
        citations: list[dict[str, Any]],
        abstained: bool,
        cache_hit: bool,
        guardrail_actions: list[dict[str, Any]],
        latencies: dict[str, float],
        top_similarity: float | None = None,
    ) -> dict[str, Any]:
        return {
            "trace_id": trace_id,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "user_query": question,
            "rewritten_query": rewritten_query,
            "embedding_model": self._store._embedder.model_name,
            "embedding_version": self._embedding_version,
            "collection_name": self._store._collection_name,
            "collection_version": self._collection_version,
            "retrieved_chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "doc_version": c.doc_version,
                    "page": c.page,
                    "score": c.similarity,
                }
                for c in chunks
            ],
            "top_similarity": round(
                top_similarity if top_similarity is not None else (chunks[0].similarity if chunks else 0.0),
                4,
            ),
            "filters_applied": filters_applied,
            "reranked_order": reranked_order,
            "prompt_template_version": self._prompt_template_version,
            "prompt_hash": prompt_bundle.get("prompt_hash", ""),
            "context_text": prompt_bundle.get("context_block", ""),
            "full_prompt": prompt_bundle.get("full_prompt", ""),
            "model": model,
            "model_parameters": {
                "temperature": self._temperature,
                "max_output_tokens": self._max_output_tokens,
                "top_k": self._top_k,
                "min_similarity": self._min_similarity,
                "reranker_enabled": self._reranker_enabled,
            },
            "response": response_text,
            "citations": citations,
            "abstained": abstained,
            "guardrail_actions": guardrail_actions,
            "latency_ms": latencies,
            "cache_hit": cache_hit,
        }

    def _emit_trace(self, trace_rec: dict[str, Any]) -> None:
        self._metrics.record_trace(trace_rec)
        # Emit compact trace JSON to stdout (readable via kubectl logs per Part F4)
        compact = {k: v for k, v in trace_rec.items() if k not in {"full_prompt", "context_text"}}
        logger.info("Query trace recorded", extra={"event": "rag_trace", "trace": compact})
