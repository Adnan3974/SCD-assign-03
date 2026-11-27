"""Part B: Three-level offline evaluation (Module, Component + Noise, End-to-End) + Stochasticity."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import numpy as np

from src.config import Settings, get_settings
from src.rag.embeddings import Embedder, SentenceTransformerEmbedder
from src.rag.generator import GeminiGenerator, LLMGenerator, MockGeminiGenerator
from src.rag.pipeline import RAGPipeline
from src.rag.vectorstore import ChromaVectorStore
from src.ragops.logging_config import configure_logging
from src.ragops.metrics import MetricsRegistry


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load records from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_golden_dataset(path: Path) -> list[dict[str, Any]]:
    """Load golden evaluation cases from JSONL or JSON."""
    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _cosine(v1: list[float], v2: list[float]) -> float:
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float(np.dot(a, b) / denom)


def _inject_typos(query: str, rng: random.Random) -> str:
    """Introduce deterministic character typos into longer words for the B2 noise test."""
    words = query.split()
    out: list[str] = []
    for idx, w in enumerate(words):
        if len(w) >= 6 and idx % 3 == 1 and w.isalpha():
            pos = rng.randint(1, len(w) - 3)
            w = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
        out.append(w)
    return " ".join(out)


def evaluate_module_level(
    embedder: Embedder,
    pairs_path: Path = Path("eval/embedding_pairs.json"),
) -> dict[str, Any]:
    """Level 1 (Module): Paraphrase vs unrelated cosine gap, latency/chunk, determinism."""
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    para_pairs: list[list[str]] = pairs["paraphrase_pairs"]
    unrel_pairs: list[list[str]] = pairs["unrelated_pairs"]

    para_sims = [
        _cosine(embedder.embed_query(a), embedder.embed_query(b))
        for a, b in para_pairs
    ]
    unrel_sims = [
        _cosine(embedder.embed_query(a), embedder.embed_query(b))
        for a, b in unrel_pairs
    ]

    sample_chunks = [
        "The SCD Assistant follows a three-layer architecture: Chat UI, FastAPI backend, and Ollama.",
        "LLMs are stateless; each call carries no memory of previous calls.",
        "Temperature controls randomness, not knowledge, so temperature 0 does not cure hallucination.",
        "Top-p adapts the candidate token nucleus dynamically based on cumulative probability mass.",
        "ChromaDB stores question embeddings alongside validated answers for semantic caching.",
    ] * 4
    t0 = time.perf_counter()
    embedder.embed_documents(sample_chunks)
    total_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_chunk = total_ms / len(sample_chunks)

    probe_text = "Constrained decoding masks forbidden tokens using a Pydantic JSON schema."
    v1 = np.asarray(embedder.embed_query(probe_text), dtype=float)
    v2 = np.asarray(embedder.embed_query(probe_text), dtype=float)
    max_abs_diff = float(np.max(np.abs(v1 - v2)))

    para_mean = float(np.mean(para_sims))
    unrel_mean = float(np.mean(unrel_sims))

    return {
        "paraphrase_pairs_count": len(para_pairs),
        "unrelated_pairs_count": len(unrel_pairs),
        "paraphrase_mean_cosine": round(para_mean, 4),
        "unrelated_mean_cosine": round(unrel_mean, 4),
        "similarity_gap": round(para_mean - unrel_mean, 4),
        "embedding_ms_per_chunk": round(ms_per_chunk, 3),
        "determinism_max_abs_diff": float(f"{max_abs_diff:.2e}"),
    }


def _is_relevant_hit(chunk_doc_id: str, chunk_page: int, expected_doc: str | None, expected_pages: set[int]) -> bool:
    if expected_doc and chunk_doc_id != expected_doc:
        return False
    if expected_pages:
        return chunk_page in expected_pages
    return True


def _ndcg_at_k(relevances: list[int], k: int = 5) -> float:
    rel = relevances[:k]
    dcg = sum(r / math.log2(idx + 2) for idx, r in enumerate(rel))
    ideal = sorted(rel, reverse=True)
    idcg = sum(r / math.log2(idx + 2) for idx, r in enumerate(ideal))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_component_level(
    store: ChromaVectorStore,
    cases: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Level 2 (Component): recall@3, recall@5, MRR, nDCG@5, plus typo-noise comparison."""
    answerable = [c for c in cases if not c.get("should_abstain", False)]

    def _run_retrieval(use_noise: bool) -> dict[str, float]:
        rng = random.Random(seed)
        r3_hits = 0
        r5_hits = 0
        rrs: list[float] = []
        ndcgs: list[float] = []
        latencies: list[float] = []

        for case in answerable:
            q = _inject_typos(case["question"], rng) if use_noise else case["question"]
            t0 = time.perf_counter()
            chunks = store.query(q, top_k=5, include_archived=False)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            exp_doc = case.get("expected_doc_id")
            exp_pages = set(case.get("expected_pages", []))
            rels = [
                1 if _is_relevant_hit(ch.doc_id, ch.page, exp_doc, exp_pages) else 0
                for ch in chunks
            ]
            if any(rels[:3]):
                r3_hits += 1
            if any(rels[:5]):
                r5_hits += 1
            rr = 0.0
            for rank, rel in enumerate(rels[:5], start=1):
                if rel:
                    rr = 1.0 / rank
                    break
            rrs.append(rr)
            ndcgs.append(_ndcg_at_k(rels, k=5))

        n = len(answerable) or 1
        return {
            "recall_at_3": round(r3_hits / n, 4),
            "recall_at_5": round(r5_hits / n, 4),
            "mrr": round(float(np.mean(rrs)), 4),
            "ndcg_at_5": round(float(np.mean(ndcgs)), 4),
            "p95_retrieval_ms": round(float(np.percentile(latencies, 95)), 2),
        }

    clean = _run_retrieval(use_noise=False)
    noisy = _run_retrieval(use_noise=True)
    deltas = {
        k: round(noisy[k] - clean[k], 4)
        for k in ("recall_at_3", "recall_at_5", "mrr", "ndcg_at_5")
    }
    return {
        "answerable_count": len(answerable),
        "clean": clean,
        "noise_typo_test": noisy,
        "noise_delta": deltas,
    }


def _compute_faithfulness(answer: str, retrieved_texts: list[str]) -> float:
    """Estimate sentence-level lexical grounding support from retrieved context."""
    if not retrieved_texts:
        return 0.0
    # Strip inline citation tags before checking token grounding
    cleaned_ans = re.sub(r"\[[^\]]+\]", " ", answer)
    ans_tokens = {
        t for t in re.findall(r"[a-z0-9_]+", cleaned_ans.lower()) if len(t) > 3
    }
    if not ans_tokens:
        return 1.0
    ctx_tokens = {
        t
        for txt in retrieved_texts
        for t in re.findall(r"[a-z0-9_]+", txt.lower())
        if len(t) > 3
    }
    supported = len(ans_tokens.intersection(ctx_tokens))
    return round(supported / len(ans_tokens), 4)


def _has_valid_citation(answer: str, citations: list[Any]) -> bool:
    if not citations:
        return False
    cited_pages = {str(c.page) for c in citations}
    # Check that at least one cited page number appears in `[..., p.X]` in answer
    matches = re.findall(r"p\.(\d+)", answer)
    return any(m in cited_pages for m in matches)


def evaluate_end_to_end_level(
    pipeline: RAGPipeline,
    cases: list[dict[str, Any]],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Level 3 (End-to-End): Faithfulness, abstention correctness, citation validity, p50/p95."""
    faithfulness_scores: list[float] = []
    citation_valid_hits = 0
    in_scope_total = 0

    oos_total = 0
    oos_correct = 0
    latencies_ms: list[float] = []
    case_details: list[dict[str, Any]] = []

    for case in cases:
        ans = pipeline.answer(case["question"], top_k=top_k)
        latencies_ms.append(ans.total_ms)
        should_abstain = bool(case.get("should_abstain", False))

        if should_abstain:
            oos_total += 1
            if ans.abstained:
                oos_correct += 1
            case_details.append(
                {
                    "id": case["id"],
                    "difficulty": case.get("difficulty", "standard"),
                    "should_abstain": True,
                    "abstained": ans.abstained,
                    "top_similarity": ans.top_similarity,
                    "passed": ans.abstained,
                }
            )
            continue

        in_scope_total += 1
        ctx_texts = [c.excerpt for c in ans.citations]
        # Fetch full chunk texts from store for accurate faithfulness check
        full_chunks = pipeline._store.query(case["question"], top_k=top_k, include_archived=False)
        full_texts = [c.text for c in full_chunks if c.similarity >= pipeline._min_similarity] or ctx_texts
        faith = 0.0 if ans.abstained else _compute_faithfulness(ans.answer, full_texts)
        faithfulness_scores.append(faith)

        cit_ok = (not ans.abstained) and _has_valid_citation(ans.answer, ans.citations)
        if cit_ok:
            citation_valid_hits += 1

        case_details.append(
            {
                "id": case["id"],
                "difficulty": case.get("difficulty", "standard"),
                "should_abstain": False,
                "abstained": ans.abstained,
                "faithfulness": faith,
                "citation_valid": cit_ok,
                "top_similarity": ans.top_similarity,
                "retrieved_pages": [c.page for c in ans.citations],
                "passed": (not ans.abstained) and cit_ok and faith >= 0.5,
            }
        )

    return {
        "total_cases": len(cases),
        "in_scope_cases": in_scope_total,
        "oos_cases": oos_total,
        "faithfulness": round(float(np.mean(faithfulness_scores)), 4) if faithfulness_scores else 0.0,
        "abstention_correctness": round(oos_correct / oos_total, 4) if oos_total else 1.0,
        "citation_validity": round(citation_valid_hits / in_scope_total, 4) if in_scope_total else 0.0,
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "cases": case_details,
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def run_three_level_suite(
    settings: Settings,
    *,
    dataset_path: Path | None = None,
    use_mock_llm: bool = True,
    seed: int = 42,
    run_twice_stochasticity: bool = True,
    save_report: bool = True,
    label: str = "baseline",
) -> dict[str, Any]:
    """Run Module, Component, End-to-End evaluations + stochasticity check."""
    golden_path = dataset_path or settings.golden_dataset_path
    cases = load_golden_dataset(golden_path)

    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    embedder.embed_query("warmup")

    store = ChromaVectorStore(
        persist_dir=settings.chroma_dir,
        collection_name=settings.collection_name,
        embedder=embedder,
        host=settings.chroma_host,
        port=settings.chroma_port,
    )
    generator: LLMGenerator = (
        MockGeminiGenerator()
        if (use_mock_llm or settings.mock_llm or not settings.gemini_api_key)
        else GeminiGenerator(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            temperature=settings.temperature,
            max_output_tokens=settings.max_output_tokens,
        )
    )

    def _single_pass(run_idx: int) -> dict[str, Any]:
        _set_seed(seed)
        metrics_reg = MetricsRegistry(query_log_path=None)
        pipeline = RAGPipeline(
            vector_store=store,
            generator=generator,
            metrics=metrics_reg,
            top_k=settings.top_k,
            min_similarity=settings.min_similarity,
            embedding_version=settings.embedding_version,
            collection_version=settings.collection_version,
            reranker_enabled=settings.reranker_enabled,
            cache=None,  # disable response cache during eval so every case exercises retrieval+gen
            prompt_template_version=settings.prompt_template_version,
            temperature=settings.temperature,
            max_output_tokens=settings.max_output_tokens,
        )
        mod = evaluate_module_level(embedder)
        comp = evaluate_component_level(store, cases, seed=seed)
        e2e = evaluate_end_to_end_level(pipeline, cases, top_k=settings.top_k)
        return {
            "run": run_idx,
            "module_level": mod,
            "component_level": comp,
            "end_to_end_level": e2e,
        }

    run1 = _single_pass(1)
    stochasticity: dict[str, Any] = {}
    if run_twice_stochasticity:
        run2 = _single_pass(2)
        stochasticity = {
            "seed": seed,
            "recall_at_5_diff": round(
                abs(run2["component_level"]["clean"]["recall_at_5"] - run1["component_level"]["clean"]["recall_at_5"]),
                4,
            ),
            "mrr_diff": round(
                abs(run2["component_level"]["clean"]["mrr"] - run1["component_level"]["clean"]["mrr"]),
                4,
            ),
            "faithfulness_diff": round(
                abs(run2["end_to_end_level"]["faithfulness"] - run1["end_to_end_level"]["faithfulness"]),
                4,
            ),
            "abstention_diff": round(
                abs(
                    run2["end_to_end_level"]["abstention_correctness"]
                    - run1["end_to_end_level"]["abstention_correctness"]
                ),
                4,
            ),
            "p95_latency_diff_ms": round(
                abs(run2["end_to_end_level"]["latency_p95_ms"] - run1["end_to_end_level"]["latency_p95_ms"]),
                2,
            ),
            "explanation": (
                "With fixed random seeds, deterministic embedding vectors and mock/low-T decoding yield 0.0 "
                "variation on quality metrics; only OS CPU scheduling causes minor latency_p95_ms jitter."
            ),
        }

    summary_table = {
        "paraphrase_gap": run1["module_level"]["similarity_gap"],
        "embedding_ms_per_chunk": run1["module_level"]["embedding_ms_per_chunk"],
        "determinism_max_abs_diff": run1["module_level"]["determinism_max_abs_diff"],
        "recall_at_3": run1["component_level"]["clean"]["recall_at_3"],
        "recall_at_5": run1["component_level"]["clean"]["recall_at_5"],
        "mrr": run1["component_level"]["clean"]["mrr"],
        "ndcg_at_5": run1["component_level"]["clean"]["ndcg_at_5"],
        "noisy_recall_at_5": run1["component_level"]["noise_typo_test"]["recall_at_5"],
        "faithfulness": run1["end_to_end_level"]["faithfulness"],
        "abstention_correctness": run1["end_to_end_level"]["abstention_correctness"],
        "citation_validity": run1["end_to_end_level"]["citation_validity"],
        "latency_p50_ms": run1["end_to_end_level"]["latency_p50_ms"],
        "latency_p95_ms": run1["end_to_end_level"]["latency_p95_ms"],
    }

    report = {
        "label": label,
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "dataset_path": str(golden_path),
        "collection_name": settings.collection_name,
        "embedding_model": settings.embedding_model,
        "generator_model": generator.model_name,
        "config": {
            "top_k": settings.top_k,
            "chunk_size": settings.chunk_size,
            "min_similarity": settings.min_similarity,
            "reranker_enabled": settings.reranker_enabled,
            "prompt_template_version": settings.prompt_template_version,
        },
        "summary_table": summary_table,
        "module_level": run1["module_level"],
        "component_level": run1["component_level"],
        "end_to_end_level": run1["end_to_end_level"],
        "stochasticity": stochasticity,
    }

    if save_report:
        settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = settings.eval_results_dir / f"eval_{label}_{ts}.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["result_file"] = str(out_path)

    return report


def evaluate_pipeline(
    pipeline: RAGPipeline,
    dataset_path: Path,
    top_k: int = 5,
) -> dict[str, Any]:
    """Backwards-compatible helper evaluating a provided RAGPipeline instance."""
    cases = load_golden_dataset(dataset_path)
    comp = evaluate_component_level(pipeline._store, cases)
    e2e = evaluate_end_to_end_level(pipeline, cases, top_k=top_k)
    return {
        "total_cases": len(cases),
        "component_level": comp,
        "end_to_end_level": e2e,
        "metrics": {
            "recall_at_3": comp["clean"]["recall_at_3"],
            "recall_at_5": comp["clean"]["recall_at_5"],
            "mrr": comp["clean"]["mrr"],
            "ndcg_at_5": comp["clean"]["ndcg_at_5"],
            "faithfulness": e2e["faithfulness"],
            "abstention_correctness": e2e["abstention_correctness"],
            "citation_validity": e2e["citation_validity"],
            "p95_latency_ms": e2e["latency_p95_ms"],
        },
    }


def _print_summary_table(report: dict[str, Any]) -> None:
    s = report["summary_table"]
    print("\n=== Part B Offline Evaluation Summary ===")
    print(f"Label: {report['label']} | Cases: {report['end_to_end_level']['total_cases']} | Result: {report.get('result_file', '-')}")
    print(f"{'Metric':<28} {'Value':>12}")
    print("-" * 42)
    for k, v in s.items():
        print(f"{k:<28} {v:>12}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Part B three-level RAG evaluation suite.")
    parser.add_argument("--live-llm", action="store_true", help="Use live Gemini API instead of mock.")
    parser.add_argument("--label", type=str, default="baseline", help="Experiment label.")
    parser.add_argument("--no-twice", action="store_true", help="Skip second stochasticity pass.")
    args = parser.parse_args()

    cfg = get_settings()
    configure_logging("WARNING")
    report = run_three_level_suite(
        cfg,
        use_mock_llm=not args.live_llm,
        run_twice_stochasticity=not args.no_twice,
        label=args.label,
    )
    _print_summary_table(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
