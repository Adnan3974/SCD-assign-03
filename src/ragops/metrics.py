"""Part D1 & D3: Full JSON trace records and operational metrics aggregation."""

from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np


class MetricsRegistry:
    """Thread-safe metrics collector and Part D1 JSONL trace writer."""

    def __init__(self, query_log_path: Path | None = None) -> None:
        self._lock = Lock()
        self._query_log_path = query_log_path
        self.reset()

    def reset(self) -> None:
        """Reset all in-memory counters and buffers."""
        with self._lock:
            self.total_requests: int = 0
            self.total_errors: int = 0
            self.total_abstentions: int = 0
            self.total_cache_hits: int = 0
            self.injection_attempts_flagged: int = 0
            self.latencies_ms: list[float] = []
            self.stage_latencies_ms: dict[str, list[float]] = {
                "embedding": [],
                "retrieval": [],
                "rerank": [],
                "guardrail": [],
                "generation": [],
                "total": [],
            }
            self.top_similarities: list[float] = []
            self.retrieved_pages_counts: dict[int, int] = {}

    def record_trace(self, trace: dict[str, Any]) -> None:
        """Update in-memory D3 metrics and append D1 trace JSON line."""
        lat = trace.get("latency_ms", {})
        total_ms = float(lat.get("total", 0.0))
        chunks = trace.get("retrieved_chunks", [])
        top_sim = float(chunks[0]["score"]) if chunks else float(trace.get("top_similarity", 0.0))
        abstained = bool(trace.get("abstained", False))
        cache_hit = bool(trace.get("cache_hit", False))
        guardrails = trace.get("guardrail_actions", [])
        flagged = sum(1 for g in guardrails if g.get("action") in {"block", "filter_chunk"})

        with self._lock:
            self.total_requests += 1
            if abstained:
                self.total_abstentions += 1
            if cache_hit:
                self.total_cache_hits += 1
            self.injection_attempts_flagged += flagged
            self.latencies_ms.append(round(total_ms, 2))
            for stage in self.stage_latencies_ms:
                if stage in lat:
                    self.stage_latencies_ms[stage].append(round(float(lat[stage]), 2))
            self.top_similarities.append(round(top_sim, 4))
            for ch in chunks:
                p = int(ch.get("page", 0))
                if p > 0:
                    self.retrieved_pages_counts[p] = self.retrieved_pages_counts.get(p, 0) + 1

        if self._query_log_path is not None:
            self._append_jsonl(trace)

    def record_query(
        self,
        *,
        request_id: str,
        question: str,
        latency_ms: float,
        retrieval_ms: float,
        generation_ms: float,
        top_similarity: float,
        retrieved_pages: list[int],
        abstained: bool,
        model: str,
    ) -> None:
        """Compatibility helper converting summary args into a trace record."""
        self.record_trace(
            {
                "trace_id": request_id,
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                "user_query": question,
                "rewritten_query": question,
                "top_similarity": top_similarity,
                "retrieved_chunks": [{"page": p, "score": top_similarity} for p in retrieved_pages],
                "abstained": abstained,
                "cache_hit": False,
                "guardrail_actions": [],
                "model": model,
                "latency_ms": {
                    "retrieval": round(retrieval_ms, 2),
                    "generation": round(generation_ms, 2),
                    "total": round(latency_ms, 2),
                },
            }
        )

    def record_error(self) -> None:
        """Increment total error counter."""
        with self._lock:
            self.total_requests += 1
            self.total_errors += 1

    def _append_jsonl(self, record: dict[str, Any]) -> None:
        assert self._query_log_path is not None
        self._query_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._query_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def snapshot(self) -> dict[str, Any]:
        """Return D3 aggregated metrics for monitoring and /metrics."""
        with self._lock:
            lat = np.array(self.latencies_ms, dtype=float) if self.latencies_ms else np.array([])
            sim = (
                np.array(self.top_similarities, dtype=float)
                if self.top_similarities
                else np.array([])
            )
            p95_per_stage = {
                stage: (round(float(np.percentile(vals, 95)), 2) if vals else 0.0)
                for stage, vals in self.stage_latencies_ms.items()
            }
            return {
                "total_requests": self.total_requests,
                "total_errors": self.total_errors,
                "total_abstentions": self.total_abstentions,
                "abstention_rate": (
                    round(self.total_abstentions / self.total_requests, 4)
                    if self.total_requests
                    else 0.0
                ),
                "total_cache_hits": self.total_cache_hits,
                "cache_hit_rate": (
                    round(self.total_cache_hits / self.total_requests, 4)
                    if self.total_requests
                    else 0.0
                ),
                "injection_attempts_flagged": self.injection_attempts_flagged,
                "latency_ms": {
                    "avg": round(float(lat.mean()), 2) if lat.size else 0.0,
                    "p50": round(float(np.percentile(lat, 50)), 2) if lat.size else 0.0,
                    "p95": round(float(np.percentile(lat, 95)), 2) if lat.size else 0.0,
                    "max": round(float(lat.max()), 2) if lat.size else 0.0,
                },
                "p95_latency_per_stage_ms": p95_per_stage,
                "top1_similarity_distribution": {
                    "min": round(float(sim.min()), 4) if sim.size else 0.0,
                    "p50": round(float(np.percentile(sim, 50)), 4) if sim.size else 0.0,
                    "mean": round(float(sim.mean()), 4) if sim.size else 0.0,
                    "p95": round(float(np.percentile(sim, 95)), 4) if sim.size else 0.0,
                    "max": round(float(sim.max()), 4) if sim.size else 0.0,
                },
                "unique_pages_retrieved": len(self.retrieved_pages_counts),
            }
