"""Part D2 & D3: Trace inspection tool and windowed metrics summary CLI."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from src.config import get_settings


def load_traces(traces_path: Path) -> list[dict[str, Any]]:
    """Load JSONL trace records from disk."""
    if not traces_path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in traces_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def find_trace(traces_path: Path, trace_id: str) -> dict[str, Any] | None:
    """Find a single trace record by exact or prefix trace_id."""
    for rec in reversed(load_traces(traces_path)):
        tid = str(rec.get("trace_id", ""))
        if tid == trace_id or tid.startswith(trace_id):
            return rec
    return None


def summarize_traces(
    traces_path: Path,
    *,
    window_minutes: int | None = None,
) -> dict[str, Any]:
    """Compute Part D3 summary metrics over an optional trailing time window."""
    records = load_traces(traces_path)
    if window_minutes is not None and records:
        cutoff = datetime.now(tz=timezone.utc) - timedelta(minutes=window_minutes)
        filtered: list[dict[str, Any]] = []
        for rec in records:
            ts_raw = rec.get("timestamp")
            if not ts_raw:
                continue
            ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
            if ts >= cutoff:
                filtered.append(rec)
        records = filtered

    total = len(records)
    if total == 0:
        return {
            "window_minutes": window_minutes,
            "total_queries": 0,
            "abstention_rate": 0.0,
            "cache_hit_rate": 0.0,
            "injection_attempts_flagged": 0,
            "top_1_similarity_distribution": {},
            "p95_latency_per_stage_ms": {},
        }

    top1_sims: list[float] = []
    abstentions = 0
    cache_hits = 0
    injections = 0
    stage_lats: dict[str, list[float]] = {
        "embedding": [],
        "retrieval": [],
        "rerank": [],
        "guardrail": [],
        "generation": [],
        "total": [],
    }

    for rec in records:
        if rec.get("abstained"):
            abstentions += 1
        if rec.get("cache_hit"):
            cache_hits += 1
        for g in rec.get("guardrail_actions", []):
            if g.get("action") in {"block", "filter_chunk"}:
                injections += 1
        chunks = rec.get("retrieved_chunks", [])
        top1_sims.append(float(chunks[0]["score"]) if chunks else float(rec.get("top_similarity", 0.0)))
        lat = rec.get("latency_ms", {})
        for st in stage_lats:
            if st in lat:
                stage_lats[st].append(float(lat[st]))

    sim_arr = np.asarray(top1_sims, dtype=float)
    hist_counts, hist_edges = np.histogram(sim_arr, bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    buckets = {
        f"{hist_edges[i]:.1f}-{hist_edges[i+1]:.1f}": int(hist_counts[i])
        for i in range(len(hist_counts))
    }

    return {
        "window_minutes": window_minutes,
        "total_queries": total,
        "abstention_rate": round(abstentions / total, 4),
        "cache_hit_rate": round(cache_hits / total, 4),
        "injection_attempts_flagged": injections,
        "top_1_similarity_distribution": {
            "min": round(float(sim_arr.min()), 4),
            "p25": round(float(np.percentile(sim_arr, 25)), 4),
            "p50": round(float(np.percentile(sim_arr, 50)), 4),
            "mean": round(float(sim_arr.mean()), 4),
            "p95": round(float(np.percentile(sim_arr, 95)), 4),
            "max": round(float(sim_arr.max()), 4),
            "histogram": buckets,
        },
        "p95_latency_per_stage_ms": {
            st: round(float(np.percentile(vals, 95)), 2) if vals else 0.0
            for st, vals in stage_lats.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a query trace (D2) or summarize trace metrics (D3).")
    parser.add_argument("trace_id", nargs="?", default=None, help="Trace ID to inspect.")
    parser.add_argument("--traces-file", type=Path, default=None, help="Path to traces JSONL file.")
    parser.add_argument("--summary", action="store_true", help="Print D3 metrics summary.")
    parser.add_argument("--window-minutes", type=int, default=None, help="Trailing time window in minutes.")
    args = parser.parse_args()

    cfg = get_settings()
    tpath = args.traces_file or cfg.traces_path

    if args.summary or args.trace_id is None:
        summary = summarize_traces(tpath, window_minutes=args.window_minutes)
        print(json.dumps(summary, indent=2))
        return 0

    rec = find_trace(tpath, args.trace_id)
    if rec is None:
        print(f"Trace '{args.trace_id}' not found in {tpath}", file=sys.stderr)
        return 1

    print("=" * 72)
    print(f"TRACE ID       : {rec.get('trace_id')}")
    print(f"TIMESTAMP      : {rec.get('timestamp')}")
    print(f"USER QUERY     : {rec.get('user_query')}")
    print(f"COLLECTION     : {rec.get('collection_name')} (v{rec.get('collection_version')})")
    print(f"EMBEDDING      : {rec.get('embedding_model')} (v{rec.get('embedding_version')})")
    print(f"MODEL          : {rec.get('model')} | params={rec.get('model_parameters')}")
    print(f"CACHE HIT      : {rec.get('cache_hit')}")
    print(f"PROMPT HASH    : {rec.get('prompt_hash')}")
    print(f"GUARDRAILS     : {json.dumps(rec.get('guardrail_actions', []))}")
    print(f"LATENCY (ms)   : {json.dumps(rec.get('latency_ms', {}))}")
    print("-" * 72)
    print("RETRIEVED CHUNKS:")
    for ch in rec.get("retrieved_chunks", []):
        print(f"  - {ch.get('chunk_id')} | doc={ch.get('doc_id')} v{ch.get('doc_version')} p.{ch.get('page')} | score={ch.get('score')}")
    print("-" * 72)
    print("EXACT CONTEXT & PROMPT SENT TO LLM:")
    print(rec.get("full_prompt") or rec.get("context_text") or "(none - abstained or cached)")
    print("-" * 72)
    print("RESPONSE:")
    print(rec.get("response"))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
