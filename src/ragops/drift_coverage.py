"""Part E: Query coverage checking, topic grouping, data drift report, and gap closing."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from src.config import get_settings
from src.rag.embeddings import Embedder, SentenceTransformerEmbedder
from src.ragops.data_manager import load_manifest
from src.ragops.evaluator import load_golden_dataset, load_jsonl
from src.ragops.logging_config import configure_logging


def _cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-9, None)
    b_norm = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-9, None)
    return a_norm @ b_norm.T


def _infer_topic(query_text: str, explicit_topic: str | None = None) -> str:
    if explicit_topic:
        return explicit_topic
    q = query_text.lower()
    if any(k in q for k in ("kubernetes", "kubectl", "pod", "statefulset", "minikube", "configmap", "probe")):
        return "kubernetes_ops"
    if any(k in q for k in ("docker", "github actions", "ci/cd", "container")):
        return "container_ci"
    if any(k in q for k in ("solid", "dependency injection", "strategy", "observer", "unit test")):
        return "software_design"
    return "other_uncovered"


def check_query_coverage(
    *,
    live_queries_path: Path,
    golden_paths: list[Path],
    embedder: Embedder,
    sim_threshold: float = 0.42,
    min_coverage_target: float = 0.85,
) -> dict[str, Any]:
    """E2/E4: Measure share of live queries covered by golden set and group uncovered topics."""
    live_records = load_jsonl(live_queries_path)
    golden_records: list[dict[str, Any]] = []
    for gp in golden_paths:
        golden_records.extend(load_golden_dataset(gp))

    live_texts = [r.get("query") or r.get("question", "") for r in live_records]
    golden_texts = [g["question"] for g in golden_records]

    live_vecs = np.asarray(embedder.embed_documents(live_texts), dtype=float)
    golden_vecs = np.asarray(embedder.embed_documents(golden_texts), dtype=float)

    sim_matrix = _cosine_matrix(live_vecs, golden_vecs)
    max_sims = sim_matrix.max(axis=1)
    best_idx = sim_matrix.argmax(axis=1)

    covered_count = 0
    uncovered_by_topic: dict[str, list[dict[str, Any]]] = {}

    for i, rec in enumerate(live_records):
        sim = float(max_sims[i])
        matched_q = golden_texts[int(best_idx[i])]
        q_text = live_texts[i]
        if sim >= sim_threshold:
            covered_count += 1
        else:
            topic = _infer_topic(q_text, rec.get("topic"))
            uncovered_by_topic.setdefault(topic, []).append(
                {
                    "id": rec.get("id", f"q{i}"),
                    "query": q_text,
                    "max_similarity": round(sim, 4),
                    "closest_golden": matched_q,
                }
            )

    total = len(live_records)
    coverage_ratio = (covered_count / total) if total else 0.0
    passed = coverage_ratio >= min_coverage_target

    return {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "golden_question_count": len(golden_records),
        "live_query_count": total,
        "similarity_threshold": sim_threshold,
        "min_coverage_target": min_coverage_target,
        "covered_queries": covered_count,
        "uncovered_queries": total - covered_count,
        "coverage_ratio": round(coverage_ratio, 4),
        "coverage_passed": passed,
        "uncovered_topics": {
            topic: {"count": len(items), "queries": items}
            for topic, items in sorted(uncovered_by_topic.items())
        },
    }


def analyze_drift_and_coverage(
    *,
    manifest_path: Path,
    query_log_path: Path,
    baseline_stats_path: Path,
) -> dict[str, Any]:
    """Check trace similarity drift and KB page coverage from runtime JSONL logs."""
    manifest = load_manifest(manifest_path) or {}
    baseline = (
        json.loads(baseline_stats_path.read_text(encoding="utf-8"))
        if baseline_stats_path.exists()
        else {}
    )
    logs = load_jsonl(query_log_path) if query_log_path.exists() else []

    active_docs = manifest.get("active_docs", {})
    if active_docs:
        total_pages = sum(int(doc.get("page_count", 0)) for doc in active_docs.values())
    else:
        total_pages = sum(int(doc.get("page_count", 0)) for doc in manifest.get("documents", []))

    covered_pages: set[str] = set()
    page_hits: dict[str, int] = {}
    similarities: list[float] = []
    abstentions = 0

    for rec in logs:
        sim = float(rec.get("top_similarity", 0.0))
        similarities.append(sim)
        if rec.get("abstained"):
            abstentions += 1
        # Support both D1 trace format (`retrieved_chunks`) and legacy `retrieved_pages`
        chunks = rec.get("retrieved_chunks")
        if chunks is not None:
            for ch in chunks:
                key = f"{ch.get('doc_id', 'doc')}:p{ch.get('page', 0)}"
                covered_pages.add(key)
                page_hits[key] = page_hits.get(key, 0) + 1
        else:
            for page in rec.get("retrieved_pages", []):
                key = f"doc:p{int(page)}"
                covered_pages.add(key)
                page_hits[key] = page_hits.get(key, 0) + 1

    total_queries = len(logs)
    coverage_ratio = (len(covered_pages) / total_pages) if total_pages > 0 else 0.0
    low_conf_threshold = float(baseline.get("low_confidence_threshold", 0.35))
    low_conf_count = sum(1 for s in similarities if s < low_conf_threshold)

    mean_sim = float(np.mean(similarities)) if similarities else 0.0
    abstention_rate = (abstentions / total_queries) if total_queries else 0.0
    low_conf_rate = (low_conf_count / total_queries) if total_queries else 0.0

    alerts: list[str] = []
    if total_queries > 0:
        min_mean_sim = float(baseline.get("min_acceptable_mean_similarity", 0.35))
        max_abs_rate = float(baseline.get("max_abstention_rate", 0.30))
        max_low_conf = float(baseline.get("max_low_confidence_rate", 0.25))

        if mean_sim < min_mean_sim:
            alerts.append(f"Semantic drift detected: mean_similarity={mean_sim:.3f} < {min_mean_sim}")
        if abstention_rate > max_abs_rate:
            alerts.append(f"High abstention spike: abstention_rate={abstention_rate:.3f} > {max_abs_rate}")
        if low_conf_rate > max_low_conf:
            alerts.append(
                f"Knowledge gap alert: low_confidence_rate={low_conf_rate:.3f} > {max_low_conf}"
            )

    top_pages = sorted(page_hits.items(), key=lambda kv: kv[1], reverse=True)[:10]

    return {
        "dataset_version": manifest.get("dataset_version"),
        "total_kb_pages": total_pages,
        "covered_pages_count": len(covered_pages),
        "kb_page_coverage_ratio": round(coverage_ratio, 4),
        "total_logged_queries": total_queries,
        "mean_top_similarity": round(mean_sim, 4),
        "abstention_rate": round(abstention_rate, 4),
        "low_confidence_rate": round(low_conf_rate, 4),
        "drift_status": "ALERT" if alerts else ("NO_DATA" if total_queries == 0 else "HEALTHY"),
        "alerts": alerts,
        "top_retrieved_pages": [{"page_key": p, "hits": c} for p, c in top_pages],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Part E: Query coverage & drift report.")
    parser.add_argument("--sim-threshold", type=float, default=0.42, help="Min similarity to count as covered.")
    parser.add_argument("--target-coverage", type=float, default=0.85, help="Min required coverage share.")
    parser.add_argument(
        "--extra-golden",
        type=Path,
        default=None,
        help="Optional additional golden JSONL file (E4 close-the-gap).",
    )
    parser.add_argument("--save", action="store_true", help="Save report under eval/results/.")
    args = parser.parse_args()

    cfg = get_settings()
    configure_logging("WARNING")
    embedder = SentenceTransformerEmbedder(cfg.embedding_model)

    golden_paths = [cfg.golden_dataset_path]
    if args.extra_golden is not None:
        golden_paths.append(args.extra_golden)

    cov_report = check_query_coverage(
        live_queries_path=cfg.live_queries_path,
        golden_paths=golden_paths,
        embedder=embedder,
        sim_threshold=args.sim_threshold,
        min_coverage_target=args.target_coverage,
    )
    drift_report = analyze_drift_and_coverage(
        manifest_path=cfg.manifest_path,
        query_log_path=cfg.traces_path,
        baseline_stats_path=cfg.baseline_stats_path,
    )

    combined = {
        "query_coverage": cov_report,
        "trace_drift_summary": drift_report,
    }
    if args.save:
        cfg.eval_results_dir.mkdir(parents=True, exist_ok=True)
        tag = "closed" if args.extra_golden else "baseline"
        ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        out = cfg.eval_results_dir / f"coverage_{tag}_{ts}.json"
        out.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        combined["result_file"] = str(out)

    print(json.dumps(combined, indent=2))
    return 0 if cov_report["coverage_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
