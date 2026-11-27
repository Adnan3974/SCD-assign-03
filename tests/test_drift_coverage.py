"""Tests for Part E: Query coverage checking, topic grouping, and drift detection."""

import json
from pathlib import Path

from src.ragops.drift_coverage import analyze_drift_and_coverage, check_query_coverage
from tests.conftest import DeterministicHashEmbedder


def test_drift_detection_triggers_alerts_on_low_similarity(tmp_path: Path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"dataset_version": "v1.1.0", "active_docs": {"d1": {"page_count": 10}}}),
        encoding="utf-8",
    )
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "min_acceptable_mean_similarity": 0.45,
                "max_abstention_rate": 0.25,
                "max_low_confidence_rate": 0.25,
                "low_confidence_threshold": 0.40,
            }
        ),
        encoding="utf-8",
    )
    log_path = tmp_path / "traces.jsonl"
    records = [
        {"top_similarity": 0.20, "retrieved_chunks": [], "abstained": True},
        {"top_similarity": 0.30, "retrieved_chunks": [{"doc_id": "d1", "page": 1}], "abstained": False},
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    report = analyze_drift_and_coverage(
        manifest_path=manifest_path,
        query_log_path=log_path,
        baseline_stats_path=baseline_path,
    )
    assert report["drift_status"] == "ALERT"
    assert len(report["alerts"]) == 3
    assert report["kb_page_coverage_ratio"] == 0.1


def test_query_coverage_flags_uncovered_topics(tmp_path: Path):
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps({"id": "g1", "question": "What are the three layers in the SCD architecture?"}) + "\n",
        encoding="utf-8",
    )
    live = tmp_path / "live.jsonl"
    live.write_text(
        "\n".join(
            [
                json.dumps({"id": "l1", "query": "What are the three layers in the SCD architecture?"}),
                json.dumps({"id": "l2", "query": "How do Kubernetes StatefulSets work?", "topic": "kubernetes_ops"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cov = check_query_coverage(
        live_queries_path=live,
        golden_paths=[golden],
        embedder=DeterministicHashEmbedder(),
        sim_threshold=0.70,
        min_coverage_target=0.85,
    )
    assert cov["coverage_passed"] is False
    assert "kubernetes_ops" in cov["uncovered_topics"]
