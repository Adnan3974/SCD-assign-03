"""Tests for Part C: Release Gate threshold checking and ConfigMap overrides."""

from src.ragops.release_gate import GateThresholds, check_thresholds, load_gate_thresholds


def test_check_thresholds_passes_when_above_minimums():
    report = {
        "summary_table": {
            "paraphrase_gap": 0.55,
            "recall_at_5": 0.95,
            "mrr": 0.80,
            "ndcg_at_5": 0.85,
            "faithfulness": 0.85,
            "citation_validity": 1.0,
            "abstention_correctness": 1.0,
            "latency_p95_ms": 120.0,
        }
    }
    assert check_thresholds(report, GateThresholds()) == []


def test_check_thresholds_reports_violations_and_regression():
    baseline = {"summary_table": {"recall_at_5": 0.95, "abstention_correctness": 1.0}}
    candidate = {
        "summary_table": {
            "paraphrase_gap": 0.20,
            "recall_at_5": 0.70,
            "mrr": 0.40,
            "ndcg_at_5": 0.50,
            "faithfulness": 0.50,
            "citation_validity": 0.70,
            "abstention_correctness": 0.50,
            "latency_p95_ms": 9000.0,
        }
    }
    failures = check_thresholds(candidate, GateThresholds(), baseline_report=baseline)
    assert len(failures) == 10


def test_env_overrides_config_thresholds(monkeypatch, tmp_path):
    cfg_file = tmp_path / "gate.json"
    cfg_file.write_text('{"min_faithfulness": 0.70}', encoding="utf-8")
    monkeypatch.setenv("GATE_MIN_FAITHFULNESS", "0.95")
    t = load_gate_thresholds(cfg_file)
    assert t.min_faithfulness == 0.95
