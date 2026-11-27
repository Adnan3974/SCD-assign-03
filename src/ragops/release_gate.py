"""Part C: Change Experiment (C1) and Config/ConfigMap-driven Release Gate (C2)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

from src.config import Settings, get_settings
from src.ragops.evaluator import run_three_level_suite
from src.ragops.logging_config import configure_logging


@dataclass(frozen=True)
class GateThresholds:
    """Release gate quality thresholds loaded from JSON config + K8s ConfigMap env overrides."""

    max_recall_at_5_drop: float = 0.02
    min_recall_at_5: float = 0.80
    min_mrr: float = 0.65
    min_ndcg_at_5: float = 0.70
    min_faithfulness: float = 0.70
    min_citation_validity: float = 0.90
    min_abstention_correctness: float = 0.90
    max_p95_latency_ms: float = 5000.0
    min_embedding_gap: float = 0.30


def load_gate_thresholds(config_path: Path) -> GateThresholds:
    """Load thresholds from JSON file and apply K8s ConfigMap env overrides."""
    raw: dict[str, Any] = {}
    if config_path.exists():
        raw = json.loads(config_path.read_text(encoding="utf-8"))

    def _get(key: str, env_key: str, default: float) -> float:
        if env_key in os.environ and os.environ[env_key] != "":
            return float(os.environ[env_key])
        return float(raw.get(key, default))

    return GateThresholds(
        max_recall_at_5_drop=_get("max_recall_at_5_drop", "GATE_MAX_RECALL_AT_5_DROP", 0.02),
        min_recall_at_5=_get("min_recall_at_5", "GATE_MIN_RECALL_AT_5", 0.80),
        min_mrr=_get("min_mrr", "GATE_MIN_MRR", 0.65),
        min_ndcg_at_5=_get("min_ndcg_at_5", "GATE_MIN_NDCG_AT_5", 0.70),
        min_faithfulness=_get("min_faithfulness", "GATE_MIN_FAITHFULNESS", 0.70),
        min_citation_validity=_get("min_citation_validity", "GATE_MIN_CITATION_VALIDITY", 0.90),
        min_abstention_correctness=_get(
            "min_abstention_correctness", "GATE_MIN_ABSTENTION_CORRECTNESS", 0.90
        ),
        max_p95_latency_ms=_get("max_p95_latency_ms", "GATE_MAX_P95_LATENCY_MS", 5000.0),
        min_embedding_gap=_get("min_embedding_gap", "GATE_MIN_EMBEDDING_GAP", 0.30),
    )


def _extract_summary(report: dict[str, Any]) -> dict[str, Any]:
    if "summary_table" in report:
        return report["summary_table"]
    return report.get("metrics", {})


def check_thresholds(
    candidate_report: dict[str, Any],
    thresholds: GateThresholds,
    baseline_report: dict[str, Any] | None = None,
) -> list[str]:
    """Compare candidate metrics against absolute thresholds and optional baseline."""
    m = _extract_summary(candidate_report)
    failures: list[str] = []

    recall5 = float(m.get("recall_at_5", m.get("hit_rate_at_k", 0.0)))
    mrr = float(m.get("mrr", 0.0))
    ndcg5 = float(m.get("ndcg_at_5", 1.0))
    faithfulness = float(m.get("faithfulness", 1.0))
    cit_valid = float(m.get("citation_validity", m.get("citation_rate", 0.0)))
    abstention = float(m.get("abstention_correctness", m.get("abstention_accuracy", 0.0)))
    p95_ms = float(m.get("latency_p95_ms", m.get("p95_latency_ms", 0.0)))
    emb_gap = float(m.get("paraphrase_gap", 1.0))

    if recall5 < thresholds.min_recall_at_5:
        failures.append(f"recall_at_5 {recall5} < {thresholds.min_recall_at_5}")
    if mrr < thresholds.min_mrr:
        failures.append(f"mrr {mrr} < {thresholds.min_mrr}")
    if ndcg5 < thresholds.min_ndcg_at_5:
        failures.append(f"ndcg_at_5 {ndcg5} < {thresholds.min_ndcg_at_5}")
    if faithfulness < thresholds.min_faithfulness:
        failures.append(f"faithfulness {faithfulness} < {thresholds.min_faithfulness}")
    if cit_valid < thresholds.min_citation_validity:
        failures.append(f"citation_validity {cit_valid} < {thresholds.min_citation_validity}")
    if abstention < thresholds.min_abstention_correctness:
        failures.append(
            f"abstention_correctness {abstention} < {thresholds.min_abstention_correctness}"
        )
    if p95_ms > thresholds.max_p95_latency_ms:
        failures.append(f"latency_p95_ms {p95_ms} > {thresholds.max_p95_latency_ms}")
    if emb_gap < thresholds.min_embedding_gap:
        failures.append(f"paraphrase_gap {emb_gap} < {thresholds.min_embedding_gap}")

    if baseline_report is not None:
        base_m = _extract_summary(baseline_report)
        base_recall5 = float(base_m.get("recall_at_5", 0.0))
        base_abs = float(base_m.get("abstention_correctness", 0.0))
        if (base_recall5 - recall5) > thresholds.max_recall_at_5_drop:
            failures.append(
                f"recall_at_5 dropped by {base_recall5 - recall5:.4f} > {thresholds.max_recall_at_5_drop}"
            )
        if abstention < base_abs:
            failures.append(f"abstention_correctness {abstention} < baseline {base_abs}")

    return failures


def run_release_gate(
    settings: Settings,
    *,
    use_mock_llm: bool = True,
    thresholds: GateThresholds | None = None,
    candidate_settings: Settings | None = None,
    candidate_label: str = "candidate",
) -> dict[str, Any]:
    """Run Part B suite on baseline (and optional candidate) and apply C2 Release Gate."""
    gate_cfg = thresholds or load_gate_thresholds(settings.gate_config_path)

    baseline_report = run_three_level_suite(
        settings,
        use_mock_llm=use_mock_llm,
        run_twice_stochasticity=False,
        save_report=False,
        label="baseline",
    )

    if candidate_settings is not None:
        cand_report = run_three_level_suite(
            candidate_settings,
            use_mock_llm=use_mock_llm,
            run_twice_stochasticity=False,
            save_report=False,
            label=candidate_label,
        )
        failures = check_thresholds(cand_report, gate_cfg, baseline_report=baseline_report)
        comparison = {
            metric: {
                "baseline": baseline_report["summary_table"][metric],
                "candidate": cand_report["summary_table"][metric],
                "delta": round(
                    float(cand_report["summary_table"][metric])
                    - float(baseline_report["summary_table"][metric]),
                    4,
                ),
            }
            for metric in baseline_report["summary_table"]
        }
    else:
        cand_report = baseline_report
        failures = check_thresholds(cand_report, gate_cfg, baseline_report=None)
        comparison = {}

    result = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "gate_passed": len(failures) == 0,
        "decision": "RELEASE" if len(failures) == 0 else "REJECT",
        "failures": failures,
        "thresholds": asdict(gate_cfg),
        "collection_name": (candidate_settings or settings).collection_name,
        "candidate_label": candidate_label if candidate_settings else "baseline",
        "comparison": comparison,
        "summary_table": cand_report["summary_table"],
    }

    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_file = settings.eval_results_dir / f"release_gate_{result['candidate_label']}_{ts}.json"
    out_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["result_file"] = str(out_file)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Part C: Change experiment and Release Gate.")
    parser.add_argument("--live-llm", action="store_true", help="Use live Gemini API instead of mock.")
    parser.add_argument("--candidate-label", type=str, default=None, help="Run C1 candidate comparison.")
    parser.add_argument("--candidate-top-k", type=int, default=None, help="Candidate top_k override.")
    parser.add_argument(
        "--candidate-min-similarity",
        type=float,
        default=None,
        help="Candidate min_similarity override.",
    )
    parser.add_argument(
        "--candidate-prompt-version",
        type=str,
        default=None,
        help="Candidate prompt template version (v1/v2).",
    )
    parser.add_argument(
        "--candidate-no-reranker",
        action="store_true",
        help="Disable hybrid reranker on candidate.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional extra JSON report path.")
    args = parser.parse_args()

    cfg = get_settings()
    configure_logging("WARNING")

    cand_cfg = None
    if any(
        [
            args.candidate_label,
            args.candidate_top_k is not None,
            args.candidate_min_similarity is not None,
            args.candidate_prompt_version is not None,
            args.candidate_no_reranker,
        ]
    ):
        cand_cfg = cfg.model_copy(
            update={
                "top_k": args.candidate_top_k if args.candidate_top_k is not None else cfg.top_k,
                "min_similarity": (
                    args.candidate_min_similarity
                    if args.candidate_min_similarity is not None
                    else cfg.min_similarity
                ),
                "prompt_template_version": args.candidate_prompt_version or cfg.prompt_template_version,
                "reranker_enabled": not args.candidate_no_reranker,
            }
        )

    report = run_release_gate(
        cfg,
        use_mock_llm=not args.live_llm,
        candidate_settings=cand_cfg,
        candidate_label=args.candidate_label or "candidate",
    )

    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")

    print(rendered)
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
