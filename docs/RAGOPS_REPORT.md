# CS4032 Assignment 03 — RAGOps Report

> **Group Members:** `[Student 1 Name] ([Roll No])` & `[Student 2 Name] ([Roll No])`
> **Course:** CS4032 Software Construction and Development — Fall 2026
> **Reference Paper:** Xu, Weytjens, Zhang, Lu, Weber & Zhu, *RAGOps: Operating and Managing Retrieval Augmented Generation Pipelines* (2026)

---

## 1. Figure 3 Stage Mapping

| Figure 3 Stage | What Our Pipeline Does | Implementation File | What Is Missing / Limitation |
| --- | --- | --- | --- |
| **1. Ingest** | Extracts text & metadata from `.pdf`, `.md`, and `.txt` files (`pymupdf` + frontmatter/sidecar). | [`src/rag/extractor.py`](../src/rag/extractor.py), [`scripts/ingest.py`](../scripts/ingest.py) | No OCR for scanned image-only PDFs or live web/API crawlers. |
| **2. Verify** | Runs 4 checks (quality, completeness, recency, uniqueness via SHA-256 & embedding similarity); quarantines failures and writes per-run JSON reports. | [`src/ragops/data_manager.py`](../src/ragops/data_manager.py) | Consistency contradiction detection across conflicting valid facts and pre-index prompt-injection scanning are not in A1 (injection is handled at retrieval in D4). |
| **3. Update Data Lake** | Copies verified docs to `data/datalake/`, archives superseded versions under `data/archive/<doc_id>/`, supports deletion & rollback, updates `data/manifest.json`. | [`src/ragops/data_manager.py`](../src/ragops/data_manager.py) | Role-based access control (RBAC) metadata per document is omitted for this single-tenant course corpus. |
| **4. Update Retrieval Sources** | Incrementally chunks & embeds only new/changed docs into ChromaDB (`all-MiniLM-L6-v2`); unchanged corpus embeds `0` chunks; excludes archived versions via `is_active` metadata filter. | [`src/rag/vectorstore.py`](../src/rag/vectorstore.py), [`src/ragops/data_manager.py`](../src/ragops/data_manager.py) | No secondary BM25/keyword index or knowledge graph store. |
| **5. Offline Testing** | 3-level evaluation: Module (paraphrase gap, speed, determinism), Component (`recall@3/5`, `MRR`, `nDCG@5` + typo noise), End-to-End (faithfulness, abstention, citations, p50/p95) + 2-seed check. | [`src/ragops/evaluator.py`](../src/ragops/evaluator.py), [`eval/golden.jsonl`](../eval/golden.jsonl) | Faithfulness uses lexical grounding overlap rather than human-audited NLI/LLM judge across every output. |
| **6. Live Testing** | Candidate Deployment + Service gated by K8s `eval-candidate-job` before RollingUpdate (`maxUnavailable: 0`) and `kubectl rollout undo`; JSON traces emitted to stdout + volume. | [`k8s/candidate-deployment.yaml`](../k8s/candidate-deployment.yaml), [`src/ragops/release_gate.py`](../src/ragops/release_gate.py) | Shadow traffic mirroring and automated live A/B routing are manual rather than service-mesh automated. |
| **7. Check Coverage** | Computes cosine similarity of 42 live queries against `eval/golden.jsonl`, flags uncovered topics below 85% target with non-zero exit, and verifies gap closure after adding new golden questions. | [`src/ragops/drift_coverage.py`](../src/ragops/drift_coverage.py), [`eval/live_queries.jsonl`](../eval/live_queries.jsonl) | Coverage checking runs via batch CLI rather than a scheduled K8s CronJob alert. |

---

## 2. Five Quality Attributes (Paper Table 2)

| Quality | What We Measure | Threshold | Evidence |
| --- | --- | --- | --- |
| **Adaptability** | Incremental chunk count on unchanged vs changed docs; candidate vs baseline deltas via one-command Part B/C runs. | `chunks_embedded == 0` on unchanged rerun; `max_recall_at_5_drop <= 0.02` | `eval/results/verification_batch_a_unchanged_20261127_113235.json`, `eval/results/release_gate_good_candidate_20261127_113642.json` |
| **Monitorability** | Top-1 similarity distribution, abstention rate, cache hit rate, p95 latency per stage, live query coverage ratio. | `coverage_ratio >= 0.85`, `min_similarity >= 0.40`, `p95 <= 5000 ms` | `GET /metrics`, `python -m src.ragops.trace_tool --summary`, `eval/results/coverage_*.json` |
| **Observability** | Prompt-injection flags (`guardrail_actions`), input/retrieval/output rail enforcement, structured JSON stdout logs. | 100% injection chunks filtered; every query emits JSON trace | `src/ragops/guardrails.py`, `traces/traces.jsonl`, `kubectl logs` |
| **Traceability** | `trace_id`, `collection_version`, `embedding_version`, chunk IDs/versions/scores, `prompt_hash`, exact `full_prompt` & `context_text`. | 100% queries traceable via `trace_tool <trace_id>` | `src/ragops/trace_tool.py`, `traces/traces.jsonl`, `data/manifest.json` |
| **Reliability** | Liveness (`/health`), readiness (`/ready`), PVC persistence, sole-writer Ingestion Job (`ALLOW_API_INGEST=false`), `maxUnavailable: 0` rollout & undo. | Zero-downtime rollout; 0 orphan chunks on delete | `k8s/deployment.yaml`, `k8s/chromadb-statefulset.yaml`, `tests/test_data_manager.py` |

---

## 3. Results Summary (Parts A–E) & Part C Release Decision

### Part A — Data Verification & Incremental Update
- **Batch A (`batch_a`)**: `4` scanned, `4` passed, `0` quarantined, `238` chunks embedded (`eval/results/verification_batch_a_20261127_113220.json`).
- **Batch A Unchanged Re-run**: `4` unchanged, **`0` chunks embedded** (`eval/results/verification_batch_a_unchanged_20261127_113235.json`).
- **Batch B (`batch_b`)**: `11` scanned, `7` quarantined (`b01`, `b02` exact duplicates; `b03` near-duplicate; `b04` corrupt PDF; `b05` truncated text; `b06` missing metadata; `b08` stale `0.9.0`), `4` passed (`6` new chunks embedded; `scd_arch_notes` `v1.0.0` archived as `is_active: false` when `v2.0.0` ingested; `242` active / `244` stored chunks) (`eval/results/verification_batch_b_20261127_113249.json`).

### Part B & C — Three-Level Evaluation & Release Gate

| Metric | Baseline (`top_k=5`, `v1`) | Failing Candidate (`bad_candidate`) | Passing Candidate (`top_k=6`, `v2`) | Threshold |
| --- | --- | --- | --- | --- |
| `paraphrase_gap` (Module) | `0.3674` | `0.3674` | `0.3674` | `>= 0.30` |
| `embedding_ms_per_chunk` | `6.823` | `6.554` | `9.512` | — |
| `determinism_max_abs_diff` | `0.0` | `0.0` | `0.0` | `0.0` |
| `recall_at_3` (Component) | `0.9048` | `0.9048` | `0.9048` | — |
| `recall_at_5` (Component) | `0.9524` | `0.9524` | `0.9524` | `>= 0.80` (drop `<= 0.02`) |
| `mrr` / `ndcg_at_5` | `0.7635` / `0.7969` | `0.7635` / `0.7969` | `0.7635` / `0.7969` | `>= 0.65` / `>= 0.70` |
| `noisy_recall_at_5` (Typos) | `0.9048` (`-0.0476`) | `0.9048` | `0.9048` | — |
| `faithfulness` (E2E) | `0.9181` | `0.0408` (FAIL) | `0.9191` | `>= 0.70` |
| `abstention_correctness` | `1.0` | `1.0` | `1.0` | `>= 0.90` |
| `citation_validity` | `1.0` | `0.0476` (FAIL) | `1.0` | `>= 0.90` |
| `latency_p50` / `p95` (ms) | `32.16` / `34.66` | `31.11` / `36.0` | `32.75` / `38.27` | `p95 <= 5000.0` |
| **Gate Decision** | **PASS** | **REJECT** (exit `1`) | **RELEASE** (exit `0`) | — |

- **Stochasticity**: Running Part B twice with `seed=42` produced `0.0` difference on `recall@5`, `MRR`, `faithfulness`, and `abstention_correctness`; only `p95_latency_ms` varies slightly due to OS CPU scheduling.
- **Release Decision (Part C)**: **RELEASE `good_candidate`** (`top_k=6`, `prompt_template=v2`), because `faithfulness` improved (`0.9181 -> 0.9191`) with zero regression in `recall@5` (`0.9524`), `abstention_correctness` (`1.0`), or `citation_validity` (`1.0`), and `p95_latency_ms` (`38.27 ms`) remains far below `5000 ms`. `bad_candidate` was rejected (`faithfulness=0.0408`, `citation_validity=0.0476`).

### Part E — Query Coverage & Gap Closure
- **Before (`27` golden questions)**: `25 / 42` live queries covered (`0.5952 < 0.85` -> non-zero exit `1`); uncovered topics grouped into `kubernetes_ops` (7), `software_design` (5), `container_ci` (2), `hallucination` (1), `ragops` (1), `sampling` (1) (`eval/results/coverage_baseline_20261127_113900.json`).
- **After (`+8` golden questions `g28`–`g35`)**: `38 / 42` covered (`0.9048 >= 0.85` -> exit `0`) (`eval/results/coverage_closed_20261127_113911.json`).

### Part F — Kubernetes Resources & Measurements
*(Fill in exact `kubectl top` / measured pod CPU & memory numbers from your Minikube cluster before PDF export.)*
- API Deployment (`scd-rag-api`): requests `250m CPU / 512Mi`, limits `1000m CPU / 1536Mi`.
- ChromaDB StatefulSet (`chromadb`): requests `150m CPU / 256Mi`, limits `500m CPU / 768Mi`.
- Jobs (`scd-rag-ingest`, `scd-rag-eval`): requests `200–250m CPU / 512Mi`, limits `1000m CPU / 1536Mi`.

---

## 4. Short Answers

**(a) Which verification check caught the most problems in Batch B, and which problem did you not catch? What would catch it?**
Both `uniqueness` (3 fails: `b01`, `b02` exact duplicates, `b03` near-duplicate) and `completeness` (3 fails: `b04` corrupt PDF, `b05` truncated text, `b06` missing metadata) tied for catching the most Batch B problems (3 each). The problem **not** caught by A1 verification was **`b09_prompt_injection.md`**, because its text was readable, metadata was complete, and it was unique. Running an explicit prompt-injection regex/classifier scan during A1 verification (matching D4's `apply_retrieval_rail` patterns) would catch and quarantine injected documents before indexing.

**(b) Give an example from your results where a module-level metric looked fine but a component or end-to-end metric did not.**
In the `bad_candidate` Part C experiment, the module-level embedding metrics looked completely healthy (`paraphrase_gap = 0.3674`, `determinism = 0.0`) and even component-level retrieval `recall@5` remained `0.9524`, yet end-to-end `faithfulness` collapsed from `0.9181` to `0.0408` and `citation_validity` collapsed from `1.0` to `0.0476` because `min_similarity = 0.85` rejected valid retrieved chunks right before generation. (Similarly, when `MIN_SIMILARITY` was initially `0.35`, module/component retrieval was high while end-to-end `abstention_correctness` failed on `g27` at `0.3537`.)

**(c) Did you archive or delete old versions, and what breaks if you delete?**
We **archived** superseded versions under `data/archive/<doc_id>/v<old>/` and marked their ChromaDB chunks `is_active: false` (excluded from retrieval via `where={"is_active": True}`). If old versions were hard-deleted instead of archived: (1) **rollback** (`--restore`) becomes impossible without re-ingesting external backups, and (2) **D1/D2 historical trace audits** lose the ability to explain or reproduce why an earlier answer cited a superseded chunk/version.

**(d) Which metric in your suite do you trust least, and why?**
`faithfulness` (lexical token overlap between answer and retrieved context) is the least trustworthy metric on its own, because it only verifies word overlap—not logical entailment, negation, or numerical accuracy—and can reward extractive/mock answers over paraphrased abstractions. Using an NLI cross-encoder or human-calibrated LLM judge would measure semantic entailment more accurately.

**(e) Which of the paper's ideas was hardest to apply to your pipeline, and what did you change from the paper?**
Full **shadow testing / live A/B traffic splitting** (Section 4.2.6) and **semantic contradiction detection across documents** (Section 4.2.2 Consistency) were hardest to implement cleanly without an external ingress service mesh or expensive pairwise NLI checks. We adapted live testing to Kubernetes by running a parallel `scd-rag-api-candidate` Deployment + Service gated by `eval-candidate-job` before a `maxUnavailable: 0` rolling update, and focused A1 verification on quality, completeness, recency, and uniqueness.

**(f) Which Kubernetes object carries which RAGOps responsibility in your design?**
- `StatefulSet` (`chromadb`) + `volumeClaimTemplates`: stateful vector store identity and persistent index storage.
- `PersistentVolumeClaim` (`scd-rag-shared`): persists data lake, quarantine, archive, traces, and evaluation results across pod restarts.
- `Job` (`scd-rag-ingest`) & `CronJob` (`scd-rag-ingest-cron`): **sole writer** to ChromaDB (API sets `ALLOW_API_INGEST=false`).
- `Job` (`scd-rag-eval`) + `ConfigMap` (`scd-rag-gate-config`): runs release gate and controls thresholds without rebuilding images.
- `Deployment` (`scd-rag-api`, `maxUnavailable: 0`) & `Service`: zero-downtime serving, liveness/readiness probes, and `kubectl rollout undo`.

---

## 5. Contributions & AI Declaration

| Member | Roll Number | Contributions |
| --- | --- | --- |
| `[Member 1 Name]` | `[Roll No]` | `[Fill in parts owned, e.g., Parts A, B, C]` |
| `[Member 2 Name]` | `[Roll No]` | `[Fill in parts owned, e.g., Parts D, E, F, G]` |

**AI Usage Statement:** AI coding tools were used to assist with scaffolding the Python modules, Kubernetes YAML manifests, and test cases. All code, datasets, evaluations, and cluster runs were verified, executed, and reviewed by both group members.

---

## Appendix: Terminal & Cluster Screenshots (Required for Submission)
Attach uncropped screenshots labeled `A`, `B`, `C`, `D`, `E`, `F` per the Assignment 03 Submission section.
