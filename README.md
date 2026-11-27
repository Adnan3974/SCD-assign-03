# CS4032 Assignment 03 — RAGOps Pipeline (SCD AI Engineering Assistant)

A full **RAGOps** implementation built around **`Lecture 6 AI Engineering.pptx.pdf`** and companion CS4032 Batch A/B documents, implementing the intertwined **Query Processing Pipeline** and **Data Management** lifecycles from *RAGOps: Operating and Managing Retrieval-Augmented Generation Pipelines* (Xu et al., 2026).

---

## Setup (VS Code / Local Python)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=... (or set MOCK_LLM=true for offline testing)
```

---

## Exact Command to Run Each Part (A to F)

### Part A — Data Management: Verification & Incremental Updates

1. **A1 + A2 on Batch A (initial verified ingestion):**
   ```bash
   python scripts/ingest.py --dir data/batch_a --batch-name batch_a
   ```
2. **A2 Unchanged Corpus Re-run (proves `chunks_embedded: 0`):**
   ```bash
   python scripts/ingest.py --dir data/batch_a --batch-name batch_a_unchanged
   ```
3. **A1 + A2 on Batch B (11 documents with planted problems -> `data/quarantine/`, superseded v1 -> `data/archive/`):**
   ```bash
   python scripts/ingest.py --dir data/batch_b --batch-name batch_b
   ```
4. **A2 Rollback Demo (restore archived `scd_arch_notes` `v1.0.0` via metadata toggle):**
   ```bash
   python scripts/ingest.py --restore scd_arch_notes 1.0.0
   ```
5. **A2 Deletion Demo (delete a document and prove `remaining_chunks_by_doc_id: 0`):**
   ```bash
   python scripts/ingest.py --delete-doc scd_prompts_notes
   ```

### Part B — Offline Testing at Three Levels

Runs unit/integration tests (`pytest`) and the 3-level evaluation suite (Module embedding quality + determinism, Component retrieval + typo noise test, End-to-End faithfulness/abstention/citation/latency, plus 2-seed stochasticity check) writing timestamped results to `eval/results/`:

```bash
pytest
python -m src.ragops.evaluator --label part_b_baseline
```

### Part C — Change Experiment & Release Gate

1. **Failing candidate (deliberately poor `top_k=1`, `min_similarity=0.85`, no reranker -> exits `1`, `REJECT`):**
   ```bash
   python -m src.ragops.release_gate --candidate-label bad_candidate --candidate-top-k 1 --candidate-min-similarity 0.85 --candidate-no-reranker
   ```
2. **Passing candidate (`top_k=6`, `prompt_template=v2` -> exits `0`, `RELEASE`):**
   ```bash
   python -m src.ragops.release_gate --candidate-label good_candidate --candidate-top-k 6 --candidate-prompt-version v2
   ```

### Part D — Observability, Guardrails & Traceability

1. **Run API or CLI** (every query writes a D1 JSON trace line to stdout and `traces/traces.jsonl`):
   ```bash
   uvicorn src.api.main:app --reload --port 8000
   # OR terminal chat:
   python -m src.cli
   ```
2. **D2 Trace Tool (reconstruct exact context and prompt for a `trace_id`):**
   ```bash
   python -m src.ragops.trace_tool <trace_id>
   ```
3. **D3 Metrics Summary over time window:**
   ```bash
   python -m src.ragops.trace_tool --summary --window-minutes 60
   ```

### Part E — Drift & Coverage Checking

1. **E2 Query Coverage before closing gap (exits non-zero when coverage < `0.85`):**
   ```bash
   python -m src.ragops.drift_coverage --save
   ```
2. **E4 Close the Gap (adds `eval/golden_expanded_additions.jsonl` -> coverage rises >= `0.85`, exits `0`):**
   ```bash
   python -m src.ragops.drift_coverage --extra-golden eval/golden_expanded_additions.jsonl --save
   ```

### Part F — Run on Kubernetes (Minikube)

See [`k8s/README.md`](k8s/README.md) for the complete cluster walkthrough (`StatefulSet` ChromaDB, `Deployment` API, `CronJob` + `Job` Ingestion, `eval-job.yaml`, ConfigMap threshold patching, controlled candidate rollout, `kubectl rollout undo`, and `port-forward`).

Quick deploy:

```bash
minikube start --cpus=2 --memory=4096
export GEMINI_API_KEY="your-real-key"
./scripts/k8s_deploy.sh
```

---

## Repository Contents

- `src/rag/` — Core RAG modules (`extractor.py`, `chunker.py`, `embeddings.py`, `vectorstore.py`, `reranker.py`, `cache.py`, `generator.py`, `pipeline.py`)
- `src/ragops/` — RAGOps layer (`data_manager.py`, `evaluator.py`, `release_gate.py`, `guardrails.py`, `trace_tool.py`, `metrics.py`, `drift_coverage.py`, `logging_config.py`)
- `src/api/` & `src/cli.py` — FastAPI service & CLI
- `data/batch_a/` & `data/batch_b/` — Baseline corpus and 11-document planted-problem batch
- `eval/` — `golden.jsonl` (27 cases), `golden_expanded_additions.jsonl`, `embedding_pairs.json`, `live_queries.jsonl` (42 queries), and `eval/results/`
- `traces/traces.jsonl` — Sample D1 trace records
- `k8s/` — All Kubernetes manifests and `k8s/README.md`
- `docs/RAGOPS_REPORT.md` — Part G report draft
