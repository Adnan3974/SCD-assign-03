---
doc_id: b11_ragops_rails_testing
title: RAGOps Guardrails and Three-Level Evaluation
source: CS4032 Lecture Supplement (Xu et al., 2026)
version: 1.0.0
date: 2026-11-23
---
In a RAGOps architecture, guardrails act as intermediaries between components: Input rails screen user queries, Dialog rails guide conversation prompting, Retrieval rails filter or sanitize retrieved segments to block poisoned or injected content, and Output rails validate generated replies before delivery. Offline and live testing operate at three granularity levels: module level (embedding quality and determinism), component level (retrieval recall@K, MRR, nDCG@K, and noise resilience), and end-to-end level (faithfulness, abstention correctness, citation validity, and latency).
