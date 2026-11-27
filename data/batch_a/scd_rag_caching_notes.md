---
doc_id: scd_caching_notes
title: Semantic Caching & Vector Retrieval with ChromaDB
source: CS4032 Lab Companion Notes
version: 1.0.0
date: 2026-10-19
---
Repeated student questions with identical meaning but different wording (such as "What is SOLID?" and "Explain the SOLID principles") cause redundant LLM calls. A semantic cache embeds each standalone question using an embedding model, queries ChromaDB using cosine similarity, and returns the cached validated JSON response when similarity exceeds a tuned threshold. Follow-up questions, private user code, failed or out-of-scope answers, and stale responses from older model versions must never be served from the semantic cache.
