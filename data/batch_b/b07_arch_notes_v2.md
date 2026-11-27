---
doc_id: scd_arch_notes
title: SCD Assistant Architecture & RAGOps Extension (v2)
source: CS4032 Lab Companion Notes
version: 2.0.0
date: 2026-11-20
---
In version 2.0.0, the SCD Assistant extends the original three-layer architecture (Chat UI, FastAPI backend, and LLM inference server) with a ChromaDB vector store, semantic response caching, retrieval guardrails, and full RAGOps observability. The FastAPI backend still enforces Security, One home for logic, Swappability, and Separation of concerns, while adding per-query JSON trace logging, a dedicated Kubernetes Ingestion Job as the sole writer to ChromaDB, and rolling-update release gates.
