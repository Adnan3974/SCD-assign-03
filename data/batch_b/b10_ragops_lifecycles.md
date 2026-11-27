---
doc_id: b10_ragops_lifecycles
title: RAGOps Two Intertwined Lifecycles
source: CS4032 Lecture Supplement (Xu et al., 2026)
version: 1.0.0
date: 2026-11-22
---
RAGOps combines two intertwined lifecycles: the traditional DevOps query processing pipeline (plan, build, test, release, deploy, operate and monitor, analyze and feedback) and a data-centric data management lifecycle (ingest, verify, update data lake, update retrieval sources, offline testing, live testing, and coverage checking). Verification checks quality, completeness, recency, consistency, and uniqueness before updating the curated data lake and propagating incremental changes to the vector database.
