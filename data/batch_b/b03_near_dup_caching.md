---
doc_id: b03_near_dup_caching
title: Semantic Cache and Chroma Vector Lookup
source: CS4032 Student Summary
version: 1.0.0
date: 2026-10-20
---
When students ask questions with the same meaning using different phrasing, such as "What is SOLID?" versus "Explain the SOLID principles", it triggers unnecessary LLM calls. A semantic cache converts standalone questions into vector embeddings, searches ChromaDB with cosine similarity, and returns the previously validated JSON answer if similarity passes the threshold. Follow-ups, private student code, failed or out-of-scope replies, and outdated responses from old models should never be returned from the semantic cache.
