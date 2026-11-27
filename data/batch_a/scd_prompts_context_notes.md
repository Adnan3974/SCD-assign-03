---
doc_id: scd_prompts_notes
title: Grounding, Prompt Engineering & Sampling Controls
source: CS4032 Lab Companion Notes
version: 1.0.0
date: 2026-10-12
---
Large Language Models generate fluent text via next-token probability distributions, which means fluency is not factuality. Temperature controls randomness rather than stored knowledge, so setting temperature to 0 does not cure hallucinations caused by missing knowledge. To mitigate hallucinations, the SCD Assistant combines five levers: clean context budgets with rolling summaries, RAG grounding inside explicit XML delimiters, permission to abstain when uncertain, low temperature (0.3) with top-k (20) and top-p (0.85) tail cutting, and Pydantic schema constrained decoding.
