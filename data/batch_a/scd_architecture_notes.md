---
doc_id: scd_arch_notes
title: SCD Assistant Architecture & Backend Separation
source: CS4032 Lab Companion Notes
version: 1.0.0
date: 2026-10-05
---
The SCD Assistant follows a three-layer architecture: a browser Chat UI, a FastAPI backend, and an LLM inference server (Ollama or Gemini). The FastAPI backend exists for four engineering reasons: Security (never exposing API keys in browser JavaScript), One home for logic (prompts, memory, validation, and caching live server-side), Swappability (changing the LLM provider modifies one backend function), and Separation of concerns across presentation, application logic, and inference. Conversation memory is stored server-side per session_id using a sliding window of the last N exchanges while never trimming the system prompt.
