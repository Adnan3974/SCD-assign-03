"""Centralized application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the RAG pipeline and RAGOps controls."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    mock_llm: bool = False
    temperature: float = 0.2
    max_output_tokens: int = 2048

    # Data & Data Lake paths (Part A)
    docs_dir: Path = Path("data/batch_a")
    datalake_dir: Path = Path("data/datalake")
    quarantine_dir: Path = Path("data/quarantine")
    archive_dir: Path = Path("data/archive")
    manifest_path: Path = Path("data/manifest.json")

    # Vector store settings (supports local PersistentClient or K8s ChromaDB HttpClient)
    chroma_dir: Path = Path(".chroma")
    chroma_host: str = ""
    chroma_port: int = 8000
    collection_name: str = "scd_course_docs"
    collection_version: str = "1.0.0"
    allow_api_ingest: bool = True

    # Embedding & Chunking settings
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_version: str = "1.0.0"
    chunk_size: int = 500
    chunk_overlap: int = 100
    min_chunk_chars: int = 25
    near_dup_threshold: float = 0.85

    # Retrieval, Reranking, Cache & Guardrail settings
    top_k: int = 5
    min_similarity: float = 0.40
    reranker_enabled: bool = True
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.92
    prompt_template_version: str = "v1"

    # Evaluation, Release Gate, Observability & Drift paths
    log_level: str = "INFO"
    traces_path: Path = Path("traces/traces.jsonl")
    query_log_path: Path = Path("traces/traces.jsonl")
    eval_results_dir: Path = Path("eval/results")
    golden_dataset_path: Path = Path("eval/golden.jsonl")
    live_queries_path: Path = Path("eval/live_queries.jsonl")
    baseline_stats_path: Path = Path("eval/baseline_stats.json")
    gate_config_path: Path = Path("config/release_gate.json")
    app_version: str = "2.0.0"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
