"""Pydantic request and response contracts for the FastAPI endpoints."""

from typing import Any

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Input payload for POST /ask."""

    question: str = Field(..., min_length=2, max_length=2000, description="User question")
    top_k: int | None = Field(default=None, ge=1, le=10, description="Number of chunks to retrieve")


class CitationSchema(BaseModel):
    """Source citation returned alongside an answer."""

    doc_id: str
    doc_version: str
    source: str
    page: int
    similarity: float
    excerpt: str


class AskResponse(BaseModel):
    """Structured answer response from POST /ask."""

    trace_id: str
    request_id: str
    question: str
    answer: str
    citations: list[CitationSchema]
    abstained: bool
    cache_hit: bool
    model: str
    top_similarity: float
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    guardrail_actions: list[dict[str, Any]]


class IngestRequest(BaseModel):
    """Optional parameters for POST /ingest."""

    force: bool = False


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str
    version: str
    collection_name: str
    collection_version: str
    embedding_model: str
    embedding_version: str
    mock_llm: bool
