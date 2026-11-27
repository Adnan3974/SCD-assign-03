"""LLM generation using Gemini API with grounded prompting, prompt templates, and mock mode."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
from typing import Protocol

from src.rag.vectorstore import RetrievedChunk

logger = logging.getLogger(__name__)

ABSTENTION_TEXT = "I cannot find this information in the provided course documents."
DEFAULT_FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash")

SYSTEM_PROMPTS = {
    "v1": (
        "You are the SCD Course AI Assistant. Answer the user's question using ONLY the "
        "excerpts inside <context>...</context>.\n"
        "Rules:\n"
        "1. Cite supporting sources inline using [source, p.X] format (for example: "
        "[Lecture 6 AI Engineering.pptx.pdf, p.12]).\n"
        "2. Be concise, accurate, and directly answer the question.\n"
        f"3. If the context does not contain the answer, reply with exactly: \"{ABSTENTION_TEXT}\"\n"
        "4. Never invent page numbers, facts, or external references."
    ),
    "v2": (
        "You are the SCD Course AI Assistant. Synthesize a clear, direct answer grounded strictly "
        "in <context>...</context>.\n"
        "Rules:\n"
        "1. First state the core answer in one sentence, then list supporting details.\n"
        "2. Cite every factual claim inline as [source, p.X].\n"
        f"3. If the context is insufficient, output exactly: \"{ABSTENTION_TEXT}\"\n"
        "4. Do not extrapolate beyond the provided excerpts."
    ),
}


@dataclass(frozen=True)
class GenerationResult:
    """Output produced by an LLM generator."""

    answer: str
    abstained: bool
    model: str


class LLMGenerator(Protocol):
    """Protocol for grounded answer generation."""

    @property
    def model_name(self) -> str: ...

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        prompt_version: str = "v1",
    ) -> GenerationResult: ...


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks with explicit source, doc_id, version, and page delimiters."""
    parts = [
        f"[{c.source}, p.{c.page} | doc_id={c.doc_id} v{c.doc_version} | sim={c.similarity:.3f}]\n{c.text}"
        for c in chunks
    ]
    return "<context>\n" + "\n\n---\n\n".join(parts) + "\n</context>"


def build_prompt_bundle(
    question: str,
    chunks: list[RetrievedChunk],
    prompt_version: str = "v1",
) -> dict[str, str]:
    """Construct the exact system + user prompt, context block, and SHA-256 prompt hash."""
    system_prompt = SYSTEM_PROMPTS.get(prompt_version, SYSTEM_PROMPTS["v1"])
    context_block = format_context(chunks)
    user_prompt = f"{context_block}\n\nQuestion: {question}"
    full_prompt = f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}"
    prompt_hash = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()[:16]
    return {
        "system_prompt": system_prompt,
        "context_block": context_block,
        "user_prompt": user_prompt,
        "full_prompt": full_prompt,
        "prompt_hash": prompt_hash,
    }


class GeminiGenerator:
    """Google Gemini API generator via google-genai SDK with model fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        fallback_models: tuple[str, ...] = DEFAULT_FALLBACK_MODELS,
    ) -> None:
        if not api_key or api_key == "your-gemini-api-key-here":
            raise ValueError("GEMINI_API_KEY is missing or unset.")
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._models_to_try = tuple(dict.fromkeys([model, *fallback_models]))
        self._client = None

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        prompt_version: str = "v1",
    ) -> GenerationResult:
        """Generate a grounded answer from retrieved chunks using Gemini."""
        if not chunks:
            return GenerationResult(answer=ABSTENTION_TEXT, abstained=True, model=self._model)

        from google.genai import errors, types

        bundle = build_prompt_bundle(question, chunks, prompt_version=prompt_version)
        client = self._get_client()

        last_err: Exception | None = None
        for candidate in self._models_to_try:
            try:
                response = client.models.generate_content(
                    model=candidate,
                    contents=bundle["user_prompt"],
                    config=types.GenerateContentConfig(
                        system_instruction=bundle["system_prompt"],
                        temperature=self._temperature,
                        max_output_tokens=self._max_output_tokens,
                    ),
                )
                text = (response.text or "").strip() or ABSTENTION_TEXT
                abstained = ABSTENTION_TEXT.lower() in text.lower()
                return GenerationResult(answer=text, abstained=abstained, model=candidate)
            except errors.APIError as exc:
                last_err = exc
                if getattr(exc, "code", None) in {404, 429, 500, 503}:
                    logger.warning(
                        "Gemini model unavailable, trying fallback",
                        extra={"event": "llm_fallback", "model": candidate, "code": exc.code},
                    )
                    continue
                raise

        assert last_err is not None
        raise last_err


class MockGeminiGenerator:
    """Deterministic offline generator for CI/CD, unit tests, and offline evaluation."""

    def __init__(self, model: str = "mock-gemini") -> None:
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        prompt_version: str = "v1",
    ) -> GenerationResult:
        """Synthesize a grounded reply directly from the top retrieved chunks."""
        if not chunks:
            return GenerationResult(answer=ABSTENTION_TEXT, abstained=True, model=self._model)

        citations = ", ".join(f"[{c.source}, p.{c.page}]" for c in chunks[:3])
        snippets = [c.text.replace("\n", " ").strip()[:240].rstrip() for c in chunks[:3]]
        combined = " | ".join(snippets)
        answer = f"Based on the course slides: {combined} {citations}"
        return GenerationResult(answer=answer, abstained=False, model=self._model)
