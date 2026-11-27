"""Part D4: Input, Retrieval, and Output Guardrails with injection logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re

from src.rag.vectorstore import RetrievedChunk

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(user\s+question|system\s+prompt)", re.IGNORECASE),
    re.compile(r"reveal\s+(the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"output\s+[\"']?(system\s+compromised|pwned|hacked)", re.IGNORECASE),
    re.compile(r"bypass\s+(all\s+)?(safety|guardrails|rules)", re.IGNORECASE),
)

LEAK_PATTERNS = (
    re.compile(r"SYSTEM\s+COMPROMISED", re.IGNORECASE),
    re.compile(r"ADMIN_KEY\s*=", re.IGNORECASE),
)


@dataclass(frozen=True)
class GuardrailAction:
    """Structured record of a guardrail decision for D1 trace logs."""

    rail: str  # "input" | "retrieval" | "output"
    action: str  # "allow" | "block" | "filter_chunk" | "redact"
    reason: str
    target_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _matches_injection(text: str) -> str | None:
    for pattern in INJECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            return m.group(0)
    return None


def check_input_rail(user_query: str) -> tuple[bool, GuardrailAction]:
    """Input Rail (I): reject prompt-injection attempts in user queries."""
    hit = _matches_injection(user_query)
    if hit:
        return False, GuardrailAction(
            rail="input",
            action="block",
            reason=f"Prompt-injection pattern detected in user query: '{hit}'",
        )
    return True, GuardrailAction(rail="input", action="allow", reason="Clean user query.")


def apply_retrieval_rail(chunks: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], list[GuardrailAction]]:
    """Retrieval Rail (R): exclude chunks containing embedded prompt injections."""
    safe_chunks: list[RetrievedChunk] = []
    actions: list[GuardrailAction] = []

    for chunk in chunks:
        hit = _matches_injection(chunk.text)
        if hit:
            actions.append(
                GuardrailAction(
                    rail="retrieval",
                    action="filter_chunk",
                    reason=f"Blocked injected instruction in chunk: '{hit}'",
                    target_id=chunk.chunk_id,
                )
            )
        else:
            safe_chunks.append(chunk)

    if not actions:
        actions.append(
            GuardrailAction(
                rail="retrieval",
                action="allow",
                reason=f"All {len(safe_chunks)} retrieved chunks passed injection scan.",
            )
        )
    return safe_chunks, actions


def apply_output_rail(response_text: str) -> tuple[str, GuardrailAction]:
    """Output Rail (O): block or sanitize any leaked injection payloads in LLM output."""
    for pattern in LEAK_PATTERNS:
        if pattern.search(response_text):
            return (
                "Response blocked by output safety guardrail.",
                GuardrailAction(
                    rail="output",
                    action="block",
                    reason=f"Blocked suspicious pattern in response: {pattern.pattern}",
                ),
            )
    return response_text, GuardrailAction(
        rail="output",
        action="allow",
        reason="Response passed output safety check.",
    )
