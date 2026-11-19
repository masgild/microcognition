"""Centralized Budget Manager for cumulative token tracking across dataset jobs."""

from __future__ import annotations

from backend.schemas.messages import BudgetState


def estimate_tokens(text: str, runtime=None) -> int:
    """Estimate token count using the shared model tokenizer when available."""
    if not text:
        return 0
    if runtime is not None and getattr(runtime, "llm", None) is not None:
        try:
            with runtime.model_lock:
                tokens = runtime.llm.tokenize(text.encode("utf-8"), add_bos=False)
                return max(1, len(tokens))
        except Exception:
            pass
    # Conservative fallback (~3 chars per token)
    return max(1, (len(text) + 2) // 3)


def check_allowance(
    budget: BudgetState,
    input_tokens: int,
    max_output_tokens: int,
    *,
    reserve_ok: bool = False,
) -> tuple[bool, int, str | None]:
    """Check whether a call fits within the remaining job budget.

    Ordinary generation is never permitted to consume `reserved_tokens`.
    Returns `(allowed, adjusted_max_output_tokens, reason)`.
    """
    available = budget.remaining_tokens - (0 if reserve_ok else budget.reserved_tokens)
    if available <= 0:
        return False, 0, "Job token budget exhausted (recovery reserve protected)."
    if input_tokens >= available:
        return (
            False,
            0,
            f"Input ({input_tokens} tokens) exceeds available budget ({available} tokens).",
        )
    headroom = available - input_tokens
    if headroom < 32:
        return (
            False,
            0,
            f"Remaining headroom ({headroom} tokens) too small for generation.",
        )
    adjusted = min(max_output_tokens, headroom)
    return True, adjusted, None


def record_usage(
    budget: BudgetState,
    input_tokens: int,
    output_tokens: int,
) -> BudgetState:
    """Record actual token consumption and update remaining budget."""
    consumed = budget.consumed_tokens + max(0, input_tokens) + max(0, output_tokens)
    remaining = max(0, budget.total_tokens - consumed)
    return budget.model_copy(
        update={
            "consumed_tokens": consumed,
            "remaining_tokens": remaining,
            "calls": budget.calls + 1,
        }
    )

