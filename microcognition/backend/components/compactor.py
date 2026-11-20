"""Automatic context compaction for long or near-capacity chat dialogues."""

from __future__ import annotations

import time

from backend.components.generator import chatml
from backend.models.runtime import MODEL_CONFIG

CHAT_KEEP_RECENT = 4
CHAT_RAW_TRIGGER_MESSAGES = 6
CHAT_TOKEN_HIGH_WATER_RATIO = 0.70


def _fallback_summary(existing_summary: str | None, to_compact: list[dict]) -> str:
    parts: list[str] = []
    if existing_summary:
        parts.append(existing_summary.strip())
    for item in to_compact:
        role = "User" if item.get("role") == "user" else "Assistant"
        snippet = " ".join(str(item.get("content", "")).split())
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        if snippet:
            parts.append(f"- {role}: {snippet}")
    combined = "\n".join(parts)
    if len(combined) > 900:
        combined = combined[-900:]
    return combined


def _token_count(runtime, text: str) -> int:
    counter = getattr(runtime, "count_tokens", None)
    if callable(counter):
        try:
            return int(counter(text))
        except Exception:
            pass
    return max(1, len(text) // 4) if text else 0


def compact_chat_context(
    runtime,
    state,
    policy: dict,
    settings,
    deadline: float,
    cancel,
    *,
    next_user_text: str = "",
    prev_result: dict | None = None,
) -> dict | None:
    """Compact older uncompacted chat turns into state.chat_summary when near capacity."""
    chat_msgs = [m for m in state.dialogue_history() if m.get("mode") == "chat"]
    compacted_idx = min(max(0, getattr(state, "chat_compacted_count", 0)), len(chat_msgs))
    uncompacted = chat_msgs[compacted_idx:]
    if len(uncompacted) <= 2:
        return None

    n_ctx = int(MODEL_CONFIG["shared"].get("context_tokens", 4096))
    reserve = int(settings.generator_max_tokens or policy.get("max_tokens", 144))
    available = max(256, n_ctx - reserve - 8)
    token_threshold = int(available * CHAT_TOKEN_HIGH_WATER_RATIO)

    combined_text = "\n".join(
        [
            state.chat_summary or "",
            *(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in uncompacted),
            next_user_text,
        ]
    )
    truncated = bool(prev_result and prev_result.get("prompt_truncated"))
    reported_tokens = int((prev_result or {}).get("prompt_tokens") or 0)
    # Skip expensive tokenizer round-trips when clearly below both token and turn triggers.
    if (
        not truncated
        and reported_tokens < token_threshold
        and len(uncompacted) <= CHAT_RAW_TRIGGER_MESSAGES
        and len(combined_text) < token_threshold * 2
    ):
        return None
    tokens_before = _token_count(runtime, combined_text)
    effective_tokens = max(tokens_before, reported_tokens)

    reason = None
    if truncated:
        reason = "prompt_truncated"
    elif effective_tokens >= token_threshold:
        reason = "token_threshold"
    elif len(uncompacted) > CHAT_RAW_TRIGGER_MESSAGES:
        reason = "turn_window"

    if not reason:
        return None

    if effective_tokens >= token_threshold or truncated:
        keep_recent = min(2, len(uncompacted) - 1)
    else:
        keep_recent = min(CHAT_KEEP_RECENT, len(uncompacted) - 1)

    to_compact = uncompacted[:-keep_recent] if keep_recent > 0 else uncompacted
    if not to_compact:
        return None

    transcript_lines = [
        f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')}"
        for m in to_compact
    ]
    prompt_parts = []
    if state.chat_summary:
        prompt_parts.append(f"Existing summary:\n{state.chat_summary}")
    prompt_parts.append("Newer turns to merge into the summary:\n" + "\n".join(transcript_lines))
    user_payload = "\n\n".join(prompt_parts)

    summary = None
    remaining_sec = deadline - time.perf_counter()
    if remaining_sec > 4.0 and not (cancel and cancel.is_set()):
        try:
            compacted = runtime.complete(
                chatml(
                    "Summarize this chat context concisely in 3-5 short bullet points using complete phrases like 'The user...' and 'The assistant...'. "
                    "Preserve the user's name, preferences, key facts, decisions, and open tasks clearly. "
                    "Return only the bullet summary.",
                    [("user", user_payload)],
                ),
                temperature=0.1,
                max_tokens=160,
                threads=settings.cpu_threads,
                deadline=deadline,
                cancel=cancel,
                seed=42,
            )
            candidate_summary = (compacted.get("text") or "").strip()
            if candidate_summary:
                summary = candidate_summary
        except Exception:
            summary = None

    if not summary:
        summary = _fallback_summary(state.chat_summary, to_compact)

    state.chat_summary = summary
    state.chat_compacted_count = compacted_idx + len(to_compact)
    state.conversation_summary = summary
    return {
        "reason": reason,
        "compacted_messages": len(to_compact),
        "kept_recent": keep_recent,
        "tokens_before": effective_tokens,
        "tokens_after": _token_count(runtime, summary),
        "threshold_tokens": token_threshold,
    }

