"""Recurrent memory cache for long or near-capacity chat dialogues.

Rolls older turns out of the verbatim sliding window while retaining only
durable user facts, preferences, constraints, and goals in a bounded,
KV-cache-friendly recurrent state (never calling an extra LLM pass).
"""

from __future__ import annotations

import re

from backend.models.runtime import MODEL_CONFIG

CHAT_KEEP_RECENT = 8
CHAT_RAW_TRIGGER_MESSAGES = 12
CHAT_TOKEN_HIGH_WATER_RATIO = 0.70
MAX_RECURRENT_ENTRIES = 8
MAX_RECURRENT_CHARS = 520

_FILLER_RE = re.compile(
    r"^(?:hi|hey|hello|yo|sup|sups|what'?s up|how are you|ok|okay|k|cool|nice|lol|haha|thanks|thank you|bye|yes|no|yeah|nah|sure|you tell me)[!?. ]*$",
    re.I,
)
_PROFILE_RE = re.compile(
    r"\b(?:my name is|call me|i'?m called|i live in|i'?m from|i work (?:at|as|in|for)|i am a|i'?m a)\b",
    re.I,
)
_PREFERENCE_RE = re.compile(
    r"\b(?:i (?:really )?(?:like|love|prefer|enjoy|hate|dislike)|my favorite|i'?m into)\b",
    re.I,
)
_CONSTRAINT_RE = re.compile(
    r"\b(?:remember (?:that )?|don'?t forget|please always|always |never |don'?t (?:use|mention|call)|avoid )\b",
    re.I,
)
_GOAL_RE = re.compile(
    r"\b(?:my goal is|i'?m (?:working on|building|trying to|learning|planning|studying)|i want to (?:build|learn|make|create|finish))\b",
    re.I,
)

_SLOT_PRIORITY = {
    "Profile": 0,
    "Constraint": 1,
    "Preference": 2,
    "Goal": 3,
    "Fact": 4,
}


def _classify_fact(text: str) -> str | None:
    clean = " ".join(text.split()).strip()
    if not clean or len(clean) < 8 or _FILLER_RE.match(clean):
        return None
    if _PROFILE_RE.search(clean):
        return "Profile"
    if _CONSTRAINT_RE.search(clean):
        return "Constraint"
    if _PREFERENCE_RE.search(clean):
        return "Preference"
    if _GOAL_RE.search(clean):
        return "Goal"
    return None


def _parse_existing_entries(existing_summary: str | None) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    if not existing_summary:
        return entries
    for raw_line in existing_summary.splitlines():
        line = raw_line.strip().lstrip("-• ").strip()
        if not line:
            continue
        if ":" in line:
            head, body = line.split(":", 1)
            head = head.strip()
            body = body.strip()
            if head in _SLOT_PRIORITY and body:
                entries.append((head, body))
                continue
        entries.append(("Fact", line))
    return entries


def _update_recurrent_cache(
    existing_summary: str | None,
    to_compact: list[dict],
    knowledge_store=None,
) -> str:
    """Incrementally merge durable facts from rolled-off turns into the recurrent cache."""
    entries = _parse_existing_entries(existing_summary)
    seen = {body.casefold() for _, body in entries}

    def add(slot: str, body: str) -> None:
        clean = " ".join(str(body).split()).strip()
        if not clean:
            return
        if len(clean) > 120:
            clean = clean[:117] + "..."
        key = clean.casefold()
        if key in seen:
            return
        seen.add(key)
        entries.append((slot, clean))

    # Pull already-extracted non-superseded facts from ChatKnowledgeStore if available.
    if knowledge_store is not None:
        goal = getattr(knowledge_store, "user_goal", None)
        if goal:
            add("Goal", goal)
        for item in getattr(knowledge_store, "important_facts", []) or []:
            if not getattr(item, "superseded", False) and getattr(item, "fact", None):
                slot = _classify_fact(item.fact) or "Fact"
                add(slot, item.fact)

    # Extract durable user statements from the turns rolling out of the sliding window.
    for item in to_compact:
        if item.get("role") != "user":
            continue
        snippet = " ".join(str(item.get("content", "")).split()).strip()
        slot = _classify_fact(snippet)
        if slot:
            add(slot, snippet)

    if not entries:
        return ""

    # Keep highest-priority durable slots first, preferring newer entries within each slot.
    indexed = list(enumerate(entries))
    indexed.sort(key=lambda pair: (_SLOT_PRIORITY.get(pair[1][0], 9), -pair[0]))
    selected = [entry for _, entry in indexed[:MAX_RECURRENT_ENTRIES]]
    # Restore chronological order for readability.
    order = {id(entry): idx for idx, entry in enumerate(entries)}
    selected.sort(key=lambda entry: order.get(id(entry), 0))

    lines: list[str] = []
    total_chars = 0
    for slot, body in selected:
        line = f"- {slot}: {body}"
        if lines and total_chars + len(line) + 1 > MAX_RECURRENT_CHARS:
            break
        lines.append(line)
        total_chars += len(line) + 1
    return "\n".join(lines)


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
    knowledge_store=None,
) -> dict | None:
    """Roll older chat turns into the recurrent memory cache when exceeding window or capacity."""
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

    # Update the recurrent memory cache deterministically (zero LLM calls,
    # preserves KV prefix cache, drops small talk, keeps durable facts).
    summary = _update_recurrent_cache(
        state.chat_summary,
        to_compact,
        knowledge_store=knowledge_store,
    )
    kept_turns = uncompacted[-keep_recent:] if keep_recent > 0 else []
    after_text = "\n".join(
        [
            summary,
            *(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in kept_turns),
            next_user_text,
        ]
    )

    state.chat_summary = summary or None
    state.chat_compacted_count = compacted_idx + len(to_compact)
    state.conversation_summary = summary or state.conversation_summary
    return {
        "reason": reason,
        "compacted_messages": len(to_compact),
        "kept_recent": keep_recent,
        "tokens_before": effective_tokens,
        "tokens_after": _token_count(runtime, after_text),
        "threshold_tokens": token_threshold,
    }

