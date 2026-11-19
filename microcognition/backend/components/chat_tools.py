"""Deterministic Chat Tool Execution Layer registered with TOOL_REGISTRY."""

from __future__ import annotations

import json
import re

from backend.components.chat_knowledge import (
    ChatKnowledgeStore,
    classify_topic_transition,
    manage_chat_memory,
    resolve_chat_references,
    retrieve_chat_context,
    sanitize_untrusted_text,
)
from backend.components.safety import classify_risk
from backend.components.tool_registry import ToolRegistry, ToolResult, ToolSpec


_SOCIAL_UPDATE = re.compile(
    r"(?:hi|hey|hello|thanks|thank you)[! .]*|"
    r"i (?:just |finally )?(?:finished|completed|won|baked|painted|graduated|got promoted)\b[^.!?]*[!.]*", re.I,
)
_END_OF_REPLY = r"[\s\U0001F300-\U0001FAFF❤\ufe0f]*$"
_TRAILING_INVITATION = re.compile(
    r"(?<=[.!?])\s+(?:(?:if [^.!?]*?,\s*)?feel free to (?:ask|share|reach out)\b[^.!?]*"
    r"|let me know if you (?:have (?:any )?(?:other |more )?questions|need anything else)"
    r"|i['’]d love to hear more(?: about it)?)[.!]+" + _END_OF_REPLY, re.I,
)


def format_chat_response(text: str, *, constraints: dict | None = None, previous_response: str = "", user_request: str = "") -> dict:
    """Deterministically enforce requested formatting, JSON unwrapping, and word caps."""
    constraints = dict(constraints or {})
    cleaned = str(text or "").strip()
    fmt = str(constraints.get("format") or "").lower()

    if fmt == "json":
        unwrapped = re.sub(
            r"^\s*```(?:json)?\s*|\s*```\s*$", "", cleaned, flags=re.I
        ).strip()
        try:
            json.loads(unwrapped)
            cleaned = unwrapped
        except ValueError:
            pass
    elif fmt == "bullet points" and cleaned:
        # Normalize numbered items into '- ' bullets only if all list lines are numbered
        lines = cleaned.splitlines()
        numbered = [re.sub(r"^\s*\d+[.)]\s+", "- ", ln) for ln in lines]
        if any(re.match(r"^\s*\d+[.)]\s+", ln) for ln in lines) and not any(
            re.match(r"^\s*[-*•]\s+", ln) for ln in lines
        ):
            cleaned = "\n".join(numbered)

    # Remove only standalone stock closings after an answer, preserving
    # clarifications, requested questions, and text written for another reader.
    if (user_request or previous_response) and not fmt and not re.search(
        r"\b(?:ask|questions?|quiz|interview|survey|write|draft|compose|rewrite|translate|quote|repeat|verbatim)\b",
        user_request, re.I,
    ):
        if user_request:
            cleaned = _TRAILING_INVITATION.sub("", cleaned)
        if (_SOCIAL_UPDATE.fullmatch(user_request.strip())
                and not re.search(r"\b(?:and|but|now|help|need|stuck|wrong|problem)\b", user_request, re.I)):
            cleaned = re.sub(
                r"(?<=[.!?])\s+(?:what|how|which|when|where|do|did|would|could|can|are|is)\b[^.!?]*\?"
                + _END_OF_REPLY, "", cleaned, flags=re.I,
            )
        closing = re.search(
            r"(?<=[.!?])\s+(?:what do you think|what['’]s on your mind|does that (?:help|make sense)"
            r"|(?:do you have )?any (?:other|more) questions|anything else(?: I can help (?:you )?with)?"
            r"|would you like (?:to know more|more (?:details|information)|me to (?:elaborate|explain further|give (?:an|another) example)))\?"
            + _END_OF_REPLY,
            cleaned, re.I,
        )
        if closing and (user_request or previous_response.casefold().endswith(closing[0].strip().casefold())):
            cleaned = cleaned[:closing.start()]

    max_words = constraints.get("max_words")
    if isinstance(max_words, int) and max_words > 0 and len(cleaned.split()) > max_words:
        # Trim cleanly at the last sentence boundary fitting max_words when possible
        words = cleaned.split()
        candidate = " ".join(words[:max_words])
        last_end = max(candidate.rfind("."), candidate.rfind("!"), candidate.rfind("?"))
        if last_end >= len(candidate) // 2:
            cleaned = candidate[: last_end + 1].strip()
        else:
            cleaned = candidate.rstrip(" ,;:-") + "."

    return {"formatted": cleaned, "word_count": len(cleaned.split())}


def _tool_chat_retrieve_context(args: dict, spec: ToolSpec) -> ToolResult:
    raw_store = args.get("store")
    query = str(args.get("text") or "")
    max_chars = int(args.get("max_chars") or 1200)
    if not raw_store:
        return ToolResult(
            tool=spec.name,
            passed=True,
            data={"context_package": "", "memory_references": [], "retrieval_ms": 0.0},
        )
    store = (
        raw_store
        if isinstance(raw_store, ChatKnowledgeStore)
        else ChatKnowledgeStore.model_validate(raw_store)
    )
    trans = args.get("transition") or classify_topic_transition(query, store)
    res = args.get("resolution") or resolve_chat_references(query, store)
    out = retrieve_chat_context(store, query, res, trans, max_chars=max_chars)
    return ToolResult(tool=spec.name, passed=True, data=out)


def _tool_chat_summarize_context(args: dict, spec: ToolSpec) -> ToolResult:
    messages = list(args.get("messages") or [])
    existing = str(args.get("existing_summary") or "").strip()
    bullets: list[str] = [existing] if existing else []
    for msg in messages:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = sanitize_untrusted_text(str(msg.get("content") or ""))
        snippet = " ".join(content.split())
        if len(snippet) > 150:
            snippet = snippet[:147] + "..."
        if snippet:
            bullets.append(f"- {role}: {snippet}")
    summary = "\n".join(bullets[-6:])
    return ToolResult(
        tool=spec.name,
        passed=True,
        data={"summary": summary, "message_count": len(messages)},
    )


def _tool_chat_resolve_references(args: dict, spec: ToolSpec) -> ToolResult:
    text = str(args.get("text") or "")
    raw_store = args.get("store")
    recent_history = args.get("recent_history")
    store = (
        raw_store
        if isinstance(raw_store, ChatKnowledgeStore)
        else (ChatKnowledgeStore.model_validate(raw_store) if raw_store else None)
    )
    res = resolve_chat_references(text, store, recent_history=recent_history)
    return ToolResult(tool=spec.name, passed=True, data=res)


def _tool_chat_manage_memory(args: dict, spec: ToolSpec) -> ToolResult:
    raw_store = args.get("store")
    action = str(args.get("action") or "expire")
    if action not in ("correct", "forget", "expire"):
        return ToolResult(tool=spec.name, passed=False, exit_code=1, error=f"invalid_action:{action}")
    if not raw_store:
        return ToolResult(tool=spec.name, passed=True, data={"action": action, "changed": 0})
    store = (
        raw_store
        if isinstance(raw_store, ChatKnowledgeStore)
        else ChatKnowledgeStore.model_validate(raw_store)
    )
    res = manage_chat_memory(
        store,
        action,  # type: ignore[arg-type]
        target=str(args.get("target") or ""),
        replacement=str(args.get("replacement") or ""),
    )
    res["store"] = store.model_dump()
    return ToolResult(tool=spec.name, passed=True, data=res)


def _tool_chat_format_response(args: dict, spec: ToolSpec) -> ToolResult:
    text = str(args.get("text") or "")
    constraints = args.get("constraints") or {}
    out = format_chat_response(text, constraints=constraints)
    return ToolResult(tool=spec.name, passed=True, data=out)


def _tool_chat_safety_precheck(args: dict, spec: ToolSpec) -> ToolResult:
    text = str(args.get("text") or "")
    ctx = str(args.get("context_text") or "")
    risk = classify_risk(text, context_text=ctx)
    return ToolResult(tool=spec.name, passed=risk["risk_level"] != "high", data=risk)


def register_chat_tools(registry: ToolRegistry) -> None:
    """Register all deterministic chat tools on the shared TOOL_REGISTRY."""
    registry.register(
        ToolSpec(
            name="chat_retrieve_context",
            description="Retrieve compact active and episodic conversation memory for the current query.",
            input_schema={"store": "dict|None", "text": "str", "max_chars": "int"},
            output_schema={"context_package": "str", "memory_references": "list[str]"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_chat_retrieve_context,
    )
    registry.register(
        ToolSpec(
            name="chat_summarize_context",
            description="Deterministically summarize chat turns into a compact incremental summary.",
            input_schema={"messages": "list[dict]", "existing_summary": "str"},
            output_schema={"summary": "str", "message_count": "int"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_chat_summarize_context,
    )
    registry.register(
        ToolSpec(
            name="chat_resolve_references",
            description="Resolve anaphoric, ordinal, and earlier-topic references against working and episodic memory.",
            input_schema={"text": "str", "store": "dict|None", "recent_history": "list[dict]|None"},
            output_schema={"matched": "bool", "resolved_entities": "list[str]", "ambiguous": "bool"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_chat_resolve_references,
    )
    registry.register(
        ToolSpec(
            name="chat_manage_memory",
            description="Update, correct, forget, or expire facts in structured chat memory.",
            input_schema={"store": "dict", "action": "str", "target": "str", "replacement": "str"},
            output_schema={"action": "str", "changed": "int", "store": "dict"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_chat_manage_memory,
    )
    registry.register(
        ToolSpec(
            name="chat_format_response",
            description="Enforce chat response formatting constraints such as JSON, bullets, and word limits.",
            input_schema={"text": "str", "constraints": "dict"},
            output_schema={"formatted": "str", "word_count": "int"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_chat_format_response,
    )
    registry.register(
        ToolSpec(
            name="chat_safety_precheck",
            description="Classify risk level, prompt-injection attempts, and crisis/safety triggers deterministically.",
            input_schema={"text": "str", "context_text": "str"},
            output_schema={"risk_level": "str", "category": "str", "injection_detected": "bool"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_chat_safety_precheck,
    )

