"""Multi-resource scheduler for tokens, context window, wall time, memory, and retries."""

from __future__ import annotations

import os
from pathlib import Path

from backend.components.budget import check_allowance
from backend.models.runtime import MODEL_CONFIG
from backend.schemas.messages import BudgetState, DatasetJob

OPERATION_PRIORITIES = {
    "persist_state": 1,
    "validate_examples": 2,
    "retrieve_knowledge": 3,
    "generate_batch": 4,
    "semantic_enrichment": 5,
    "quality_feedback": 6,
}


def read_system_resources() -> dict:
    """Read real OS memory and CPU load when available; never invent measurements."""
    mem_available_mb: int | None = None
    mem_status = "unknown"
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    mem_available_mb = kb // 1024
                    mem_status = "low" if mem_available_mb < 512 else "normal"
                    break
        except Exception:
            pass

    cpu_load_1m: float | None = None
    if hasattr(os, "getloadavg"):
        try:
            cpu_load_1m = round(os.getloadavg()[0], 2)
        except OSError:
            pass

    return {
        "mem_available_mb": mem_available_mb,
        "memory_status": mem_status,
        "cpu_load_1m": cpu_load_1m,
    }


def adapt_batch_size(
    base_batch_size: int,
    *,
    failure_rate: float,
    remaining_ratio: float,
    memory_status: str,
) -> int:
    """Adapt batch size downward under pressure; never inflate just for short outputs."""
    size = max(1, base_batch_size)
    if memory_status == "low" or remaining_ratio < 0.25 or failure_rate > 0.45:
        size = max(1, size // 2)
    return size


def authorize_operation(
    op_name: str,
    budget: BudgetState,
    *,
    input_tokens: int,
    requested_out_tokens: int,
    base_batch_size: int,
    elapsed_seconds: float,
    max_wall_seconds: float = 1800.0,
    failure_rate: float = 0.0,
) -> dict:
    """Authorize or throttle an upcoming operation against all tracked resources."""
    sys_res = read_system_resources()
    ctx_limit = int(MODEL_CONFIG["shared"].get("context_tokens", 2048))
    priority = OPERATION_PRIORITIES.get(op_name, 5)

    if elapsed_seconds >= max_wall_seconds:
        return {
            "authorized": False,
            "priority": priority,
            "adjusted_batch_size": 0,
            "adjusted_max_tokens": 0,
            "adjusted_context_chars": 0,
            "reason": "Wall-clock time limit reached.",
            **sys_res,
        }

    # Defer optional operations if memory is low or < 20% budget remains
    remaining_ratio = budget.remaining_tokens / max(1, budget.total_tokens)
    if priority >= 5 and (sys_res["memory_status"] == "low" or remaining_ratio < 0.2):
        return {
            "authorized": False,
            "priority": priority,
            "adjusted_batch_size": 0,
            "adjusted_max_tokens": 0,
            "adjusted_context_chars": 0,
            "reason": "Optional operation deferred due to resource constraints.",
            **sys_res,
        }

    # Respect context-window limit (leave room for output tokens)
    safe_ctx_chars = 1800
    if input_tokens + requested_out_tokens > ctx_limit:
        safe_ctx_chars = max(600, (ctx_limit - min(requested_out_tokens, 512)) * 3)

    allowed, adj_out, reason = check_allowance(
        budget, input_tokens, requested_out_tokens
    )
    adj_batch = adapt_batch_size(
        base_batch_size,
        failure_rate=failure_rate,
        remaining_ratio=remaining_ratio,
        memory_status=sys_res["memory_status"],
    )
    return {
        "authorized": allowed,
        "priority": priority,
        "adjusted_batch_size": adj_batch if allowed else 0,
        "adjusted_max_tokens": adj_out,
        "adjusted_context_chars": safe_ctx_chars,
        "reason": reason,
        **sys_res,
    }


def compact_ledger_snapshot(job: DatasetJob) -> dict:
    """Return a minimal ledger summary for orchestration (never full history)."""
    return {
        "job_id": job.job_id,
        "objective": job.objective,
        "phase": job.workflow.phase,
        "selected_dataset_type": job.workflow.selected_dataset_type,
        "accepted": job.progress.accepted,
        "target": job.progress.target_examples,
        "tokens_remaining": job.budget.remaining_tokens,
    }
