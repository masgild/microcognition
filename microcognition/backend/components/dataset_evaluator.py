"""Hierarchical evaluator for synthetic dataset examples."""

from __future__ import annotations

import ast
import re

from backend.components.tool_registry import TOOL_REGISTRY

REQUIRED_FIELDS = (
    "id",
    "task_type",
    "input",
    "expected_answer",
    "difficulty",
    "concepts",
    "source_refs",
    "generation_method",
    "verification_status",
)

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S | re.I)
_ALLOWED_EVAL_PERMS = {"sandbox_exec", "deterministic_compute"}


def _extract_python_code(text: str) -> str | None:
    match = _CODE_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    if any(kw in text for kw in ("def ", "import ", "assert ", "return ")):
        return text.strip()
    return None


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]{3,}", text.lower()))


def is_near_duplicate(
    candidate_input: str,
    existing_inputs: list[str],
    threshold: float = 0.78,
) -> bool:
    """Check exact or Jaccard near-duplicate against accepted inputs."""
    norm = candidate_input.strip().lower()
    if not norm:
        return True
    cand_toks = _tokens(norm)
    for prev in existing_inputs:
        prev_norm = prev.strip().lower()
        if norm == prev_norm:
            return True
        prev_toks = _tokens(prev_norm)
        if not cand_toks or not prev_toks:
            continue
        jaccard = len(cand_toks & prev_toks) / len(cand_toks | prev_toks)
        if jaccard >= threshold:
            return True
    return False


def evaluate_example(
    example: dict,
    source_chunk: str,
    existing_inputs: list[str],
    evaluator=None,
) -> dict:
    """Run hierarchical validation on a single generated dataset example via ToolRegistry."""
    tool_stats = {"executions": 0, "passed": 0, "failed": 0}

    def run_tool(name: str, args: dict):
        res = TOOL_REGISTRY.invoke(name, args, allowed_permissions=_ALLOWED_EVAL_PERMS)
        tool_stats["executions"] += 1
        if res.passed:
            tool_stats["passed"] += 1
        else:
            tool_stats["failed"] += 1
        return res

    # 1. Schema & syntax validation
    schema_res = run_tool(
        "schema_validate",
        {"record": example, "required_fields": list(REQUIRED_FIELDS)},
    )
    if not schema_res.passed:
        return {
            "passed": False,
            "verification_method": "schema_validation",
            "confidence": 1.0,
            "error_category": schema_res.error,
            "repair_eligible": True,
            "tool_stats": tool_stats,
        }

    inp = str(example.get("input") or "").strip()
    ans = str(example.get("expected_answer") or "").strip()
    if len(inp) < 6 or len(ans) < 6:
        return {
            "passed": False,
            "verification_method": "schema_validation",
            "confidence": 1.0,
            "error_category": "empty_or_trivial_content",
            "repair_eligible": True,
            "tool_stats": tool_stats,
        }

    # 2. Duplicate / near-duplicate check
    if is_near_duplicate(inp, existing_inputs):
        return {
            "passed": False,
            "verification_method": "deduplication",
            "confidence": 1.0,
            "error_category": "duplicate_example",
            "repair_eligible": False,
            "tool_stats": tool_stats,
        }

    # 3. Deterministic execution for Python code tasks
    task_type = str(example.get("task_type") or "").lower()
    if any(k in task_type for k in ("code", "debug", "algorithm", "optim", "challenge")):
        code = _extract_python_code(ans)
        if code and ("def " in code or "assert " in code):
            py_res = run_tool("python_exec", {"code": code})
            if not py_res.passed:
                return {
                    "passed": False,
                    "verification_method": "python_sandbox_execution",
                    "confidence": 1.0,
                    "error_category": py_res.error,
                    "repair_eligible": True,
                    "tool_stats": tool_stats,
                }

    # 4. Grounding check via source_verify tool
    if source_chunk.strip():
        src_res = run_tool(
            "source_verify",
            {"claim": inp + " " + ans, "evidence": source_chunk},
        )
        if not src_res.passed:
            return {
                "passed": False,
                "verification_method": "grounding_check",
                "confidence": 0.9,
                "error_category": src_res.error,
                "repair_eligible": True,
                "tool_stats": tool_stats,
            }

    # 5. TinyBERT cross-encoder semantic relevance evaluation
    confidence: float | None = None
    if evaluator is not None and source_chunk.strip():
        report = evaluator.evaluate(inp, source_chunk[:1200], response=ans[:1200])
        confidence = float(report.relevance_logit)
        if confidence < -5.5:
            return {
                "passed": False,
                "verification_method": "tinybert_relevance",
                "confidence": confidence,
                "error_category": "low_source_relevance",
                "repair_eligible": True,
                "tool_stats": tool_stats,
            }

    return {
        "passed": True,
        "verification_method": (
            "python_sandbox+tinybert" if "code" in task_type else "schema+grounding+tinybert"
        ),
        "confidence": confidence,
        "error_category": None,
        "repair_eligible": False,
        "tool_stats": tool_stats,
    }

