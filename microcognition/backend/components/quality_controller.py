"""Aggregate Dataset Quality Controller: coverage, diversity, redundancy, and split integrity."""

from __future__ import annotations

import ast
import hashlib
import re
from collections import Counter

from backend.components.knowledge_graph import KnowledgeGraph


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", text.lower())).strip()


def _code_ast_signature(text: str) -> str | None:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
    code = (m.group(1) if m else text).strip()
    if not any(k in code for k in ("def ", "class ", "return ")):
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    # Structural AST dump ignoring variable/constant names where possible
    nodes = [type(n).__name__ for n in ast.walk(tree)]
    return hashlib.sha1(",".join(nodes).encode("utf-8")).hexdigest()[:12]


def calibrate_difficulty(example: dict) -> str:
    """Assign difficulty using deterministic heuristics rather than Generator self-label alone."""
    inp = str(example.get("input") or "")
    ans = str(example.get("expected_answer") or "")
    words = len(ans.split())
    has_code = "```" in ans or "def " in ans
    has_math = bool(re.search(r"[=∑∫√]|\\frac|\bstep\b|\bderive\b", ans, re.I))
    if (has_code and words > 45) or (has_math and words > 40) or words > 90:
        return "hard"
    if has_code or has_math or words > 28 or len(inp.split()) > 14:
        return "medium"
    return "easy"


def detect_redundancy(examples: list[dict]) -> dict:
    """Run exact hash, normalized hash, and AST structural duplicate checks."""
    exact_seen: set[str] = set()
    norm_seen: set[str] = set()
    ast_seen: set[str] = set()
    exact_dups = 0
    norm_dups = 0
    ast_dups = 0

    for ex in examples:
        inp = str(ex.get("input") or "")
        ans = str(ex.get("expected_answer") or "")
        eh = hashlib.sha256(inp.strip().encode("utf-8")).hexdigest()
        if eh in exact_seen:
            exact_dups += 1
        exact_seen.add(eh)

        nh = hashlib.sha256(_norm_text(inp).encode("utf-8")).hexdigest()
        if nh in norm_seen:
            norm_dups += 1
        norm_seen.add(nh)

        sig = _code_ast_signature(ans)
        if sig:
            if sig in ast_seen:
                ast_dups += 1
            ast_seen.add(sig)

    total_dups = max(exact_dups, norm_dups) + ast_dups
    return {
        "exact_duplicates": exact_dups,
        "normalized_duplicates": norm_dups,
        "structural_code_duplicates": ast_dups,
        "total_duplicates": total_dups,
        "duplicate_rate": round(total_dups / max(1, len(examples)), 3),
    }


def evaluate_dataset_quality(
    accepted_examples: list[dict],
    rejected_count: int,
    kg: KnowledgeGraph | None = None,
    target_difficulty: dict[str, float] | None = None,
    external_benchmark_inputs: list[str] | None = None,
) -> dict:
    """Compute aggregate quality metrics and targeted feedback requests."""
    target_difficulty = target_difficulty or {"easy": 0.30, "medium": 0.50, "hard": 0.20}

    # 1. Concept coverage against Knowledge Graph
    kg_concepts = (
        [n.name for n in kg.nodes.values() if n.type in ("concept", "algorithm", "definition")]
        if kg is not None
        else []
    )
    concept_counts: Counter[str] = Counter()
    for ex in accepted_examples:
        text = f"{ex.get('input', '')} {ex.get('expected_answer', '')}".lower()
        ex_concepts = [str(c).lower() for c in (ex.get("concepts") or [])]
        for c in kg_concepts:
            cl = c.lower()
            if cl in ex_concepts or cl in text:
                concept_counts[c] += 1

    covered = [c for c in kg_concepts if concept_counts[c] > 0]
    underrepresented = [c for c in kg_concepts if concept_counts[c] == 0][:10]
    coverage = round(len(covered) / max(1, len(kg_concepts)), 3) if kg_concepts else 1.0

    # 2. Calibrated difficulty distribution
    diff_counts = Counter(calibrate_difficulty(ex) for ex in accepted_examples)
    total_acc = len(accepted_examples)
    diff_dist = {
        k: round(diff_counts[k] / max(1, total_acc), 3)
        for k in ("easy", "medium", "hard")
    }

    # 3. Redundancy
    redundancy = detect_redundancy(accepted_examples)

    # 4. External benchmark contamination check (only if reference set supplied)
    contamination: dict = {"checked": False, "overlaps": 0}
    if external_benchmark_inputs:
        bench_norms = {_norm_text(b) for b in external_benchmark_inputs if b.strip()}
        overlaps = sum(
            1 for ex in accepted_examples if _norm_text(str(ex.get("input") or "")) in bench_norms
        )
        contamination = {"checked": True, "overlaps": overlaps}

    # 5. Feedback requests for underrepresented concepts or difficulty gaps
    feedback_requests: list[dict] = []
    for concept in underrepresented[:3]:
        feedback_requests.append(
            {
                "concept": concept,
                "count": 3,
                "prompt": f"Generate 3 additional examples specifically covering '{concept}'.",
            }
        )

    quality_status = (
        "acceptable"
        if total_acc > 0 and redundancy["duplicate_rate"] <= 0.25 and (not kg_concepts or coverage >= 0.2)
        else "needs_improvement"
    )

    return {
        "total_examples": total_acc + rejected_count,
        "accepted_examples": total_acc,
        "rejected_examples": rejected_count,
        "concept_coverage": coverage,
        "covered_concepts": covered[:20],
        "underrepresented_concepts": underrepresented,
        "duplicate_rate": redundancy["duplicate_rate"],
        "redundancy": redundancy,
        "difficulty_distribution": diff_dist,
        "target_difficulty": target_difficulty,
        "contamination": contamination,
        "feedback_requests": feedback_requests,
        "quality_status": quality_status,
    }
