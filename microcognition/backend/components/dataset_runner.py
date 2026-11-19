"""Orchestrated PDF-to-Dataset discovery, batched generation, evaluation, and export."""

from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from uuid import uuid4

from backend.components.budget import check_allowance, estimate_tokens, record_usage
from backend.components.dataset_evaluator import evaluate_example
from backend.components.generator import chatml
from backend.components.knowledge_graph import KnowledgeGraph, build_knowledge_graph
from backend.components.quality_controller import evaluate_dataset_quality
from backend.components.resource_scheduler import authorize_operation, read_system_resources
from backend.memory import Memory
from backend.models.runtime import MODEL_CONFIG
from backend.schemas.messages import BudgetState, DatasetJob

_JSON_BLOCK_RE = re.compile(r"```(?:json|jsonl)?\s*\n(.*?)```", re.S | re.I)


def _strip_fences(text: str) -> str:
    m = _JSON_BLOCK_RE.search(text.strip())
    return (m.group(1) if m else text).strip()


def _parse_json_list(text: str) -> list[dict]:
    clean = _strip_fences(text)
    if not clean:
        return []
    try:
        parsed = json.loads(clean)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
        if isinstance(parsed, dict):
            return [parsed]
    except ValueError:
        pass
    items: list[dict] = []
    for line in clean.splitlines():
        line = line.strip().rstrip(",")
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                items.append(obj)
        except ValueError:
            continue
    return items


def _fallback_recommendations(manifest: dict) -> list[dict]:
    knowledge = manifest.get("knowledge") or {}
    concepts = knowledge.get("concepts") or ["Core concepts"]
    has_code = bool(knowledge.get("code_available"))
    has_math = bool(knowledge.get("math_content"))
    recs = [
        {
            "name": "Technical Question Answering",
            "learning_objective": "Answer conceptual and practical questions grounded in the document.",
            "input_format": "Technical question",
            "target_output_format": "Concise grounded explanation",
            "concepts": concepts[:5],
            "difficulty": "medium",
            "verification_method": "grounding_check + tinybert_relevance",
            "limitations": "Conceptual answers require source grounding rather than execution.",
            "example": {"input": f"Explain {concepts[0]} as presented in the text.", "expected_answer": "..."},
            "rank_score": 0.92,
        },
        {
            "name": "Concept Comparison",
            "learning_objective": "Contrast related methods, trade-offs, and use cases.",
            "input_format": "Two related concepts or approaches",
            "target_output_format": "Structured differences and trade-offs",
            "concepts": concepts[:6],
            "difficulty": "medium",
            "verification_method": "grounding_check + tinybert_relevance",
            "limitations": "Depends on sections that discuss multiple methods.",
            "example": {"input": f"Compare {concepts[0]} and {concepts[min(1, len(concepts)-1)]}.", "expected_answer": "..."},
            "rank_score": 0.85,
        },
        {
            "name": "Instruction Following",
            "learning_objective": "Solve constrained tasks using facts from the book.",
            "input_format": "Task with explicit constraints",
            "target_output_format": "Solution satisfying constraints",
            "concepts": concepts[:5],
            "difficulty": "medium",
            "verification_method": "schema_validation + grounding_check",
            "limitations": "Constraint satisfaction checked deterministically.",
            "example": {"input": f"Summarize {concepts[0]} in two sentences.", "expected_answer": "..."},
            "rank_score": 0.82,
        },
    ]
    if has_code:
        recs.insert(
            0,
            {
                "name": "Code Generation & Debugging",
                "learning_objective": "Generate or repair Python implementations grounded in the book.",
                "input_format": "Programming task or buggy snippet",
                "target_output_format": "Correct Python code and explanation",
                "concepts": concepts[:5],
                "difficulty": "hard",
                "verification_method": "python_sandbox_execution + tinybert_relevance",
                "limitations": "Requires self-contained executable snippets.",
                "example": {"input": f"Implement a Python function demonstrating {concepts[0]}.", "expected_answer": "def example(): ..."},
                "rank_score": 0.96,
            },
        )
    if has_math:
        recs.insert(
            1 if has_code else 0,
            {
                "name": "Mathematical Reasoning",
                "learning_objective": "Solve quantitative or statistical problems step by step.",
                "input_format": "Numerical or analytical problem",
                "target_output_format": "Step-by-step derivation and final answer",
                "concepts": concepts[:5],
                "difficulty": "hard",
                "verification_method": "deterministic_math_check + grounding_check",
                "limitations": "Symbolic equivalence beyond numeric checks is limited.",
                "example": {"input": f"Derive the key formula for {concepts[0]}.", "expected_answer": "..."},
                "rank_score": 0.90,
            },
        )
    recs.sort(key=lambda r: float(r.get("rank_score", 0.5)), reverse=True)
    return recs


def recommend_datasets(
    doc_hash: str,
    runtime,
    memory: Memory,
    budget: BudgetState | None = None,
) -> tuple[list[dict], BudgetState, bool]:
    """Generate and rank dataset recommendations from a cached document manifest."""
    budget = budget or BudgetState()
    cached = memory.get_document_cache(doc_hash)
    if not cached:
        raise ValueError("Document not found in cache. Upload and index the PDF first.")
    if cached.get("recommendations"):
        return cached["recommendations"], budget, True

    manifest = cached["manifest"]
    knowledge = manifest.get("knowledge") or {}
    chunks = cached.get("chunks") or []
    sample_idx = len(chunks) // 6 if len(chunks) > 6 else 0
    excerpt = chunks[sample_idx]["text"][:1000] if chunks else ""

    summary_payload = {
        "filename": manifest["filename"],
        "pages": manifest["pages"],
        "subjects": knowledge.get("major_subjects", [])[:8],
        "concepts": knowledge.get("concepts", [])[:15],
        "code_available": knowledge.get("code_available", False),
        "math_content": knowledge.get("math_content", False),
        "excerpt": excerpt,
    }
    prompt_str = chatml(
        "You are a dataset architect. Given a book summary, return a JSON array of 3-4 recommended ML dataset types. "
        "Each object must have keys: name, learning_objective, input_format, target_output_format, concepts, difficulty, verification_method, limitations, example.",
        [("user", json.dumps(summary_payload, ensure_ascii=False))],
    )
    in_tok = estimate_tokens(prompt_str, runtime)
    allowed, max_out, _ = check_allowance(budget, in_tok, 512)
    recs: list[dict] = []
    if allowed and runtime is not None:
        res = runtime.complete(
            prompt_str,
            max_tokens=max_out,
            temperature=0.2,
            threads=getattr(runtime, "threads", 4),
            deadline=time.perf_counter() + 60.0,
            cancel=threading.Event(),
        )
        out_tok = estimate_tokens(res["text"], runtime)
        budget = record_usage(budget, in_tok, out_tok)
        parsed = _parse_json_list(res["text"])
        for item in parsed:
            if item.get("name") and item.get("learning_objective"):
                item.setdefault("input_format", "Prompt or question")
                item.setdefault("target_output_format", "Grounded answer")
                item.setdefault("concepts", knowledge.get("concepts", [])[:4])
                item.setdefault("difficulty", "medium")
                item.setdefault("verification_method", "grounding_check + tinybert_relevance")
                item.setdefault("limitations", "Requires source grounding.")
                item.setdefault("example", {"input": "...", "expected_answer": "..."})
                item["rank_score"] = 0.9 if knowledge.get("code_available") and "code" in str(item["name"]).lower() else 0.85
                recs.append(item)

    if len(recs) < 3:
        fallback = _fallback_recommendations(manifest)
        existing_names = {r["name"].lower() for r in recs}
        for f in fallback:
            if f["name"].lower() not in existing_names:
                recs.append(f)
        recs.sort(key=lambda r: float(r.get("rank_score", 0.5)), reverse=True)

    cached["recommendations"] = recs[:5]
    memory.save_document_cache(doc_hash, cached, time.time())
    return cached["recommendations"], budget, False


def create_generation_plan(job: DatasetJob) -> dict:
    concepts = job.document.concepts[:20] or ["General"]
    return {
        "schema": [
            "id",
            "task_type",
            "input",
            "expected_answer",
            "difficulty",
            "concepts",
            "source_refs",
            "generation_method",
            "verification_status",
        ],
        "target_examples": job.progress.target_examples,
        "covered_concepts": concepts,
        "difficulty_distribution": {"easy": 0.25, "medium": 0.5, "hard": 0.25},
        "task_distribution": {job.workflow.selected_dataset_type or "dataset": 1.0},
        "verification_methods": job.document.knowledge.get(
            "verification_strategies", ["schema_validation", "grounding_check"]
        ),
        "sampling_strategy": "sequential_substantive_chunks",
    }


def _is_substantive_chunk(chunk: dict) -> bool:
    text = chunk.get("text", "")
    if len(text) < 180:
        return False
    lower = text[:300].lower()
    if any(tok in lower for tok in ("table of contents", "all rights reserved", "isbn ")):
        return False
    return True


def _pick_next_chunk(chunks: list[dict], start_idx: int) -> tuple[int, dict | None]:
    for idx in range(start_idx, len(chunks)):
        if _is_substantive_chunk(chunks[idx]):
            return idx, chunks[idx]
    return len(chunks), None


def run_dataset_step(
    job: DatasetJob,
    action: str,
    controller,
    memory: Memory,
    max_output_tokens: int = 640,
) -> DatasetJob:
    """Execute one bounded workflow step (preview, generate_batch, pause, resume)."""
    if action == "pause":
        job.workflow.phase = "PAUSED"
        job.workflow.current_step = "paused"
        job.status = "paused"
        job.updated_at = time.time()
        return memory.save_job(job)

    cached = memory.get_document_cache(job.document.hash)
    if not cached:
        job.status = "failed"
        job.workflow.phase = "FAILED"
        job.errors.append({"error": "Document cache missing for job.", "at": time.time()})
        return memory.save_job(job)

    chunks = cached.get("chunks") or []
    kg_raw = cached.get("knowledge_graph")
    kg = (
        KnowledgeGraph.model_validate(kg_raw)
        if kg_raw
        else build_knowledge_graph(cached["manifest"], chunks)
    )
    job.knowledge_graph = kg.summary()

    is_preview = action == "preview"
    target_limit = (
        min(job.progress.preview_size, job.progress.target_examples)
        if is_preview
        else job.progress.target_examples
    )
    current_pool = job.preview_examples if is_preview else job.accepted_examples

    if len(current_pool) >= target_limit:
        if is_preview:
            job.workflow.phase = "PREVIEW"
            job.status = "paused"
        else:
            job.workflow.phase = "COMPLETED"
            job.status = "completed"
        job.updated_at = time.time()
        return memory.save_job(job)

    step_start = time.perf_counter()
    prior_elapsed = float(job.resources.get("elapsed_seconds", 0.0))
    job.workflow.phase = "PREVIEW" if is_preview else "GENERATING"
    job.workflow.current_step = "preview" if is_preview else "generate_batch"
    job.status = "running"

    batch_goal = (
        target_limit - len(current_pool)
        if is_preview
        else min(job.progress.batch_size, target_limit - len(current_pool))
    )
    batch_accepted = 0
    consecutive_failures = 0
    if not is_preview:
        # Approval promotes the validated preview before consuming another source chunk.
        # A short PDF may have no unprocessed chunks after its preview.
        approved_ids = {example["id"] for example in current_pool}
        preview = [example for example in job.preview_examples if example["id"] not in approved_ids]
        promoted = preview[:batch_goal]
        current_pool.extend(promoted)
        batch_accepted = len(promoted)
        job.progress.accepted = len(current_pool)
    existing_inputs = [
        str(ex.get("input", ""))
        for ex in (job.accepted_examples + job.preview_examples)
    ]

    while batch_accepted < batch_goal and job.progress.next_chunk_index < len(chunks):
        chunk_idx, chunk = _pick_next_chunk(chunks, job.progress.next_chunk_index)
        if chunk is None:
            job.progress.next_chunk_index = len(chunks)
            break

        # Query Knowledge Graph for concepts relevant to this chunk's section
        kg_nodes = kg.query_concepts([chunk.get("section", "")], limit=4)
        kg_hint = ", ".join(n.name for n in kg_nodes) if kg_nodes else chunk.get("section", "")

        need = min(3, batch_goal - batch_accepted)
        system = (
            f"Generate {need} synthetic training examples for dataset type '{job.workflow.selected_dataset_type}'. "
            f"Goal: {job.prompt}. Key concepts: {kg_hint}. Output ONLY a JSON array of objects with keys: "
            "input, expected_answer, difficulty (easy|medium|hard), concepts (list of strings). "
            "Ground every example strictly in the supplied source chunk."
        )
        prompt_str = chatml(
            system,
            [("user", f"Source ({chunk['source_id']}, {chunk['section']}):\n{chunk['text'][:1800]}")],
        )
        in_tok = estimate_tokens(prompt_str, controller.runtime)
        failure_rate = job.progress.rejected / max(1, job.progress.generated)
        elapsed_total = prior_elapsed + (time.perf_counter() - step_start)
        sched = authorize_operation(
            "generate_batch",
            job.budget,
            input_tokens=in_tok,
            requested_out_tokens=max_output_tokens,
            base_batch_size=batch_goal - batch_accepted,
            elapsed_seconds=elapsed_total,
            failure_rate=failure_rate,
        )
        if not sched["authorized"]:
            job.workflow.phase = "PAUSED"
            job.workflow.current_step = "budget_paused"
            job.status = "paused"
            job.resources.update(
                {
                    "tokens_consumed": job.budget.consumed_tokens,
                    "tokens_remaining": job.budget.remaining_tokens,
                    "elapsed_seconds": round(elapsed_total, 2),
                    "memory_status": sched["memory_status"],
                }
            )
            job.errors.append({"error": sched["reason"], "chunk": chunk_idx, "at": time.time()})
            job.updated_at = time.time()
            return memory.save_job(job)

        adjusted_out = sched["adjusted_max_tokens"]
        res = controller.runtime.complete(
            prompt_str,
            max_tokens=adjusted_out,
            temperature=0.25,
            threads=getattr(controller.runtime, "threads", 4),
            deadline=time.perf_counter() + 60.0,
            cancel=threading.Event(),
        )
        out_tok = estimate_tokens(res["text"], controller.runtime)
        job.budget = record_usage(job.budget, in_tok, out_tok)

        raw_items = _parse_json_list(res["text"])
        if not raw_items:
            consecutive_failures += 1
            job.progress.rejected += 1
            job.rejected_examples.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "error_category": "invalid_json_output",
                    "raw": res["text"][:300],
                }
            )
            if consecutive_failures > job.progress.max_retries:
                job.progress.next_chunk_index = chunk_idx + 1
                consecutive_failures = 0
            continue

        consecutive_failures = 0
        for raw in raw_items:
            if batch_accepted >= batch_goal:
                break
            ex = {
                "id": f"{job.job_id[:8]}-{uuid4().hex[:8]}",
                "task_type": job.workflow.selected_dataset_type or "dataset",
                "input": str(raw.get("input") or "").strip(),
                "expected_answer": str(raw.get("expected_answer") or raw.get("output") or "").strip(),
                "difficulty": str(raw.get("difficulty") or "medium").lower(),
                "concepts": raw.get("concepts") if isinstance(raw.get("concepts"), list) else [chunk["section"]],
                "source_refs": [chunk["source_id"]],
                "generation_method": "qwen_instruct_chunked",
                "verification_status": "pending",
            }
            ev = evaluate_example(
                ex,
                chunk["text"],
                existing_inputs,
                evaluator=controller.evaluator,
            )
            tstats = ev.get("tool_stats") or {}
            job.tool_execution["executions"] = job.tool_execution.get("executions", 0) + tstats.get("executions", 0)
            job.tool_execution["passed"] = job.tool_execution.get("passed", 0) + tstats.get("passed", 0)
            job.tool_execution["failed"] = job.tool_execution.get("failed", 0) + tstats.get("failed", 0)
            job.progress.generated += 1
            if ev["passed"]:
                ex["verification_status"] = "passed"
                ex["verification"] = ev
                current_pool.append(ex)
                existing_inputs.append(ex["input"])
                job.progress.accepted = len(job.accepted_examples)
                batch_accepted += 1
            else:
                ex["verification_status"] = "rejected"
                ex["verification"] = ev
                job.rejected_examples.append(ex)
                job.progress.rejected += 1

        job.progress.next_chunk_index = chunk_idx + 1
        # Persist checkpoint after every processed chunk
        job.updated_at = time.time()
        memory.save_job(job)

    if is_preview:
        if "preview" not in job.workflow.completed_steps:
            job.workflow.completed_steps.append("preview")
        job.workflow.phase = "PREVIEW"
        job.status = "paused"
    else:
        job.progress.last_completed_batch += 1
        if (
            len(job.accepted_examples) >= job.progress.target_examples
            or job.progress.next_chunk_index >= len(chunks)
        ):
            if "generate" not in job.workflow.completed_steps:
                job.workflow.completed_steps.append("generate")
            job.workflow.phase = "COMPLETED"
            job.workflow.current_step = "done"
            job.status = "completed"
        else:
            job.workflow.phase = "PAUSED"
            job.workflow.current_step = "awaiting_next_batch"
            job.status = "paused"

    # Update aggregate Dataset Quality Controller report and Resource accounting
    pool_for_quality = job.accepted_examples if job.accepted_examples else job.preview_examples
    q_report = evaluate_dataset_quality(pool_for_quality, job.progress.rejected, kg=kg)
    job.dataset_quality = {
        "coverage": q_report["concept_coverage"],
        "duplicates": q_report["redundancy"]["total_duplicates"],
        "quality_status": q_report["quality_status"],
        "report": q_report,
    }
    sys_res = read_system_resources()
    job.resources = {
        "tokens_consumed": job.budget.consumed_tokens,
        "tokens_remaining": job.budget.remaining_tokens,
        "elapsed_seconds": round(prior_elapsed + (time.perf_counter() - step_start), 2),
        "memory_status": sys_res["memory_status"],
    }

    job.updated_at = time.time()
    return memory.save_job(job)


def export_dataset(job: DatasetJob) -> dict:
    """Export accepted examples into train/eval JSONL splits (grouped by concept) + manifest."""
    examples = job.accepted_examples
    # Group by primary concept so near-duplicate problem families stay in the same split
    families: dict[str, list[dict]] = {}
    for ex in examples:
        concepts = ex.get("concepts") or ["general"]
        key = str(concepts[0]).strip().lower()
        families.setdefault(key, []).append(ex)

    train: list[dict] = []
    eval_split: list[dict] = []
    total = len(examples)
    eval_target = max(1, int(round(total * 0.15))) if total >= 5 else 0
    for _family, items in sorted(families.items(), key=lambda kv: len(kv[1])):
        if len(eval_split) < eval_target and len(train) > 0:
            eval_split.extend(items)
        else:
            train.extend(items)

    concept_dist = Counter(
        str(c) for ex in examples for c in (ex.get("concepts") or ["general"])
    )
    diff_dist = Counter(str(ex.get("difficulty") or "medium") for ex in examples)

    manifest = {
        "job_id": job.job_id,
        "source_document": {
            "id": job.document.id,
            "hash": job.document.hash,
            "filename": job.document.filename,
            "pages": job.document.pages,
            "copyright_notice": job.document.metadata.get("copyright_notice"),
        },
        "dataset_type": job.workflow.selected_dataset_type,
        "counts": {
            "total_accepted": len(examples),
            "train": len(train),
            "eval": len(eval_split),
            "rejected": job.progress.rejected,
        },
        "concept_distribution": dict(concept_dist),
        "difficulty_distribution": dict(diff_dist),
        "validation_statistics": {
            "accepted": job.progress.accepted,
            "rejected": job.progress.rejected,
            "acceptance_rate": round(
                job.progress.accepted / max(1, job.progress.generated), 3
            ),
        },
        "generation_configuration": {
            "prompt": job.prompt,
            "format": job.format,
            "plan": job.plan,
            "budget": job.budget.model_dump(),
        },
        "models": {
            "interpreter": MODEL_CONFIG["interpreter"]["directory"],
            "orchestrator_and_generator": MODEL_CONFIG["shared"]["artifact"],
            "evaluator": MODEL_CONFIG["evaluator"]["directory"],
        },
        "limitations": [
            "Generated by a compact local model (Qwen Instruct) and filtered by deterministic + TinyBERT checks.",
            "Examples are synthetic and should be reviewed before high-stakes training.",
        ],
    }

    return {
        "train_jsonl": "\n".join(json.dumps(x, ensure_ascii=False) for x in train),
        "eval_jsonl": "\n".join(json.dumps(x, ensure_ascii=False) for x in eval_split),
        "manifest": manifest,
    }
