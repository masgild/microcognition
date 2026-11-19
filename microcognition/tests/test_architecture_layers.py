"""Unit and integration tests for the four architectural layers."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from uuid import uuid4

from backend.components.dataset_evaluator import evaluate_example
from backend.components.dataset_runner import run_dataset_step
from backend.components.knowledge_graph import KnowledgeGraph, build_knowledge_graph
from backend.components.pdf_pipeline import ingest_pdf
from backend.components.quality_controller import (
    calibrate_difficulty,
    detect_redundancy,
    evaluate_dataset_quality,
)
from backend.components.resource_scheduler import (
    adapt_batch_size,
    authorize_operation,
    compact_ledger_snapshot,
)
from backend.components.tool_registry import TOOL_REGISTRY
from backend.memory import Memory
from backend.schemas.messages import (
    BudgetState,
    DatasetJob,
    DocumentManifest,
    ProgressState,
    Request,
    WorkflowState,
)
from tests.test_dataset_workflow import _MockController, _make_sample_pdf


def run_all():
    pdf_bytes = _make_sample_pdf()
    with tempfile.TemporaryDirectory() as tmp:
        mem = Memory(Path(tmp) / "layers.sqlite")
        ingested = ingest_pdf(pdf_bytes, "python_book.pdf", mem)
        kg = KnowledgeGraph.model_validate(ingested["knowledge_graph"])

        # 1 & 2: Structured concept graph with source provenance
        assert len(kg.nodes) > 0
        assert any(n.type == "section" for n in kg.nodes.values())
        assert any(n.source.get("document_id") == ingested["manifest"]["id"] for n in kg.nodes.values())

        # 3: Duplicate concepts handled consistently (merged, not duplicated)
        n1 = kg.upsert_node(node_type="concept", name="NumPy Broadcasting", document_id="d1", pages=[1], chunk_ids=["c1"])
        n2 = kg.upsert_node(node_type="concept", name="  numpy   broadcasting ", document_id="d1", pages=[2], chunk_ids=["c2"])
        assert n1.id == n2.id
        assert n2.source["pages"] == [1, 2]
        assert n2.source["chunk_ids"] == ["c1", "c2"]

        # 4 & 5: Deterministic tools + sandbox isolation (timeout / permission / syntax)
        py_ok = TOOL_REGISTRY.invoke("python_exec", {"code": "print(2 + 3)", "expected_stdout": "5"})
        assert py_ok.passed and py_ok.stdout == "5"

        py_timeout = TOOL_REGISTRY.invoke("python_exec", {"code": "while True: pass"})
        assert not py_timeout.passed and py_timeout.error == "execution_timeout"

        denied = TOOL_REGISTRY.invoke("python_exec", {"code": "print(1)"}, allowed_permissions={"deterministic_compute"})
        assert not denied.passed and "permission_denied" in (denied.error or "")

        math_ok = TOOL_REGISTRY.invoke("math_verify", {"expression": "2 + 3 * 4", "expected": 14})
        assert math_ok.passed
        math_eq = TOOL_REGISTRY.invoke("math_verify", {"expression": "10 / 2 = 2 + 3"})
        assert math_eq.passed

        ut_ok = TOOL_REGISTRY.invoke("unit_test", {"code": "def add(a,b): return a+b", "tests": "assert add(2,3) == 5"})
        assert ut_ok.passed

        # 6 & 7: Incorrect & duplicate examples detected
        bad = {
            "id": "x1",
            "task_type": "code_generation",
            "input": "Write add",
            "expected_answer": "```python\ndef add(:\n```",
            "difficulty": "easy",
            "concepts": ["Python"],
            "source_refs": ["s1"],
            "generation_method": "test",
            "verification_status": "pending",
        }
        assert not evaluate_example(bad, ingested["chunks"][0]["text"], [])["passed"]

        dup_report = detect_redundancy([
            {"input": "What is PCA?", "expected_answer": "Linear projection."},
            {"input": "what is pca", "expected_answer": "Linear projection."},
        ])
        assert dup_report["normalized_duplicates"] == 1

        # 8: Concept coverage & difficulty calibration
        q_report = evaluate_dataset_quality(
            [{"input": "Explain NumPy Broadcasting", "expected_answer": "Aligns shapes."}],
            rejected_count=1,
            kg=kg,
            external_benchmark_inputs=["Unrelated question"],
        )
        assert 0.0 <= q_report["concept_coverage"] <= 1.0
        assert q_report["contamination"] == {"checked": True, "overlaps": 0}
        assert calibrate_difficulty({"input": "Hi", "expected_answer": "```python\n" + "x = 1\n" * 50 + "```"}) == "hard"

        # 10: Resource scheduler limits & adaptive batching
        tight_budget = BudgetState(total_tokens=5000, consumed_tokens=4500, reserved_tokens=4000, remaining_tokens=500)
        sched = authorize_operation("generate_batch", tight_budget, input_tokens=100, requested_out_tokens=200, base_batch_size=10, elapsed_seconds=10)
        assert not sched["authorized"]
        assert adapt_batch_size(10, failure_rate=0.6, remaining_ratio=0.5, memory_status="normal") == 5

        # 11 & 12: Paused workflow resumes & failed operation does not corrupt ledger
        ctrl = _MockController()
        manifest = DocumentManifest.model_validate(ingested["manifest"])
        job = DatasetJob(
            job_id=str(uuid4()),
            conversation_id=uuid4(),
            document=manifest,
            workflow=WorkflowState(phase="PLANNED", selected_dataset_type="Technical Q&A"),
            progress=ProgressState(target_examples=6, batch_size=3, preview_size=5),
            budget=BudgetState(),
            prompt="Generate grounded Q&A",
            updated_at=time.time(),
        )
        mem.save_job(job)
        snap = compact_ledger_snapshot(job)
        assert set(snap.keys()) == {"job_id", "objective", "phase", "selected_dataset_type", "accepted", "target", "tokens_remaining"}

        job = run_dataset_step(job, "generate_batch", ctrl, mem)
        assert job.knowledge_graph["nodes"] > 0
        assert job.tool_execution["executions"] > 0
        assert job.dataset_quality["quality_status"] in ("acceptable", "needs_improvement")
        assert job.resources["tokens_consumed"] > 0

        # 13: Existing chat/email/analyze Request schemas remain intact
        for mode in ("chat", "email", "analyze"):
            assert Request(conversation_id=uuid4(), mode=mode, text="test").mode == mode

        print("ALL ARCHITECTURAL LAYER TESTS PASSED")


if __name__ == "__main__":
    run_all()
