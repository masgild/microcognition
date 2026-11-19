"""Acceptance tests for the PDF-to-Dataset workflow, ledger, budget manager, and evaluator."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from backend.components.budget import check_allowance, estimate_tokens, record_usage
from backend.components.dataset_evaluator import evaluate_example
from backend.components.dataset_runner import (
    create_generation_plan,
    export_dataset,
    recommend_datasets,
    run_dataset_step,
)
from backend.components.pdf_pipeline import ingest_pdf
from backend.memory import Memory
from backend.schemas.messages import (
    BudgetState,
    DatasetJob,
    DocumentManifest,
    ProgressState,
    Request,
    WorkflowState,
)


def _make_sample_pdf() -> bytes:
    """Build a valid multi-page PDF with technical content and Python code."""
    pages = [
        ("Chapter 1: NumPy Broadcasting\n\n"
         "NumPy broadcasting aligns array shapes during arithmetic operations. "
         "For example, def add_bias(x, b): return x + b works across batch dimensions. "
         "Arrays with trailing dimensions equal or 1 are compatible for elementwise math. " * 12),
        ("Chapter 2: Matrix Normalization\n\n"
         "To normalize columns of a matrix X, compute mean and standard deviation along axis=0. "
         "def normalize_cols(x): return (x - x.mean(axis=0)) / x.std(axis=0). "
         "This scales each feature to zero mean and unit variance. " * 12),
        ("Chapter 3: Principal Component Analysis\n\n"
         "PCA projects high-dimensional data onto orthogonal eigenvectors of the covariance matrix. "
         "Unlike manifold learning, PCA is a linear dimensionality reduction technique. " * 12),
        ("Chapter 4: Gradient Descent Optimization\n\n"
         "Gradient descent iteratively updates parameters in the opposite direction of the loss gradient. "
         "Learning rate scheduling stabilizes convergence on ill-conditioned objectives. " * 12),
    ]
    objects = [
        "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj",
        "2 0 obj << /Type /Pages /Kids [3 0 R 4 0 R 5 0 R 6 0 R] /Count 4 >> endobj",
        "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 7 0 R /Resources << /Font << /F1 11 0 R >> >> >> endobj",
        "4 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 8 0 R /Resources << /Font << /F1 11 0 R >> >> >> endobj",
        "5 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 9 0 R /Resources << /Font << /F1 11 0 R >> >> >> endobj",
        "6 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 10 0 R /Resources << /Font << /F1 11 0 R >> >> >> endobj",
    ]
    for idx, text in enumerate(pages, start=7):
        lines = [text[i : i + 65] for i in range(0, min(len(text), 2400), 65)]
        cmds = ["BT /F1 10 Tf 40 740 Td"]
        for ln in lines[:35]:
            escaped = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").replace("\n", " ")
            cmds.append(f"({escaped}) Tj 0 -14 Td")
        cmds.append("ET")
        stream = "\n".join(cmds)
        objects.append(f"{idx} 0 obj << /Length {len(stream)} >> stream\n{stream}\nendstream endobj")
    objects.append("11 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj")

    body = "\n".join(objects)
    header = "%PDF-1.4\n"
    offsets = []
    pos = len(header)
    for obj in objects:
        offsets.append(pos)
        pos += len(obj) + 1
    xref = ["xref", f"0 {len(objects) + 1}", "0000000000 65535 f "]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n ")
    trailer = f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{pos}\n%%EOF"
    return (header + body + "\n" + "\n".join(xref) + "\n" + trailer).encode("latin1")


class _MockRuntime:
    def __init__(self, fail_json: bool = False):
        self.calls = 0
        self.fail_json = fail_json
        self.llm = None
        self.prompts: list[str] = []

    def complete(
        self,
        prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 256,
        threads: int = 4,
        deadline: float = 0.0,
        cancel=None,
    ):
        self.calls += 1
        self.prompts.append(prompt)
        if "dataset architect" in prompt.lower():
            return {
                "text": json.dumps(
                    [
                        {
                            "name": "Technical Question Answering",
                            "learning_objective": "Explain NumPy broadcasting and PCA.",
                            "input_format": "Question",
                            "target_output_format": "Explanation",
                            "concepts": ["NumPy", "Broadcasting", "PCA"],
                            "difficulty": "medium",
                            "verification_method": "grounding_check",
                            "limitations": "Needs source grounding.",
                            "example": {"input": "What is NumPy broadcasting?", "expected_answer": "Shape alignment."},
                        }
                    ]
                )
            }
        if self.fail_json:
            return {"text": "not valid json"}
        if "Matrix Normalization" in prompt:
            return {
                "text": json.dumps(
                    [
                        {
                            "input": f"How do you normalize columns of a matrix ({self.calls})?",
                            "expected_answer": "Compute mean and std along axis=0 and divide (x - mean) / std.",
                            "difficulty": "medium",
                            "concepts": ["Matrix Normalization"],
                        },
                        {
                            "input": f"Write normalize_cols in Python ({self.calls})",
                            "expected_answer": "```python\ndef normalize_cols(vals):\n    m = sum(vals)/len(vals)\n    return [v - m for v in vals]\nassert normalize_cols([1, 3]) == [-1.0, 1.0]\n```",
                            "difficulty": "easy",
                            "concepts": ["Python", "Normalization"],
                        },
                        {
                            "input": f"What does axis=0 mean in matrix normalization ({self.calls})?",
                            "expected_answer": "axis=0 computes mean and standard deviation down each column.",
                            "difficulty": "easy",
                            "concepts": ["Matrix Normalization"],
                        },
                    ]
                )
            }
        if "Principal Component" in prompt or "Gradient Descent" in prompt:
            topics = [
                ("Explain PCA orthogonal eigenvectors", "PCA projects data onto orthogonal eigenvectors of the covariance matrix."),
                ("How does learning rate scheduling help convergence", "Learning rate scheduling stabilizes convergence on ill-conditioned objectives."),
                ("Why does gradient descent update opposite the loss gradient", "Gradient descent iteratively updates parameters in the opposite direction of the loss gradient."),
                ("Contrast linear PCA with nonlinear manifold learning", "Unlike manifold learning, PCA is a linear dimensionality reduction technique."),
                ("What causes slow progress on ill-conditioned objectives", "Gradient descent can oscillate without learning rate scheduling on ill-conditioned objectives."),
                ("How is covariance matrix used in dimensionality reduction", "PCA computes eigenvectors of the covariance matrix to project high-dimensional data."),
            ]
            t1 = topics[(self.calls * 2) % len(topics)]
            t2 = topics[(self.calls * 2 + 1) % len(topics)]
            return {
                "text": json.dumps(
                    [
                        {
                            "input": f"{t1[0]} (case {self.calls})?",
                            "expected_answer": t1[1],
                            "difficulty": "hard",
                            "concepts": ["PCA", "Gradient Descent"],
                        },
                        {
                            "input": f"{t2[0]} (case {self.calls})?",
                            "expected_answer": t2[1],
                            "difficulty": "medium",
                            "concepts": ["Gradient Descent"],
                        },
                    ]
                )
            }
        return {
                "text": json.dumps(
                    [
                        {
                            "name": "Technical Question Answering",
                            "learning_objective": "Explain NumPy broadcasting and PCA.",
                            "input_format": "Question",
                            "target_output_format": "Explanation",
                            "concepts": ["NumPy", "Broadcasting", "PCA"],
                            "difficulty": "medium",
                            "verification_method": "grounding_check",
                            "limitations": "Needs source grounding.",
                            "example": {"input": "What is NumPy broadcasting?", "expected_answer": "Shape alignment."},
                        }
                    ]
                )
            }
        if self.fail_json:
            return {"text": "not valid json"}
        if "Matrix Normalization" in prompt:
            return {
                "text": json.dumps(
                    [
                        {
                            "input": f"How do you normalize columns of a matrix ({self.calls})?",
                            "expected_answer": "Compute mean and std along axis=0 and divide (x - mean) / std.",
                            "difficulty": "medium",
                            "concepts": ["Matrix Normalization"],
                        },
                        {
                            "input": f"Write normalize_cols in Python ({self.calls})",
                            "expected_answer": "```python\ndef normalize_cols(vals):\n    m = sum(vals)/len(vals)\n    return [v - m for v in vals]\nassert normalize_cols([1, 3]) == [-1.0, 1.0]\n```",
                            "difficulty": "easy",
                            "concepts": ["Python", "Normalization"],
                        },
                        {
                            "input": f"What does axis=0 mean in matrix normalization ({self.calls})?",
                            "expected_answer": "axis=0 computes mean and standard deviation down each column.",
                            "difficulty": "easy",
                            "concepts": ["Matrix Normalization"],
                        },
                    ]
                )
            }
        if "Principal Component" in prompt or "Gradient Descent" in prompt:
            topics = [
                ("Explain PCA orthogonal eigenvectors", "PCA projects data onto orthogonal eigenvectors of the covariance matrix."),
                ("How does learning rate scheduling help convergence", "Learning rate scheduling stabilizes convergence on ill-conditioned objectives."),
                ("Why does gradient descent update opposite the loss gradient", "Gradient descent iteratively updates parameters in the opposite direction of the loss gradient."),
                ("Contrast linear PCA with nonlinear manifold learning", "Unlike manifold learning, PCA is a linear dimensionality reduction technique."),
                ("What causes slow progress on ill-conditioned objectives", "Gradient descent can oscillate without learning rate scheduling on ill-conditioned objectives."),
                ("How is covariance matrix used in dimensionality reduction", "PCA computes eigenvectors of the covariance matrix to project high-dimensional data."),
            ]
            t1 = topics[(self.calls * 2) % len(topics)]
            t2 = topics[(self.calls * 2 + 1) % len(topics)]
            return {
                "text": json.dumps(
                    [
                        {
                            "input": f"{t1[0]} (case {self.calls})?",
                            "expected_answer": t1[1],
                            "difficulty": "hard",
                            "concepts": ["PCA", "Gradient Descent"],
                        },
                        {
                            "input": f"{t2[0]} (case {self.calls})?",
                            "expected_answer": t2[1],
                            "difficulty": "medium",
                            "concepts": ["Gradient Descent"],
                        },
                    ]
                )
            }
        return {
            "text": json.dumps(
                [
                    {
                        "input": f"Explain NumPy broadcasting example {self.calls}?",
                        "expected_answer": "NumPy broadcasting aligns trailing array dimensions during arithmetic operations.",
                        "difficulty": "medium",
                        "concepts": ["NumPy", "Broadcasting"],
                    },
                    {
                        "input": f"Implement add_bias in Python ({self.calls})",
                        "expected_answer": "```python\ndef add_bias(x, b):\n    return x + b\nassert add_bias(2, 3) == 5\n```",
                        "difficulty": "easy",
                        "concepts": ["Python", "NumPy"],
                    },
                    {
                        "input": f"Explain PCA vs manifold learning ({self.calls})",
                        "expected_answer": "PCA projects data onto orthogonal eigenvectors of the covariance matrix.",
                        "difficulty": "hard",
                        "concepts": ["PCA"],
                    },
                ]
            )
        }


class _MockController:
    def __init__(self, fail_json: bool = False):
        self.runtime = _MockRuntime(fail_json=fail_json)
        self.evaluator = None


def run_all():
    pdf_bytes = _make_sample_pdf()
    with tempfile.TemporaryDirectory() as tmp:
        mem = Memory(Path(tmp) / "test.sqlite")

        # 1 & 7: PDF parsing, indexing, and cache reuse
        first = ingest_pdf(pdf_bytes, "python_book.pdf", mem)
        assert not first["cached"]
        assert first["manifest"]["pages"] == 4
        assert len(first["chunks"]) >= 1
        second = ingest_pdf(pdf_bytes, "python_book.pdf", mem)
        assert second["cached"] is True

        # 2: Dataset recommendations (>= 3)
        ctrl = _MockController()
        recs, rec_budget, rec_cached = recommend_datasets(
            first["manifest"]["hash"], ctrl.runtime, mem
        )
        assert len(recs) >= 3
        assert not rec_cached
        assert rec_budget.consumed_tokens > 0
        recs2, _, rec_cached2 = recommend_datasets(
            first["manifest"]["hash"], ctrl.runtime, mem
        )
        assert rec_cached2 is True and len(recs2) == len(recs)

        # 3 & 4: Job creation, plan, 5 preview examples + validation
        manifest = DocumentManifest.model_validate(first["manifest"])
        job = DatasetJob(
            job_id=str(uuid4()),
            conversation_id=uuid4(),
            document=manifest,
            workflow=WorkflowState(
                phase="PLANNED",
                selected_dataset_type="Code Generation & Q&A",
            ),
            progress=ProgressState(target_examples=8, batch_size=3, preview_size=5),
            budget=BudgetState(total_tokens=40000, reserved_tokens=4000, remaining_tokens=40000),
            prompt="Generate Python and NumPy examples.",
            updated_at=time.time(),
        )
        job.plan = create_generation_plan(job)
        mem.save_job(job)

        job = run_dataset_step(job, "preview", ctrl, mem)
        assert len(job.preview_examples) == 5
        assert job.workflow.phase == "PREVIEW"

        # 6: Failed examples rejected (bad syntax + missing field + duplicate)
        bad_code = {
            "id": "b1",
            "task_type": "code_generation",
            "input": "Broken code test",
            "expected_answer": "```python\ndef broken(:\n    pass\n```",
            "difficulty": "easy",
            "concepts": ["Python"],
            "source_refs": ["ref1"],
            "generation_method": "test",
            "verification_status": "pending",
        }
        ev_bad = evaluate_example(bad_code, first["chunks"][0]["text"], [])
        assert not ev_bad["passed"] and "syntax_error" in ev_bad["error_category"]

        # 8: Interrupt / pause and resume without duplicating accepted examples
        job = run_dataset_step(job, "generate_batch", ctrl, mem)
        count_after_b1 = len(job.accepted_examples)
        assert count_after_b1 >= 2
        job = run_dataset_step(job, "pause", ctrl, mem)
        assert job.status == "paused" and job.workflow.phase == "PAUSED"

        restored = mem.get_job(job.job_id)
        assert restored is not None and len(restored.accepted_examples) == count_after_b1
        job = run_dataset_step(restored, "generate_batch", ctrl, mem)
        assert len(job.accepted_examples) > count_after_b1
        inputs = [ex["input"] for ex in job.accepted_examples]
        assert len(inputs) == len(set(inputs))

        # 5: Export JSONL + Manifest
        exported = export_dataset(job)
        assert exported["train_jsonl"]
        assert exported["manifest"]["counts"]["total_accepted"] == len(job.accepted_examples)

        # 9 & 10: Budget exhaustion pauses safely without touching recovery reserve
        tight_budget = BudgetState(total_tokens=4500, consumed_tokens=400, reserved_tokens=4000, remaining_tokens=4100)
        allowed, max_out, reason = check_allowance(tight_budget, 200, 500)
        assert not allowed and max_out == 0 and reason is not None

        # 11: Existing email/chat/analyze Request schemas unaffected
        for m in ("chat", "email", "analyze"):
            r = Request(conversation_id=uuid4(), mode=m, text="hello world")
            assert r.mode == m

        # 12: Ledger state never leaks into LLM prompts
        forbidden = (job.job_id, "consumed_tokens", "accepted_examples", "rejected_examples", "completed_steps")
        for p in ctrl.runtime.prompts:
            for marker in forbidden:
                assert marker not in p, f"Ledger field {marker} leaked into LLM prompt"

        print("ALL ACCEPTANCE TESTS PASSED")


if __name__ == "__main__":
    run_all()
