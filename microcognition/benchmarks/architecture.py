"""Independent CPU processes for each ablation and optional precision reference."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure(variant, reference):
    from backend.components.orchestrator import Orchestrator
    from backend.models.runtime import MODEL_CONFIG, Runtime
    from backend.schemas.messages import Conversation, Request

    if reference:
        MODEL_CONFIG["shared"]["artifact"] = "qwen2.5-0.5b-instruct-fp16.gguf"
        MODEL_CONFIG["evaluator"]["artifact"] = "onnx/model.onnx"
    init = time.perf_counter()
    runtime = Runtime(
        8, interpret=variant != "direct", evaluate=variant in ("evaluated", "full")
    )
    controller = Orchestrator(runtime)
    ready = (time.perf_counter() - init) * 1000
    key = uuid4()
    rows = []
    for group in [
        [("chat", "Give me a hot take.", ["?"]), ("chat", "Politics.", ["politic"])],
        [
            (
                "email",
                "Write a professional email asking Jo for a meeting on Friday.",
                ["subject:", "jo", "friday"],
            ),
            ("email", "Make it shorter.", ["subject:", "friday", "jo"]),
        ],
        [("analyze", "Why is the sky blue?", ["scatter", "short"])],
    ]:
        state = Conversation()
        for mode, text, terms in group:
            run = controller.run(
                Request(conversation_id=key, mode=mode, text=text), state, variant
            )
            answer = run["response"] or ""
            passed = all(term in answer.lower() for term in terms)
            coherence = None
            if state.history:
                coherence = (
                    ("politic" in answer.lower() and not answer.rstrip().endswith("?"))
                    if mode == "chat"
                    else "meeting" in answer.lower() and "friday" in answer.lower()
                )
                passed = passed and coherence
                if mode == "email":
                    passed = passed and len(answer.split()) < len(
                        state.last_generated_response.split()
                    )
            # Independent readout, excluded from pipeline latency and invocation counts.

            timings = {}
            for event in run["trace"]:
                data = event["data"]
                if isinstance(data, dict) and "processing_ms" in data:
                    name = event["component"]
                    timings[name] = timings.get(name, 0) + data["processing_ms"]
            rows.append(
                dict(
                    mode=mode,
                    request=text,
                    response=answer,
                    accepted=run["status"],
                    task_checks=passed,
                    continuation_check=coherence,
                    counts=run["counts"],
                    role_ms=timings,
                    total_ms=run["elapsed_ms"],
                )
            )
            if answer:
                state = Conversation.model_validate(run["state"])
    controller.close()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if variant in ("direct", "interpreted"):
        runtime.load_evaluator()
    for row in rows:
        row["relevance_logit"] = (
            runtime.relevance(row["request"], row["response"])[0]
            if row["response"]
            else None
        )
    return dict(
        variant=variant,
        precision="FP16 MicroCognition / FP32 evaluator"
        if reference
        else "Q4_K_M MicroCognition / UINT8 evaluator",
        load_ms=runtime.loaded_ms,
        ready_ms=ready,
        peak_rss_kib=peak,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--worker", choices=["direct", "interpreted", "evaluated", "full"]
    )
    parser.add_argument("--reference", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT.parent / ".cache/architecture-benchmark.json",
    )
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(measure(args.worker, args.reference)))
        return
    output = []
    for variant, ref in [
        (v, False) for v in ("direct", "interpreted", "evaluated", "full")
    ] + ([("full", True)] if args.reference else []):
        cmd = [sys.executable, __file__, "--worker", variant] + (
            ["--reference"] if ref else []
        )
        run = json.loads(
            subprocess.check_output(
                cmd,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
        )
        output.append(run)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2))
        print(
            variant,
            run["precision"],
            sum(row["task_checks"] for row in run["rows"]),
            "/",
            len(run["rows"]),
            flush=True,
        )


if __name__ == "__main__":
    main()
