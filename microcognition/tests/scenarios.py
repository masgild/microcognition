"""Live CPU regression scenarios. Use a fresh conversation and clear it after each group."""

import os
import re
from uuid import uuid4

import requests

BASE = os.getenv("MICROCOGNITION_URL", "http://127.0.0.1:8100")
GROUPS = [
    [
        (
            "chat",
            "Hello!",
            lambda r: r["counts"]["controller_calls"] == 0 and bool(r["response"]),
        )
    ],
    [
        (
            "chat",
            "Give me a hot take.",
            lambda r: (
                r["status"] == "clarification"
                and r["state"]["pending_clarification"] == "topic"
                and bool(re.search("topic|subject|about", r["response"], re.I))
            ),
        ),
        (
            "chat",
            "Politics.",
            lambda r: (
                r["state"]["topic"] == "Politics"
                and "politic" in r["response"].lower()
                and not r["response"].strip().endswith("?")
            ),
        ),
        (
            "chat",
            "That's a definition, not a hot take.",
            lambda r: (
                r["state"]["current_interpretation"]["dialogue_act"] == "correction"
                and "politic" in r["response"].lower()
            ),
        ),
        (
            "analyze",
            "Explain the reasoning behind that opinion.",
            lambda r: (
                r["state"]["history"][-3]["mode"] == "chat"
                and r["generation"]["personality"].startswith("Analytical")
            ),
        ),
    ],
    [
        (
            "email",
            "Write a professional email requesting a meeting.",
            lambda r: (
                "subject:" in r["response"].lower()
                and "meeting" in r["response"].lower()
            ),
        ),
        (
            "email",
            "Make it shorter.",
            lambda r: (
                "meeting" in r["response"].lower()
                and len(r["response"].split())
                < len(r["state"]["history"][-3]["content"].split())
            ),
        ),
    ],
    [
        (
            "analyze",
            "Why is the sky blue?",
            lambda r: (
                bool(re.search("scatter", r["response"], re.I))
                and bool(re.search("shorter|Rayleigh", r["response"], re.I))
                and not bool(
                    re.search(
                        "red light more than|blue light is absorbed",
                        r["response"],
                        re.I,
                    )
                )
            ),
        )
    ],
]


def main():
    failed = []
    for group in GROUPS:
        key = str(uuid4())
        try:
            for mode, text, check in group:
                http = requests.post(
                    BASE + "/api/turn",
                    json=dict(conversation_id=key, mode=mode, text=text),
                    timeout=150,
                )
                http.raise_for_status()
                r = http.json()
                ok = r["response"] is not None and check(r)
                print(
                    text,
                    r["status"],
                    r["decisions"],
                    round(r["elapsed_ms"]),
                    r["response"],
                    "PASS" if ok else "FAIL",
                    flush=True,
                )
                if not ok:
                    failed.append(text)
                if r["response"]:
                    saved = requests.get(BASE + "/api/conversations/" + key).json()
                    assert saved["history"] == r["state"]["history"]
        finally:
            requests.delete(BASE + "/api/conversations/" + key).raise_for_status()
            assert not requests.get(BASE + "/api/conversations/" + key).json()[
                "history"
            ]
    key = str(uuid4())
    try:
        baseline = requests.get(BASE + "/api/conversations/" + key).json()
        limited = requests.post(
            BASE + "/api/turn",
            json={
                "conversation_id": key,
                "mode": "analyze",
                "text": "Compare four methods of generating electricity.",
                "settings": {
                    "max_iterations": 1,
                    "max_generations": 1,
                    "max_evaluations": 0,
                },
            },
            timeout=90,
        )
        limited.raise_for_status()
        result = limited.json()
        assert result["status"] == "budget_exhausted" and result["response"] is None
        assert requests.get(BASE + "/api/conversations/" + key).json() == baseline
        invalid = requests.post(
            BASE + "/api/turn",
            json={
                "conversation_id": key,
                "mode": "chat",
                "text": "hello",
                "settings": {"max_iterations": 0},
            },
        )
        assert invalid.status_code == 422
        print(
            "Budget exhaustion preserved the prior dialogue; invalid settings rejected.",
            flush=True,
        )
    finally:
        requests.delete(BASE + "/api/conversations/" + key).raise_for_status()
    if failed:
        raise SystemExit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
