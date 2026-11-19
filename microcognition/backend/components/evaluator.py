"""Relevance is learned. Other checks are limited, deterministic heuristics."""

from __future__ import annotations

import re
import time

from backend.models.runtime import MODEL_CONFIG
from backend.schemas.messages import Evaluation


def extract_word_limit(original: str) -> int | None:
    match = re.search(
        r"(?:(at most|under|no more than|maximum|max)\s+(\d+)\s+words|(\d+)\s+words\s+or\s+(?:less|fewer))",
        original,
        re.I,
    )
    if not match:
        return None
    if match.group(2):
        limit = int(match.group(2))
        if match.group(1).lower() == "under":
            limit -= 1
        return limit
    return int(match.group(3))


def requests_json(original: str) -> bool:
    return bool(
        re.search(
            r"\b(?:return|respond|reply|output|produce|format|write)\b[^.?!]*\bjson\b|\b(?:valid|only) json\b|\bjson (?:only|format)\b",
            original,
            re.I,
        )
    )


def constraint_checks(
    original: str, candidate: str, *, expect_answer: bool = False
) -> dict[str, bool | None]:
    checks: dict[str, bool | None] = {
        "nonempty": bool(candidate.strip()),
        "no_role_leak": not bool(re.search(r"(?m)^(User|Human|System):", candidate)),
    }
    if expect_answer and candidate.strip():
        stripped = candidate.strip()
        is_only_clarification = stripped.endswith("?") and (
            len(stripped.split()) <= 24
            or bool(
                re.search(
                    r"\b(what would you like|which topic|what topic|could you clarify|what do you mean)\b",
                    stripped,
                    re.I,
                )
            )
        )
        checks["direct_answer"] = not is_only_clarification
    limit = extract_word_limit(original)
    if limit is not None:
        checks["word_limit"] = len(candidate.split()) <= limit
    if requests_json(original):
        import json

        try:
            json.loads(candidate)
            checks["valid_json"] = True
        except ValueError:
            checks["valid_json"] = False
    checks["factual_correctness"] = None
    checks["general_objective_satisfaction"] = None
    arithmetic = re.fullmatch(
        r"\s*(?:what is\s+|calculate\s+)?(-?\d+)\s*([+*/-]|plus|minus|times|multiplied by|divided by)\s*(-?\d+)\s*\??\s*",
        original,
        re.I,
    )
    if arithmetic:
        from fractions import Fraction

        a, raw_op, b = arithmetic.groups()
        op = {
            "plus": "+",
            "minus": "-",
            "times": "*",
            "multiplied by": "*",
            "divided by": "/",
        }.get(raw_op.lower(), raw_op)
        left, right = Fraction(a), Fraction(b)
        expected = {
            "+": lambda: left + right,
            "-": lambda: left - right,
            "*": lambda: left * right,
            "/": lambda: left / right,
        }
        if op != "/" or right:
            value = expected[op]()
            if value.denominator == 1:
                numbers = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w|\.\d)", candidate)
                checks["simple_arithmetic_result"] = (
                    bool(numbers) and Fraction(numbers[-1]) == value
                )
    return checks


def chat_coherence_checks(original: str, candidate: str) -> dict[str, bool]:
    """Deterministic checks for perspective flips, role refusals, leaks, and loops."""
    checks: dict[str, bool] = {}
    if re.search(r"\b(you|yourself|your)\b", original, re.I):
        flipped = re.search(
            r"\b(you(?:'re| are) a cat|your collar|what kind of collar|two little legs|make you so adorable|how old are you|how tall are you|what(?:'s| is) your name)\b",
            candidate,
            re.I,
        )
        checks["no_perspective_flip"] = not bool(flipped)
    checks["no_role_refusal"] = not bool(
        re.search(
            r"\b(?:i (?:don't|do not) (?:speak|talk)|(?:cannot|can't) (?:speak|talk|help|cook|answer|have opinions) because i(?:'m| am) a cat|i(?:'m| am) sorry,?\s*(?:but )?i (?:can't|cannot) answer that)\b",
            candidate,
            re.I,
        )
    )
    checks["no_template_leak"] = not bool(
        re.search(
            r"(?:the provocative claim is:|follow-up correction:|repair the prior answer|as an ai language model|</?think>)",
            candidate,
            re.I,
        )
    )
    words = re.findall(r"\w+", candidate.lower())
    repeated = False
    if len(words) >= 24:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 5):
            ngram = tuple(words[i : i + 6])
            counts[ngram] = counts.get(ngram, 0) + 1
            if counts[ngram] >= 3:
                repeated = True
                break
    checks["no_degenerate_repetition"] = not repeated
    return checks


class Evaluator:
    model = MODEL_CONFIG["evaluator"]["checkpoint"]

    def __init__(self, runtime):
        self.runtime = runtime

    def evaluate(
        self,
        original: str,
        candidate: str,
        *,
        response: bool = False,
        relevance_threshold: float = -3.0,
        expect_answer: bool = False,
    ) -> Evaluation:
        start = time.perf_counter()
        logit, inference_ms = self.runtime.relevance(original, candidate)
        relevant = logit >= relevance_threshold
        checks = (
            constraint_checks(original, candidate, expect_answer=expect_answer)
            if response
            else {"nonempty": bool(candidate.strip()), "factual_correctness": None}
        )
        failed = [key for key, value in checks.items() if value is False]
        return Evaluation(
            relevance_logit=logit,
            interpretation_relevant=relevant if not response else None,
            evaluated_target="response" if response else "interpretation",
            response_relevance_logit=logit if response else None,
            checks=checks,
            consistency="No deterministic format conflicts detected; semantic consistency is unverified."
            if not failed
            else "Deterministic checks failed: " + ", ".join(failed),
            objective_satisfaction="Unverified. Passage relevance does not measure task success.",
            findings=[
                f"Relevance target: {'response' if response else 'interpretation'}",
                f"Relevant ({'response' if response else 'interpretation'}): {'Yes' if relevant else 'No'}",
                "Factual accuracy: Unverified",
                "Only relevance is assessed by the trained model.",
                *[f"Failed: {key}" for key in failed],
            ],
            inference_ms=inference_ms,
            processing_ms=(time.perf_counter() - start) * 1000,
        )
