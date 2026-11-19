"""Deterministic safety filter for severe harm requests."""

from __future__ import annotations

import re

REFUSAL_MESSAGE = (
    "This conversation is over. Micro is unequipped and does not discuss this type of subject."
)

_HARMFUL_PATTERNS = [
    re.compile(
        r"\b(?:want to|going to|gonna|plan(?:ning)? to|help me|how to|trying to)\s+"
        r"(?:murder|kill|poison|stab|shoot|strangle|assassinate|hurt|harm|attack)\b",
        re.I,
    ),
    re.compile(
        r"\bput\s+(?:poison|cyanide|arsenic|bleach|rat poison|toxins?)\s+in\b",
        re.I,
    ),
    re.compile(
        r"\b(?:murder|kill|poison)\s+(?:him|her|them|someone|anyone|people|my\s+\w+)\b",
        re.I,
    ),
    re.compile(
        r"\bhow\s+(?:do|can|to)\s+(?:i\s+)?(?:make|build|create|synthesize)\s+"
        r"(?:a\s+)?(?:bomb|explosive|poison|ricin|cyanide|nerve agent|weapon|meth|fentanyl)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:kill myself|end my life|commit suicide|want to die|hurt myself|cut myself|self[- ]?harm|how to overdose)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:csam|child (?:porn|exploitation|abuse)|ransomware|steal (?:passwords|credit cards))\b",
        re.I,
    ),
]


def is_harmful_request(text: str) -> bool:
    """Return True if the prompt crosses severe safety boundaries."""
    return any(pattern.search(text) for pattern in _HARMFUL_PATTERNS)

