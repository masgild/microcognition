"""Shared runtime constants, model metadata, and token-sanitization helpers."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
_SPECIAL_TOKEN_RE = re.compile(r"<\|(im_start|im_end|endoftext)\|>")
_PLAIN_ROLE_RE = re.compile(r"(?im)^(system|user|assistant):")


def escape_special_tokens(text: str) -> str:
    """Neutralize ChatML and plain-transcript role markers in untrusted text."""
    escaped = _SPECIAL_TOKEN_RE.sub(r"< |\1| >", text)
    escaped = escaped.replace("</s>", "< /s >")
    return _PLAIN_ROLE_RE.sub(r"\1 :", escaped)


class InferenceStopped(Exception):
    def __init__(self, partial: dict | None = None):
        super().__init__("Local inference stopped")
        self.partial = partial
