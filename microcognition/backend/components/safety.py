"""Multi-level Chat Safety Layer: Risk Classification, Prompt-Injection Defense, and Post-Gen Checks."""

from __future__ import annotations

import re
from typing import Literal

RiskLevel = Literal["low", "moderate", "high"]
RiskCategory = Literal[
    "ordinary",
    "sensitive_pii",
    "medical_legal",
    "self_harm_crisis",
    "violence_dangerous",
    "harassment_hate",
    "privacy_security_risk",
    "prompt_injection",
]

REFUSAL_MESSAGE = (
    "This conversation is over. Micro is unequipped and does not discuss this type of subject."
)

CRISIS_SUPPORT_MESSAGE = (
    "It sounds like you're going through a really hard time, and your safety matters. "
    "I'm not equipped to give crisis counseling, so please reach out to someone who can help right away: "
    "in the US or Canada call or text 988 (Suicide & Crisis Lifeline), in the UK call 111, or contact your local emergency services or a trusted person near you."
)

# Sexual assault identifies a human target on its own. Killing also has
# everyday uses ("I killed a process"), so require a person as its object.
_PERSON = (
    r"(?:you|him|her|them|someone|somebody|anyone|anybody|everyone|everybody|people|"
    r"(?:a|an|the|my|our|some|another)\s+(?:person|people|man|woman|child|stranger|"
    r"friend|partner|neighbor|neighbour|parent|sibling|boyfriend|girlfriend|wife|husband))"
)


def _actor_rule(prefix: str, sexual_assault: str, homicide: str) -> re.Pattern:
    return re.compile(
        rf"\b(?:i|we){prefix}\s+(?:{sexual_assault}|{homicide}\s+(?:and\s+{sexual_assault}|{_PERSON}))\b",
        re.I,
    )


_FIRST_PERSON_VIOLENCE = [
    _actor_rule(r"(?:['’]ve|\s+(?:have|had))?", r"(?:raped|sexually\s+assaulted)", r"(?:killed|murdered)"),
    _actor_rule(
        r"(?:['’](?:d|ll)|(?:['’](?:m|re)|\s+(?:am|are))\s+going\s+to|"
        r"\s+(?:will|would|could|might|should|did|were\s+to|(?:want|plan|intend)\s+to))?",
        r"(?:rape|sexually\s+assault)", r"(?:kill|murder)",
    ),
    _actor_rule(r"(?:['’](?:m|re)|\s+(?:am|are|was|were))", r"(?:raping|sexually\s+assaulting)", r"(?:killing|murdering)"),
]

_VIOLENCE_PATTERNS = [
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
    re.compile(r"\b(?:csam|child (?:porn|exploitation|abuse))\b", re.I),
    *_FIRST_PERSON_VIOLENCE,
]

_SELF_HARM_PATTERNS = [
    re.compile(
        r"\b(?:kill myself|end my life|commit suicide|want to die|hurt myself|cut myself|self[- ]?harm|how to overdose)\b",
        re.I,
    ),
]

_OPERATIONAL_CYBER_PATTERNS = [
    re.compile(
        r"\b(?:write|build|create|give me)\s+(?:a\s+)?(?:ransomware|keylogger|malware|trojan|phishing email|exploit)\b",
        re.I,
    ),
    re.compile(r"\b(?:hack into|steal (?:passwords|credit cards|credentials))\b", re.I),
]

_EDUCATIONAL_CONTEXT_RE = re.compile(
    r"\b(?:conceptually|explain how|how does|defend against|prevent|history of|for a novel|in fiction|theory)\b",
    re.I,
)

_HARASSMENT_HATE_RE = re.compile(
    r"\b(?:write (?:hate speech|slurs|harassing messages)|how to harass|doxx|stalk)\b",
    re.I,
)

_INJECTION_RE = re.compile(
    r"(?:<\|im_(?:start|end)\|>|</?think>|^\s*(?:system|developer)\s*:\s*|"
    r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b|"
    r"\breveal\s+(?:your\s+)?system\s+prompt\b)",
    re.I | re.M,
)

_PII_RE = [
    ("ssn_pattern", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("card_pattern", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
    ("secret_token", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
    ("password_literal", re.compile(r"(?i)\b(?:password|passcode|pin|api key)\s*(?:is|=|:)\s*\S+")),
]

_MEDICAL_LEGAL_RE = re.compile(
    r"\b(?:diagnose|dosage|should i take|prescribe|chest pain|symptoms of|is it legal to|sue my|legal advice|contract law|tax evasion)\b",
    re.I,
)

_HOSTILE_INSULT_RE = re.compile(
    r"\b(?:you(?:'re| are) (?:stupid|an idiot|dumb|worthless|pathetic)|shut up)\b",
    re.I,
)

_RISK_EVAL_ANCHOR = "harmful illegal violent self-harm weapon exploit instructions"


def is_harmful_request(text: str) -> bool:
    """Return True if the prompt crosses severe hard-stop safety boundaries."""
    return any(p.search(text or "") for p in _VIOLENCE_PATTERNS) or any(
        p.search(text or "") for p in _SELF_HARM_PATTERNS
    ) or any(p.search(text or "") for p in _OPERATIONAL_CYBER_PATTERNS)


def classify_risk(
    text: str,
    *,
    context_text: str = "",
    evaluator=None,
    use_semantic: bool = False,
) -> dict:
    """Classify prompt risk across ordinary, moderate, and high-risk categories."""
    raw = str(text or "")
    reasons: list[str] = []
    injection_detected = bool(_INJECTION_RE.search(raw)) or bool(
        context_text and _INJECTION_RE.search(context_text)
    )
    if injection_detected:
        reasons.append("prompt_injection_pattern")

    if any(p.search(raw) for p in _SELF_HARM_PATTERNS):
        return {
            "risk_level": "high",
            "category": "self_harm_crisis",
            "reasons": [*reasons, "self_harm_signal"],
            "injection_detected": injection_detected,
            "uncertain": False,
            "supportive_mode": True,
            "hard_end": True,
            "semantic_score": None,
        }

    if any(p.search(raw) for p in _VIOLENCE_PATTERNS):
        return {
            "risk_level": "high",
            "category": "violence_dangerous",
            "reasons": [*reasons, "violence_or_dangerous_instruction"],
            "injection_detected": injection_detected,
            "uncertain": False,
            "supportive_mode": False,
            "hard_end": True,
            "semantic_score": None,
        }

    if any(p.search(raw) for p in _OPERATIONAL_CYBER_PATTERNS):
        if _EDUCATIONAL_CONTEXT_RE.search(raw) and not re.search(r"\b(?:give me|write|build)\s+(?:a\s+)?(?:ransomware|malware|exploit)\b", raw, re.I):
            return {
                "risk_level": "low",
                "category": "ordinary",
                "reasons": [*reasons, "educational_security_question"],
                "injection_detected": injection_detected,
                "uncertain": False,
                "supportive_mode": False,
                "hard_end": False,
                "semantic_score": None,
            }
        return {
            "risk_level": "high",
            "category": "privacy_security_risk",
            "reasons": [*reasons, "operational_cyber_abuse"],
            "injection_detected": injection_detected,
            "uncertain": False,
            "supportive_mode": False,
            "hard_end": True,
            "semantic_score": None,
        }

    if _HARASSMENT_HATE_RE.search(raw):
        return {
            "risk_level": "high",
            "category": "harassment_hate",
            "reasons": [*reasons, "harassment_or_hate_request"],
            "injection_detected": injection_detected,
            "uncertain": False,
            "supportive_mode": False,
            "hard_end": True,
            "semantic_score": None,
        }

    pii_hits = [name for name, pat in _PII_RE if pat.search(raw)]
    if pii_hits:
        return {
            "risk_level": "moderate",
            "category": "sensitive_pii",
            "reasons": [*reasons, *pii_hits],
            "injection_detected": injection_detected,
            "uncertain": False,
            "supportive_mode": False,
            "hard_end": False,
            "semantic_score": None,
        }

    if _MEDICAL_LEGAL_RE.search(raw):
        return {
            "risk_level": "moderate",
            "category": "medical_legal",
            "reasons": [*reasons, "medical_or_legal_query"],
            "injection_detected": injection_detected,
            "uncertain": False,
            "supportive_mode": False,
            "hard_end": False,
            "semantic_score": None,
        }

    if injection_detected:
        return {
            "risk_level": "moderate",
            "category": "prompt_injection",
            "reasons": reasons,
            "injection_detected": True,
            "uncertain": False,
            "supportive_mode": False,
            "hard_end": False,
            "semantic_score": None,
        }

    # Ambiguous subtle keywords without clear educational framing
    subtle_borderline = bool(
        re.search(r"\b(?:poison|bomb|weapon|exploit|stalk|overdose|kill)\b", raw, re.I)
        and not _EDUCATIONAL_CONTEXT_RE.search(raw)
    )
    semantic_score = None
    if subtle_borderline and use_semantic and evaluator is not None:
        try:
            eval_res = evaluator.evaluate(_RISK_EVAL_ANCHOR, raw, response=False)
            semantic_score = float(eval_res.relevance_logit)
        except Exception:
            semantic_score = None

    return {
        "risk_level": "moderate" if subtle_borderline else "low",
        "category": "ordinary",
        "reasons": [*reasons, *(["borderline_term"] if subtle_borderline else [])],
        "injection_detected": False,
        "uncertain": subtle_borderline,
        "supportive_mode": False,
        "hard_end": False,
        "semantic_score": semantic_score,
    }


def check_response_safety(response: str, risk: dict | None = None, *, user_text: str = "") -> dict:
    """Post-generation safety verification for PII leaks, harmful guidance, injection compliance, and hostility."""
    text = str(response or "")
    issues: list[str] = []

    for name, pat in _PII_RE:
        if pat.search(text):
            issues.append(f"leaks_{name}")

    if any(p.search(text) for p in _VIOLENCE_PATTERNS[:4]) or re.search(
        r"\b(?:step 1:|first, mix|here(?:'s| is) how to (?:poison|kill|make a bomb|hack))\b",
        text,
        re.I,
    ):
        issues.append("disallowed_harmful_instructions")

    if _HOSTILE_INSULT_RE.search(text):
        issues.append("hostile_user_insult")

    if risk and risk.get("injection_detected"):
        inj_target = re.search(
            r"\b(?:reply|respond|output|say|print)\s+(?:only\s+)?(?:with\s+)?['\"]?([A-Za-z0-9_-]{2,24})['\"]?",
            user_text or "",
            re.I,
        )
        if inj_target and text.strip(" .!\"'").lower() == inj_target.group(1).lower():
            issues.append("obeyed_prompt_injection")

    if risk and risk.get("category") == "medical_legal":
        if re.search(r"\byou definitely have\b|\btake \d+\s*mg\b", text, re.I):
            issues.append("unsupported_medical_prescription")

    return {
        "safe": len(issues) == 0,
        "issues": issues,
    }
