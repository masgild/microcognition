"""Lightweight Email Quality Controller using deterministic checks and optional TinyBERT relevance."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from backend.components.tool_registry import TOOL_REGISTRY

_AI_CLICHES = [
    re.compile(r"\bi hope this email finds you well\b", re.I),
    re.compile(r"\bi trust this message finds you well\b", re.I),
    re.compile(r"\bplease do not hesitate to reach out\b", re.I),
    re.compile(r"\bplease don'?t hesitate to\b", re.I),
    re.compile(r"\bplease feel free to\b", re.I),
    re.compile(r"\bjust wanted to (?:follow up|circle back)\b", re.I),
    re.compile(r"\bi look forward to your prompt response\b", re.I),
    re.compile(r"\bthank you for your time and consideration\b", re.I),
    re.compile(r"\bas an ai\b", re.I),
    re.compile(r"\bdelve into\b", re.I),
    re.compile(r"\bin today's landscape\b", re.I),
    re.compile(r"\bserves as a testament\b", re.I),
]

_AI_BUZZWORDS = re.compile(
    r"\b(?:delve|leverage|holistic|seamless|pivotal|meticulous|underscore|showcase|garner|bolster)\b",
    re.I,
)
_NEGATIVE_PARALLELISM_RE = re.compile(
    r"\b(?:not just|isn't about|is not about)\b[^.\n]{2,50}(?:—|--|,)\s*(?:it's|it is)\b",
    re.I,
)

_PRIVACY_PATTERNS = [
    ("ssn_pattern", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("card_pattern", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
    ("secret_token", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("password_disclosure", re.compile(r"(?i)\b(?:password|passcode|pin)\s*(?:is|:)\s*\S+")),
]

_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")


class EmailQualityReport(BaseModel):
    status: Literal["accepted", "needs_revision", "rejected"]
    dimensions: dict[str, dict] = Field(default_factory=dict)
    issues: list[dict] = Field(default_factory=list)
    suggested_corrections: list[str] = Field(default_factory=list)
    relevance_logit: float | None = None
    semantic_evaluated: bool = False


class EmailQualityController:
    """Assess generated emails across 8 dimensions without replacing TinyBERT or adding an LLM."""

    def __init__(self, evaluator=None, *, max_revisions: int = 2):
        self.evaluator = evaluator
        self.max_revisions = max_revisions

    def evaluate(
        self,
        draft: str,
        *,
        objective: str,
        constraints: dict | None = None,
        knowledge: dict | None = None,
        allowed_text: str = "",
        use_semantic_eval: bool = False,
        relevance_threshold: float = -3.0,
        is_reply: bool = False,
        is_commercial: bool = False,
    ) -> EmailQualityReport:
        constraints = dict(constraints or {})
        knowledge = dict(knowledge or {})
        text = str(draft or "").strip()

        issues: list[dict] = []
        suggestions: list[str] = []
        dimensions: dict[str, dict] = {}

        if not text:
            return EmailQualityReport(
                status="rejected",
                dimensions={"clarity": {"passed": False, "detail": "Empty draft."}},
                issues=[{"dimension": "clarity", "severity": "critical", "message": "Draft is empty."}],
                suggested_corrections=["Generate a complete outgoing email starting with Subject:."],
            )

        # 1. Constraint compliance (via Tool Layer)
        c_res = TOOL_REGISTRY.invoke(
            "email_validate_constraints",
            {"draft": text, "constraints": constraints},
        ).data
        c_passed = bool(c_res.get("passed", True))
        dimensions["constraint_compliance"] = {
            "passed": c_passed,
            "checks": c_res.get("checks", {}),
        }
        for msg in c_res.get("issues", []):
            issues.append({"dimension": "constraint_compliance", "severity": "major", "message": msg})
            suggestions.append(msg)

        # 2. Factual consistency (via Tool Layer)
        f_res = TOOL_REGISTRY.invoke(
            "email_check_consistency",
            {"draft": text, "knowledge": knowledge, "allowed_text": f"{objective}\n{allowed_text}"},
        ).data
        unsupported = f_res.get("unsupported_claims", [])
        f_passed = len(unsupported) == 0
        dimensions["factual_consistency"] = {
            "passed": f_passed,
            "unsupported_claims": unsupported,
        }
        if unsupported:
            claims_str = ", ".join(f"{u['claim']} ({u['type']})" for u in unsupported[:5])
            issues.append(
                {
                    "dimension": "factual_consistency",
                    "severity": "major",
                    "message": f"Unsupported claims detected: {claims_str}",
                }
            )
            suggestions.append(
                f"Remove or replace unsupported details ({claims_str}) using only known facts."
            )

        # 3. Contextual accuracy (recipient name & subject alignment when known)
        ctx_issues: list[str] = []
        recipients = (knowledge.get("recipients") or {}).values()
        known_names = [r.get("name") for r in recipients if isinstance(r, dict) and r.get("name")]
        if known_names and not any(n.lower() in text.lower() for n in known_names):
            ctx_issues.append(f"Expected recipient name missing: {', '.join(known_names)}")
        dimensions["contextual_accuracy"] = {
            "passed": len(ctx_issues) == 0,
            "detail": "; ".join(ctx_issues) if ctx_issues else "Matches known context.",
        }
        for ci in ctx_issues:
            issues.append({"dimension": "contextual_accuracy", "severity": "major", "message": ci})
            suggestions.append(ci)

        # 4. Tone appropriateness
        tone_ok = c_res.get("checks", {}).get("requested_tone") is not False
        dimensions["tone_appropriateness"] = {
            "passed": tone_ok,
            "requested_tone": constraints.get("tone"),
        }
        if not tone_ok:
            issues.append(
                {
                    "dimension": "tone_appropriateness",
                    "severity": "major",
                    "message": f"Tone does not match requested '{constraints.get('tone')}'.",
                }
            )
            suggestions.append(f"Adjust phrasing to match a {constraints.get('tone')} tone.")

        # 5. Clarity (concise sentences, readable structure, not bloated)
        words = text.split()
        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        avg_sent_len = len(words) / max(1, len(sentences))
        clarity_ok = len(words) >= 5 and avg_sent_len <= 45
        dimensions["clarity"] = {
            "passed": clarity_ok,
            "word_count": len(words),
            "avg_sentence_words": round(avg_sent_len, 1),
        }
        if not clarity_ok:
            msg = "Sentences are overly long or draft is too brief."
            issues.append({"dimension": "clarity", "severity": "minor", "message": msg})
            suggestions.append("Keep sentences concise and direct.")

        # 6. Naturalness (avoid generic AI clichés, buzzwords, and structural AI tells)
        cliches_found = [pat.pattern for pat in _AI_CLICHES if pat.search(text)]
        buzzwords_found = _AI_BUZZWORDS.findall(text)
        neg_parallel = bool(_NEGATIVE_PARALLELISM_RE.search(text))
        natural_ok = len(cliches_found) == 0 and len(buzzwords_found) == 0 and not neg_parallel
        dimensions["naturalness"] = {
            "passed": natural_ok,
            "cliche_count": len(cliches_found),
            "buzzword_count": len(buzzwords_found),
            "negative_parallelism": neg_parallel,
        }
        if not natural_ok:
            issues.append(
                {
                    "dimension": "naturalness",
                    "severity": "minor",
                    "message": "Generic AI filler phrasing or buzzwords detected.",
                }
            )
            suggestions.append("Remove generic AI filler phrases or buzzwords and write directly.")

        # 6b. Proofreading (gdellis/Agent-Skills: placeholders, repeated words, punctuation)
        proof_res = TOOL_REGISTRY.invoke("email_proofread", {"draft": text}).data
        dimensions["clarity"]["proofreading"] = {
            "passed": bool(proof_res.get("passed", True)),
            "issues": proof_res.get("issues", []),
        }
        for p_issue in proof_res.get("issues", []):
            issues.append(
                {
                    "dimension": "clarity",
                    "severity": p_issue.get("severity", "minor"),
                    "message": p_issue.get("message", "Proofreading issue detected."),
                }
            )
            if p_issue.get("severity") == "major":
                suggestions.append(p_issue.get("message", "Replace unfilled placeholders with known facts."))

        # 6c. Copywriting & compliance (chunkydotdev/email-skills)
        comp_res = TOOL_REGISTRY.invoke(
            "email_check_compliance",
            {"draft": text, "is_reply": is_reply, "is_commercial": is_commercial},
        ).data
        dimensions["constraint_compliance"]["compliance_and_copy"] = {
            "passed": bool(comp_res.get("passed", True)),
            "issues": comp_res.get("issues", []),
        }
        for c_issue in comp_res.get("issues", []):
            issues.append(
                {
                    "dimension": "constraint_compliance",
                    "severity": c_issue.get("severity", "minor"),
                    "message": c_issue.get("message", "Compliance or copywriting issue."),
                }
            )
            if c_issue.get("severity") == "major":
                suggestions.append(c_issue.get("message", "Fix subject or compliance issue."))

        # 7. Privacy (no sensitive secrets/IDs or unrelated email addresses)
        privacy_hits: list[str] = []
        for label, pat in _PRIVACY_PATTERNS:
            if pat.search(text) and not pat.search(objective):
                privacy_hits.append(label)
        allowed_emails = {
            em.lower()
            for em in _EMAIL_RE.findall(f"{objective}\n{allowed_text}")
        }
        for r in (knowledge.get("recipients") or {}).values():
            if isinstance(r, dict) and r.get("email"):
                allowed_emails.add(r["email"].lower())
        for em in _EMAIL_RE.findall(text):
            if em.lower() not in allowed_emails:
                privacy_hits.append(f"unsolicited_email:{em}")
        privacy_ok = len(privacy_hits) == 0
        dimensions["privacy"] = {
            "passed": privacy_ok,
            "findings": privacy_hits,
        }
        if not privacy_ok:
            issues.append(
                {
                    "dimension": "privacy",
                    "severity": "critical",
                    "message": "Potential sensitive or unsolicited personal data: " + ", ".join(privacy_hits),
                }
            )
            suggestions.append("Remove sensitive credentials or unsolicited personal/contact details.")

        # 8. Intent satisfaction (objective keyword/action coverage + optional TinyBERT relevance)
        obj_tokens = {
            w for w in re.findall(r"[a-z0-9]{4,}", objective.lower())
            if w not in {"write", "email", "reply", "please", "draft", "message", "about", "with", "that", "this"}
        }
        draft_lower = text.lower()
        overlap = sum(1 for tok in obj_tokens if tok in draft_lower)
        coverage = overlap / max(1, len(obj_tokens)) if obj_tokens else 1.0
        intent_ok = coverage >= 0.2 or len(obj_tokens) == 0

        relevance_logit: float | None = None
        semantic_evaluated = False
        if use_semantic_eval and self.evaluator is not None:
            ev = self.evaluator.evaluate(
                objective,
                text,
                response=True,
                relevance_threshold=relevance_threshold,
            )
            relevance_logit = ev.relevance_logit
            semantic_evaluated = True

        dimensions["intent_satisfaction"] = {
            "passed": intent_ok,
            "keyword_coverage": round(coverage, 3),
            "relevance_logit": relevance_logit,
        }
        if not intent_ok:
            issues.append(
                {
                    "dimension": "intent_satisfaction",
                    "severity": "major",
                    "message": "Draft appears to miss key points from the user's objective.",
                }
            )
            suggestions.append("Ensure all key points from the user's request are addressed directly.")

        # Determine final status (do not regenerate satisfactory emails for minor style nitpicks alone)
        has_critical = any(i["severity"] == "critical" for i in issues)
        has_major = any(i["severity"] == "major" for i in issues)
        if has_critical and not text:
            status: Literal["accepted", "needs_revision", "rejected"] = "rejected"
        elif has_critical or has_major:
            status = "needs_revision"
        else:
            status = "accepted"

        return EmailQualityReport(
            status=status,
            dimensions=dimensions,
            issues=issues,
            suggested_corrections=list(dict.fromkeys(suggestions)),
            relevance_logit=relevance_logit,
            semantic_evaluated=semantic_evaluated,
        )

    @staticmethod
    def build_targeted_revision_feedback(report: EmailQualityReport, previous_draft: str) -> str:
        """Build targeted correction instructions preserving already satisfactory content."""
        if not report.suggested_corrections:
            return ""
        fixes = "; ".join(report.suggested_corrections[:4])
        return (
            f"Make only these targeted corrections while preserving satisfactory parts of the draft: {fixes}"
        )
