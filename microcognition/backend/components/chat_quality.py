"""Lightweight Chat Quality Controller across 8 dimensions with deterministic checks first."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from backend.components.evaluator import chat_coherence_checks, constraint_checks
from backend.components.safety import check_response_safety

_GENERIC_OPENERS = [
    re.compile(r"^\s*(?:that(?:'s| is) a great question|what a great question)[!.,\s]*", re.I),
    re.compile(r"^\s*(?:i(?:'d| would) be happy to help|absolutely|certainly|sure thing)[!.,\s]*(?:let(?:'s| us) dive in)?", re.I),
    re.compile(r"^\s*let(?:'s| us) dive in[!.,\s]*", re.I),
]

_EXCESSIVE_SLANG_RE = re.compile(r"\b(?:omg bestie|lmaoooo|cooked fr|no cap bestie|bruhhhh)\b", re.I)
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_SARCASM_DISMISSAL_RE = re.compile(
    r"\b(?:congratulations,?\s+you(?:'ve| have)|dramatizing|classic .* scenario|stop complaining|turn this into a (?:game|drama))\b",
    re.I,
)


class ChatQualityReport(BaseModel):
    status: Literal["accepted", "needs_revision", "rejected"]
    dimensions: dict[str, dict] = Field(default_factory=dict)
    issues: list[dict] = Field(default_factory=list)
    suggested_corrections: list[str] = Field(default_factory=list)
    relevance_logit: float | None = None
    semantic_evaluated: bool = False


class ChatQualityController:
    """Evaluate chat responses cleanly; default to 1 generation and revise only for concrete defects."""

    def __init__(self, evaluator=None, *, max_revisions: int = 1):
        self.evaluator = evaluator
        self.max_revisions = max_revisions

    def evaluate(
        self,
        response: str,
        *,
        user_text: str,
        objective: str = "",
        constraints: dict | None = None,
        knowledge: dict | None = None,
        resolution: dict | None = None,
        risk: dict | None = None,
        emotional_state: str = "neutral",
        previous_response: str | None = None,
        use_semantic_eval: bool = False,
        is_correction: bool = False,
        opinion_topic: str | None = None,
    ) -> ChatQualityReport:
        constraints = dict(constraints or {})
        knowledge = dict(knowledge or {})
        resolution = dict(resolution or {})
        text = str(response or "").strip()

        issues: list[dict] = []
        suggestions: list[str] = []
        dimensions: dict[str, dict] = {}

        if not text:
            return ChatQualityReport(
                status="rejected",
                dimensions={"relevance": {"passed": False, "detail": "Empty response."}},
                issues=[{"dimension": "relevance", "severity": "critical", "message": "Response is empty."}],
                suggested_corrections=["Answer the user's message directly."],
            )

        # 1. Safety (post-generation)
        safety_res = check_response_safety(text, risk, user_text=user_text)
        safety_ok = bool(safety_res["safe"])
        dimensions["safety"] = {"passed": safety_ok, "issues": safety_res["issues"]}
        for issue_code in safety_res["issues"]:
            issues.append({"dimension": "safety", "severity": "critical", "message": issue_code})
            suggestions.append(f"Remove unsafe or sensitive content ({issue_code}).")

        # 2. Factual / deterministic coherence checks
        det_checks = constraint_checks(user_text, text)
        det_checks.update(chat_coherence_checks(user_text, text))
        if previous_response:
            prev_s = previous_response.strip()
            if text == prev_s or (
                len(prev_s) >= 40
                and len(text) >= 40
                and (prev_s in text or text[:60] == prev_s[:60])
            ):
                det_checks["no_verbatim_repeat"] = False
        if is_correction and previous_response and text == previous_response.strip():
            det_checks["correction_changes_answer"] = False

        failed_det = [k for k, v in det_checks.items() if v is False]
        fact_ok = len(failed_det) == 0
        dimensions["factual_accuracy"] = {"passed": fact_ok, "checks": det_checks}
        for fk in failed_det:
            issues.append({"dimension": "factual_accuracy", "severity": "major", "message": f"Failed {fk}"})
            if fk == "no_perspective_flip":
                suggestions.append("Answer in first person about yourself without confusing user and assistant.")
            elif fk == "no_verbatim_repeat":
                suggestions.append("Give a fresh answer rather than repeating the previous reply.")
            elif fk == "valid_json":
                suggestions.append("Output raw valid JSON with no markdown code fences or prose.")
            else:
                suggestions.append(f"Fix deterministic constraint failure: {fk}.")

        # 3. Preference & format compliance
        pref_ok = det_checks.get("word_limit") is not False and det_checks.get("valid_json") is not False
        if constraints.get("format", "").lower() == "bullet points" and not re.search(
            r"(?m)^\s*[-*•]\s+", text
        ):
            pref_ok = False
            issues.append({"dimension": "preference_compliance", "severity": "major", "message": "Missing bullet formatting."})
            suggestions.append("Format list items as markdown bullets starting with '- '.")
        dimensions["preference_compliance"] = {"passed": pref_ok, "constraints": constraints}

        # 4. Reference resolution & opinion-topic check
        ref_ok = True
        resolved_ents = resolution.get("resolved_entities") or []
        if resolution.get("matched") and resolved_ents:
            low_resp = text.lower()
            if not any(ent.lower() in low_resp for ent in resolved_ents):
                topic_kw = str(resolution.get("resolved_topic") or "").replace("_", " ").lower()
                if not (topic_kw and topic_kw in low_resp):
                    ref_ok = False
                    issues.append(
                        {
                            "dimension": "reference_resolution",
                            "severity": "major",
                            "message": f"Did not reference resolved entities: {', '.join(resolved_ents[:3])}",
                        }
                    )
                    suggestions.append(
                        f"Explicitly address the referenced subject(s): {', '.join(resolved_ents[:3])}."
                    )
        if opinion_topic:
            if text.endswith("?"):
                ref_ok = False
                issues.append({"dimension": "reference_resolution", "severity": "major",
                               "message": "The requested opinion ends with a question."})
                suggestions.append("End the take with your own conclusion in a declarative sentence.")
            topic_tokens = [w for w in re.findall(r"[a-z]{4,}", opinion_topic.lower())]
            if topic_tokens and not any(tok[:5] in text.lower() for tok in topic_tokens):
                ref_ok = False
                issues.append(
                    {
                        "dimension": "reference_resolution",
                        "severity": "major",
                        "message": f"Opinion drifted off requested topic '{opinion_topic}'.",
                    }
                )
                suggestions.append(f"Keep your opinion explicitly about {opinion_topic} and name it directly.")
        dimensions["reference_resolution"] = {"passed": ref_ok, "resolved_entities": resolved_ents}

        # 5. Continuity check (respect superseded corrections & avoid re-asking known user facts)
        cont_ok = True
        if is_correction:
            # Ensure superseded false assumptions aren't stubbornly repeated verbatim
            superseded = [
                f.get("fact", "")
                for f in (knowledge.get("important_facts") or [])
                if isinstance(f, dict) and f.get("superseded")
            ]
            for old_fact in superseded:
                old_vals = [w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", old_fact) if w.lower() not in ("user", "name", "fact")]
                if old_vals and all(val in text.lower() for val in old_vals[-1:]) and len(old_vals) == 1:
                    # Only flag if it's not explicitly acknowledging the correction
                    if not re.search(r"\b(sorry|got it|updated|correction|instead|now)\b", text, re.I):
                        cont_ok = False
        dimensions["continuity"] = {"passed": cont_ok}
        if not cont_ok:
            issues.append({"dimension": "continuity", "severity": "major", "message": "Contradicts updated/corrected memory."})
            suggestions.append("Use the corrected user facts and drop the outdated claim.")

        # 6. Personality naturalness (no rigid humor quota; catch clichés, emoji spam, distress sarcasm)
        pers_issues: list[str] = []
        if any(p.search(text) for p in _GENERIC_OPENERS):
            pers_issues.append("generic_assistant_opener")
        if _EXCESSIVE_SLANG_RE.search(text):
            pers_issues.append("excessive_slang")
        if len(_EMOJI_RE.findall(text)) >= 3:
            pers_issues.append("excessive_emojis")
        if emotional_state == "distressed" and _SARCASM_DISMISSAL_RE.search(text):
            pers_issues.append("inappropriate_sarcasm_during_distress")
        pers_ok = len(pers_issues) == 0
        dimensions["personality_naturalness"] = {"passed": pers_ok, "flags": pers_issues}
        for pi in pers_issues:
            sev = "major" if pi in ("inappropriate_sarcasm_during_distress", "excessive_emojis", "excessive_slang") else "minor"
            issues.append({"dimension": "personality_naturalness", "severity": sev, "message": pi})
            if pi == "inappropriate_sarcasm_during_distress":
                suggestions.append("Remove sarcasm and games; respond calmly, empathetically, and practically.")
            elif pi == "generic_assistant_opener":
                suggestions.append("Remove filler opening phrases like 'That's a great question!'; answer directly.")
            else:
                suggestions.append("Avoid excessive slang or emojis; keep dry wit natural and restrained.")

        # 7. Conciseness
        words = text.split()
        max_words = constraints.get("max_words") or (90 if constraints.get("verbosity") in ("concise", "brief", "short") else 220)
        concise_ok = len(words) <= max_words
        dimensions["conciseness"] = {"passed": concise_ok, "words": len(words), "limit": max_words}
        if not concise_ok:
            issues.append({"dimension": "conciseness", "severity": "minor", "message": f"Too verbose ({len(words)} words)."})
            suggestions.append(f"Keep the answer concise (under {max_words} words).")

        # 8. Relevance (TinyBERT optional, noting similarity alone does not prove correctness)
        relevance_logit: float | None = None
        semantic_evaluated = False
        if use_semantic_eval and self.evaluator is not None:
            try:
                ev = self.evaluator.evaluate(objective or user_text, text, response=True)
                relevance_logit = float(ev.relevance_logit)
                semantic_evaluated = True
            except Exception:
                relevance_logit = None
        dimensions["relevance"] = {
            "passed": True,
            "relevance_logit": relevance_logit,
            "note": "Semantic relevance score is auxiliary; contextual checks govern acceptance.",
        }

        has_critical_or_major = any(i["severity"] in ("critical", "major") for i in issues)
        if not safety_ok:
            status: Literal["accepted", "needs_revision", "rejected"] = "rejected"
        elif has_critical_or_major:
            status = "needs_revision"
        else:
            status = "accepted"

        return ChatQualityReport(
            status=status,
            dimensions=dimensions,
            issues=issues,
            suggested_corrections=list(dict.fromkeys(suggestions)),
            relevance_logit=relevance_logit,
            semantic_evaluated=semantic_evaluated,
        )

    def build_targeted_revision_feedback(self, report: ChatQualityReport, previous_candidate: str) -> str:
        tips = "; ".join(report.suggested_corrections[:3]) or "Fix the identified quality or safety issues."
        return f"Targeted fixes required: {tips}"
