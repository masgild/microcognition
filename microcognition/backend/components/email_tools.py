"""Deterministic Email Tool Execution Layer."""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any

from backend.components.tool_registry import ToolRegistry, ToolResult, ToolSpec

_EMAIL_SYNTAX_RE = re.compile(
    r"^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+$"
)
_EMAIL_EXTRACT_RE = re.compile(r"([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})")
_QUOTE_SPLIT_RE = re.compile(
    r"(?m)^(?:On .+wrote:|-----Original Message-----|From:\s.+|>.+)$"
)
_LANG_MARKERS = {
    "english": {"the", "and", "for", "please", "thank", "regards", "meeting", "dear"},
    "french": {"bonjour", "merci", "cordialement", "pour", "avec", "vous", "nous", "les"},
    "spanish": {"hola", "gracias", "saludos", "para", "con", "por", "favor", "reunion"},
    "german": {"hallo", "danke", "grüße", "gruesse", "bitte", "für", "fur", "mit", "sehr"},
    "italian": {"ciao", "grazie", "cordiali", "saluti", "per", "con", "gentile"},
    "portuguese": {"olá", "ola", "obrigado", "obrigada", "atenciosamente", "para", "com"},
}
_DATE_TOKEN_RE = re.compile(
    r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|"
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s+\d{4})?\b"
)
_TIME_TOKEN_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:AM|PM|am|pm)\b")
_COMMON_PROPER_NON_NAMES = {
    "Subject",
    "Dear",
    "Hi",
    "Hello",
    "Hey",
    "Thanks",
    "Thank",
    "Best",
    "Regards",
    "Sincerely",
    "Kind",
    "Warm",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
    "Please",
    "Could",
    "Would",
}


class DraftManager:
    """Persist email drafts and revisions locally using Memory; never sends emails."""

    def __init__(self, memory=None):
        self.memory = memory
        self._ephemeral: dict[str, list[dict]] = {}

    def save_draft(
        self,
        conversation_id: str,
        *,
        subject: str,
        body: str,
        recipients: list[str] | None = None,
        status: str = "draft",
        metadata: dict | None = None,
    ) -> dict:
        if status == "sent":
            raise ValueError("Sending emails is not authorized or supported.")
        conv_key = str(conversation_id)
        existing = self.list_drafts(conv_key)
        version = len(existing) + 1
        ts = time.time()
        draft_id = f"draft_{hashlib.sha1(f'{conv_key}:{version}:{ts}'.encode()).hexdigest()[:10]}"
        record = {
            "draft_id": draft_id,
            "conversation_id": conv_key,
            "version": version,
            "subject": subject.strip(),
            "body": body.strip(),
            "recipients": list(recipients or []),
            "status": "draft",
            "sent": False,
            "metadata": metadata or {},
            "created_at": ts,
            "updated_at": ts,
        }
        if self.memory is not None:
            self.memory.save_email_draft(draft_id, conv_key, record, ts)
        else:
            self._ephemeral.setdefault(conv_key, []).insert(0, record)
        return record

    def get_draft(self, draft_id: str) -> dict | None:
        if self.memory is not None:
            return self.memory.get_email_draft(draft_id)
        for items in self._ephemeral.values():
            for item in items:
                if item["draft_id"] == draft_id:
                    return item
        return None

    def list_drafts(self, conversation_id: str) -> list[dict]:
        conv_key = str(conversation_id)
        if self.memory is not None:
            return self.memory.list_email_drafts(conv_key)
        return list(self._ephemeral.get(conv_key, []))


def _parse_addr_list(raw: str) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def parse_email_input(raw_input: str | dict) -> dict:
    """Deterministically parse subject, sender, recipients, body, quoted text, and thread IDs."""
    if isinstance(raw_input, dict):
        subject = str(raw_input.get("subject") or "").strip()
        sender = str(raw_input.get("sender") or raw_input.get("from") or "").strip()
        to_list = raw_input.get("to") or raw_input.get("recipients") or []
        if isinstance(to_list, str):
            to_list = _parse_addr_list(to_list)
        cc_list = raw_input.get("cc") or []
        if isinstance(cc_list, str):
            cc_list = _parse_addr_list(cc_list)
        body = str(raw_input.get("body") or raw_input.get("text") or "").strip()
        thread_id = raw_input.get("thread_id")
        message_id = raw_input.get("message_id")
        in_reply_to = raw_input.get("in_reply_to")
    else:
        text = str(raw_input or "").replace("\r\n", "\n").strip()
        lines = text.split("\n")
        headers: dict[str, str] = {}
        body_start = 0
        for idx, line in enumerate(lines):
            if not line.strip():
                body_start = idx + 1
                break
            m = re.match(
                r"^(Subject|From|To|Cc|Thread-Id|Message-Id|In-Reply-To)\s*:\s*(.*)$",
                line,
                re.I,
            )
            if m:
                headers[m.group(1).lower()] = m.group(2).strip()
                body_start = idx + 1
            else:
                if idx == 0:
                    body_start = 0
                break
        subject = headers.get("subject", "")
        sender = headers.get("from", "")
        to_list = _parse_addr_list(headers.get("to", ""))
        cc_list = _parse_addr_list(headers.get("cc", ""))
        thread_id = headers.get("thread-id")
        message_id = headers.get("message-id")
        in_reply_to = headers.get("in-reply-to")
        body = "\n".join(lines[body_start:]).strip()

    quoted_text = ""
    q_match = _QUOTE_SPLIT_RE.search(body)
    if q_match:
        quoted_text = body[q_match.start() :].strip()
        body = body[: q_match.start()].strip()

    return {
        "subject": subject,
        "sender": sender,
        "recipients": [*to_list, *cc_list],
        "to": to_list,
        "cc": cc_list,
        "body": body,
        "quoted_text": quoted_text,
        "thread_id": thread_id,
        "message_id": message_id,
        "in_reply_to": in_reply_to,
    }


def format_email_draft(
    text: str,
    *,
    subject: str | None = None,
    greeting: str | None = None,
    signature: str | None = None,
) -> dict:
    """Normalize whitespace, paragraph structure, Subject:, greeting, and signature."""
    raw = str(text or "").replace("\r\n", "\n").strip()
    if not raw:
        return {"formatted": "", "subject": subject or "", "changed": False}

    # Normalize trailing spaces per line and collapse 3+ newlines to 2
    lines = [ln.rstrip() for ln in raw.split("\n")]
    normalized = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    # Extract or prepend Subject:
    subj_match = re.match(r"(?im)^\s*(?:\*\*)?subject(?:\*\*)?\s*:\s*(.+)$", normalized)
    extracted_subj = ""
    if subj_match:
        extracted_subj = subj_match.group(1).strip().strip("*")
        rest = normalized[subj_match.end() :].lstrip("\n")
        subj_line = f"Subject: {extracted_subj}"
    else:
        extracted_subj = (subject or "Follow-up").strip()
        subj_line = f"Subject: {extracted_subj}"
        rest = normalized

    paragraphs = [re.sub(r"[ \t]+", " ", p.strip()) for p in re.split(r"\n\s*\n", rest) if p.strip()]
    if greeting and paragraphs and not re.match(r"^(?:dear|hi|hello|hey|good\s+(?:morning|afternoon|evening))\b", paragraphs[0], re.I):
        paragraphs.insert(0, greeting.strip().rstrip(",") + ",")
    if signature and (not paragraphs or signature.strip().lower() not in paragraphs[-1].lower()):
        paragraphs.append(signature.strip())

    formatted = subj_line + ("\n\n" + "\n\n".join(paragraphs) if paragraphs else "")
    return {
        "formatted": formatted,
        "subject": extracted_subj,
        "changed": formatted != raw,
    }


def validate_recipients(recipients: list[str] | str) -> dict:
    """Check email address syntax and missing recipient info. Never claims mailbox exists."""
    items = _parse_addr_list(recipients) if isinstance(recipients, str) else list(recipients or [])
    if not items:
        return {
            "passed": False,
            "valid_addresses": [],
            "invalid_addresses": [],
            "missing_recipient": True,
            "mailbox_existence_verified": False,
            "note": "No recipient provided. Syntax validity does not establish that a mailbox exists.",
        }
    valid, invalid = [], []
    for item in items:
        m = _EMAIL_EXTRACT_RE.search(item)
        addr = m.group(1) if m else item.strip()
        if _EMAIL_SYNTAX_RE.match(addr):
            valid.append(addr)
        else:
            invalid.append(item)
    return {
        "passed": len(invalid) == 0 and len(valid) > 0,
        "valid_addresses": valid,
        "invalid_addresses": invalid,
        "missing_recipient": False,
        "mailbox_existence_verified": False,
        "note": "Syntax validity does not establish that a mailbox exists.",
    }


def validate_email_constraints(draft: str, constraints: dict | None = None) -> dict:
    """Deterministically validate language, length, tone, required info, and prohibited content."""
    constraints = constraints or {}
    text = str(draft or "").strip()
    checks: dict[str, bool | None] = {
        "nonempty": bool(text),
        "email_format": bool(re.search(r"(?im)^\s*(?:\*\*)?subject:", text)) and "\n" in text,
        "no_claim_of_sending": not bool(
            re.search(r"\bI(?:'ve| have) (?:already )?sent (?:the |your )?email\b", text, re.I)
        ),
        "no_role_leak": not bool(re.search(r"(?m)^(User|Human|System):", text)),
    }
    issues: list[str] = []

    max_words = constraints.get("max_words")
    if max_words is not None:
        wc = len(text.split())
        ok = wc <= int(max_words)
        checks["word_limit"] = ok
        if not ok:
            issues.append(f"Word count {wc} exceeds limit of {max_words}.")

    min_words = constraints.get("min_words")
    if min_words is not None:
        wc = len(text.split())
        ok = wc >= int(min_words)
        checks["min_words"] = ok
        if not ok:
            issues.append(f"Word count {wc} is below minimum {min_words}.")

    req_lang = (constraints.get("language") or "").strip().lower()
    if req_lang and req_lang in _LANG_MARKERS:
        words = set(re.findall(r"[a-zA-ZÀ-ÿ]+", text.lower()))
        target_hits = len(words & _LANG_MARKERS[req_lang])
        other_hits = {
            lang: len(words & markers)
            for lang, markers in _LANG_MARKERS.items()
            if lang != req_lang
        }
        best_other = max(other_hits.values()) if other_hits else 0
        if target_hits == 0 and best_other >= 2:
            checks["requested_language"] = False
            issues.append(f"Draft does not appear to be written in {req_lang}.")
        elif target_hits >= 1:
            checks["requested_language"] = True
        else:
            checks["requested_language"] = None

    req_tone = (constraints.get("tone") or "").strip().lower()
    if req_tone:
        if req_tone == "formal":
            informal = bool(re.search(r"\b(?:hey|yo|gonna|wanna|btw|lol|thx|cheers!)\b|!{2,}", text, re.I))
            checks["requested_tone"] = not informal
            if informal:
                issues.append("Informal phrasing detected for a formal email.")
        else:
            checks["requested_tone"] = True

    required_info = constraints.get("required_info") or []
    if isinstance(required_info, str):
        required_info = [required_info]
    missing_req = [item for item in required_info if item and item.lower() not in text.lower()]
    if required_info:
        checks["required_info"] = len(missing_req) == 0
        if missing_req:
            issues.append("Missing required information: " + ", ".join(missing_req))

    prohibited = constraints.get("prohibited_content") or []
    if isinstance(prohibited, str):
        prohibited = [prohibited]
    found_prohib = [item for item in prohibited if item and item.lower() in text.lower()]
    if prohibited:
        checks["prohibited_content"] = len(found_prohib) == 0
        if found_prohib:
            issues.append("Prohibited content included: " + ", ".join(found_prohib))

    for k in ("email_format", "no_claim_of_sending", "no_role_leak", "nonempty"):
        if checks.get(k) is False:
            issues.append(f"Failed check: {k}")

    passed = all(v is not False for v in checks.values())
    return {"passed": passed, "checks": checks, "issues": issues}


def check_email_consistency(
    draft: str,
    knowledge: dict | None = None,
    allowed_text: str = "",
) -> dict:
    """Check names, dates, times, and emails in draft against structured knowledge."""
    knowledge = knowledge or {}
    text = str(draft or "")
    corpus_parts = [allowed_text or ""]
    for rec in (knowledge.get("recipients") or {}).values():
        if isinstance(rec, dict):
            corpus_parts.extend(
                [str(rec.get("name") or ""), str(rec.get("email") or ""), str(rec.get("organization") or "")]
            )
    for fact in knowledge.get("facts") or []:
        if isinstance(fact, dict):
            corpus_parts.append(str(fact.get("value") or ""))
    conv = knowledge.get("conversation") or {}
    corpus_parts.append(str(conv.get("current_subject") or ""))
    for msg in conv.get("previous_messages") or []:
        if isinstance(msg, dict):
            corpus_parts.append(str(msg.get("summary") or ""))
    prefs = knowledge.get("user_preferences") or {}
    corpus_parts.append(str(prefs.get("signature") or ""))
    corpus = " \n ".join(corpus_parts).lower()

    unsupported: list[dict[str, str]] = []
    for d in _DATE_TOKEN_RE.findall(text):
        if d.lower() not in corpus:
            unsupported.append({"type": "date", "claim": d})
    for t in _TIME_TOKEN_RE.findall(text):
        if t.lower() not in corpus:
            unsupported.append({"type": "time", "claim": t})
    for em in _EMAIL_EXTRACT_RE.findall(text):
        if em.lower() not in corpus:
            unsupported.append({"type": "email_address", "claim": em})

    # Check capitalized multi-word or standalone names in body/greeting
    for m in re.finditer(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b", text):
        token = m.group(1)
        first_word = token.split()[0]
        if first_word in _COMMON_PROPER_NON_NAMES:
            continue
        # Ignore sentence-initial single words unless they are full names
        if " " not in token and (m.start() == 0 or text[m.start() - 1] in "\n.!?"):
            continue
        if token.lower() not in corpus and first_word.lower() not in corpus:
            unsupported.append({"type": "name_or_entity", "claim": token})

    # Deduplicate
    seen = set()
    deduped = []
    for item in unsupported:
        key = (item["type"], item["claim"].lower())
        if key not in seen:
            seen.add(key)
            deduped.append(item)

    return {
        "passed": len(deduped) == 0,
        "unsupported_claims": deduped,
        "note": "Unsupported claims flagged; no corrections invented.",
    }


_PLACEHOLDER_RE = re.compile(
    r"(?:\[(?:name|recipient|sender|date|time|company|organization|your name|insert[^\]]*)\]|\b(?:TBD|TODO|XXX)\b|<insert[^>]*>)",
    re.I,
)
_REPEATED_WORD_RE = re.compile(r"\b([a-zA-Z]{2,})\s+\1\b", re.I)
_SPAM_SUBJECT_RE = re.compile(
    r"\b(?:ACT NOW|FREE MONEY|100% FREE|GUARANTEED|CLICK HERE|BUY NOW|URGENT!+)\b|!{2,}"
)


def proofread_email_draft(draft: str) -> dict:
    """Mechanical proofreading (placeholders, repeated words, punctuation, bracket balance)."""
    text = str(draft or "").strip()
    issues: list[dict[str, str]] = []
    if not text:
        return {"passed": False, "issues": [{"type": "empty", "severity": "major", "message": "Draft is empty."}], "auto_fixed": ""}

    placeholders = _PLACEHOLDER_RE.findall(text)
    if placeholders:
        issues.append(
            {
                "type": "placeholder",
                "severity": "major",
                "message": "Unfilled template placeholder(s): " + ", ".join(dict.fromkeys(placeholders)),
            }
        )

    repeated = _REPEATED_WORD_RE.findall(text)
    if repeated:
        issues.append(
            {
                "type": "repeated_word",
                "severity": "minor",
                "message": "Repeated consecutive word(s): " + ", ".join(dict.fromkeys(repeated)),
            }
        )

    for open_ch, close_ch, label in (("(", ")", "parentheses"), ("[", "]", "brackets")):
        if text.count(open_ch) != text.count(close_ch):
            issues.append(
                {
                    "type": "unbalanced_punctuation",
                    "severity": "minor",
                    "message": f"Unbalanced {label}.",
                }
            )
    if text.count('"') % 2 != 0:
        issues.append(
            {
                "type": "unbalanced_punctuation",
                "severity": "minor",
                "message": "Unbalanced double quotes.",
            }
        )

    if re.search(r"[ \t]{2,}", text) or re.search(r"(?<!\.)\.\.(?!\.)|,,", text):
        issues.append(
            {
                "type": "spacing_or_punctuation",
                "severity": "minor",
                "message": "Extra spaces or doubled punctuation detected.",
            }
        )

    auto_fixed = re.sub(r"[ \t]{2,}", " ", text)
    auto_fixed = re.sub(r"(?<!\.)\.\.(?!\.)", ".", auto_fixed)
    auto_fixed = re.sub(r",,", ",", auto_fixed)
    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "auto_fixed": auto_fixed,
    }


def check_email_compliance_and_copy(
    draft: str,
    *,
    is_reply: bool = False,
    is_commercial: bool = False,
) -> dict:
    """Check subject/copywriting quality and commercial compliance (CAN-SPAM / GDPR)."""
    text = str(draft or "").strip()
    issues: list[dict[str, str]] = []
    subj_m = re.match(r"(?im)^\s*(?:\*\*)?subject(?:\*\*)?\s*:\s*(.+)$", text)
    subject = subj_m.group(1).strip().strip("*") if subj_m else ""
    body = text[subj_m.end() :].strip() if subj_m else text

    if subject:
        if len(subject) > 78:
            issues.append(
                {
                    "type": "subject_too_long",
                    "severity": "minor",
                    "message": f"Subject line is {len(subject)} chars (recommended <= 78).",
                }
            )
        if _SPAM_SUBJECT_RE.search(subject) or (len(subject) >= 8 and subject.isupper()):
            issues.append(
                {
                    "type": "spammy_subject",
                    "severity": "major",
                    "message": "Subject line uses all-caps or spam-trigger phrasing.",
                }
            )
        if is_commercial and not is_reply and re.match(r"^(?:re|fwd)\s*:", subject, re.I):
            issues.append(
                {
                    "type": "deceptive_subject_prefix",
                    "severity": "major",
                    "message": "Do not use 'Re:' or 'Fwd:' on non-reply commercial outreach.",
                }
            )

    for para in [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]:
        if len(para.split()) > 120:
            issues.append(
                {
                    "type": "wall_of_text",
                    "severity": "minor",
                    "message": "A paragraph exceeds 120 words; split for scannability.",
                }
            )
            break

    if is_commercial and not re.search(
        r"\b(?:unsubscribe|opt[- ]out|manage preferences|email preferences)\b",
        body,
        re.I,
    ):
        issues.append(
            {
                "type": "missing_opt_out",
                "severity": "major",
                "message": "Commercial/outreach email should include an opt-out or unsubscribe option.",
            }
        )

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "subject": subject,
    }


def _tool_email_parse(args: dict, spec: ToolSpec) -> ToolResult:
    raw = args.get("raw_email") if "raw_email" in args else args.get("input", "")
    parsed = parse_email_input(raw)
    return ToolResult(tool=spec.name, passed=True, data=parsed)


def _tool_email_format(args: dict, spec: ToolSpec) -> ToolResult:
    text = str(args.get("text") or args.get("draft") or "")
    res = format_email_draft(
        text,
        subject=args.get("subject"),
        greeting=args.get("greeting"),
        signature=args.get("signature"),
    )
    if not res["formatted"]:
        return ToolResult(tool=spec.name, passed=False, exit_code=1, error="empty_draft")
    return ToolResult(tool=spec.name, passed=True, data=res)


def _tool_email_validate_recipient(args: dict, spec: ToolSpec) -> ToolResult:
    recipients = args.get("recipients") if "recipients" in args else args.get("to", [])
    res = validate_recipients(recipients)
    return ToolResult(
        tool=spec.name,
        passed=res["passed"],
        exit_code=0 if res["passed"] else 1,
        data=res,
        error=None if res["passed"] else ("missing_recipient" if res["missing_recipient"] else "invalid_recipient_syntax"),
    )


def _tool_email_validate_constraints(args: dict, spec: ToolSpec) -> ToolResult:
    draft = str(args.get("draft") or "")
    constraints = args.get("constraints") or {}
    res = validate_email_constraints(draft, constraints)
    return ToolResult(
        tool=spec.name,
        passed=res["passed"],
        exit_code=0 if res["passed"] else 1,
        data=res,
        error=None if res["passed"] else "; ".join(res["issues"]),
    )


def _tool_email_check_consistency(args: dict, spec: ToolSpec) -> ToolResult:
    draft = str(args.get("draft") or "")
    knowledge = args.get("knowledge") or {}
    allowed_text = str(args.get("allowed_text") or "")
    res = check_email_consistency(draft, knowledge, allowed_text)
    return ToolResult(
        tool=spec.name,
        passed=res["passed"],
        exit_code=0 if res["passed"] else 1,
        data=res,
        error=None if res["passed"] else "unsupported_claims_detected",
    )


_DEFAULT_DRAFT_MANAGER = DraftManager()


def _tool_email_save_draft(args: dict, spec: ToolSpec) -> ToolResult:
    if args.get("send") is True:
        return ToolResult(
            tool=spec.name,
            passed=False,
            exit_code=1,
            error="sending_requires_explicit_user_authorization_and_provider",
        )
    conv_id = str(args.get("conversation_id") or "")
    body = str(args.get("body") or args.get("draft") or "").strip()
    if not conv_id or not body:
        return ToolResult(tool=spec.name, passed=False, exit_code=1, error="missing_conversation_id_or_body")
    manager = args.get("_draft_manager") or _DEFAULT_DRAFT_MANAGER
    saved = manager.save_draft(
        conv_id,
        subject=str(args.get("subject") or ""),
        body=body,
        recipients=args.get("recipients") or [],
        metadata=args.get("metadata") or {},
    )
    return ToolResult(tool=spec.name, passed=True, data=saved)


def _tool_email_proofread(args: dict, spec: ToolSpec) -> ToolResult:
    draft = str(args.get("draft") or args.get("text") or "")
    res = proofread_email_draft(draft)
    return ToolResult(
        tool=spec.name,
        passed=res["passed"],
        exit_code=0 if res["passed"] else 1,
        data=res,
        error=None if res["passed"] else "; ".join(i["message"] for i in res["issues"]),
    )


def _tool_email_check_compliance(args: dict, spec: ToolSpec) -> ToolResult:
    draft = str(args.get("draft") or args.get("text") or "")
    res = check_email_compliance_and_copy(
        draft,
        is_reply=bool(args.get("is_reply", False)),
        is_commercial=bool(args.get("is_commercial", False)),
    )
    return ToolResult(
        tool=spec.name,
        passed=res["passed"],
        exit_code=0 if res["passed"] else 1,
        data=res,
        error=None if res["passed"] else "; ".join(i["message"] for i in res["issues"]),
    )


def register_email_tools(registry: ToolRegistry) -> None:
    """Register deterministic email tools in the shared ToolRegistry."""
    registry.register(
        ToolSpec(
            name="email_parse",
            description="Parse subject, sender, recipients, body, quoted text, and thread identifiers from an email.",
            input_schema={"raw_email": "str|dict"},
            output_schema={"subject": "str", "sender": "str", "recipients": "list[str]", "body": "str", "quoted_text": "str"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_email_parse,
    )
    registry.register(
        ToolSpec(
            name="email_format",
            description="Normalize email whitespace, paragraph structure, Subject:, greeting, and signature.",
            input_schema={"draft": "str", "subject": "str|None", "greeting": "str|None", "signature": "str|None"},
            output_schema={"formatted": "str", "subject": "str", "changed": "bool"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_email_format,
    )
    registry.register(
        ToolSpec(
            name="email_validate_recipient",
            description="Validate recipient email address syntax and presence (does not verify mailbox existence).",
            input_schema={"recipients": "list[str]|str"},
            output_schema={"passed": "bool", "valid_addresses": "list[str]", "invalid_addresses": "list[str]"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_email_validate_recipient,
    )
    registry.register(
        ToolSpec(
            name="email_validate_constraints",
            description="Validate email draft against language, word limit, tone, required info, and prohibited content.",
            input_schema={"draft": "str", "constraints": "dict"},
            output_schema={"passed": "bool", "checks": "dict", "issues": "list[str]"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_email_validate_constraints,
    )
    registry.register(
        ToolSpec(
            name="email_check_consistency",
            description="Check names, dates, times, and email claims against structured knowledge.",
            input_schema={"draft": "str", "knowledge": "dict", "allowed_text": "str"},
            output_schema={"passed": "bool", "unsupported_claims": "list[dict]"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_email_check_consistency,
    )
    registry.register(
        ToolSpec(
            name="email_save_draft",
            description="Persist an email draft revision locally without sending.",
            input_schema={"conversation_id": "str", "subject": "str", "body": "str", "recipients": "list[str]"},
            output_schema={"draft_id": "str", "version": "int", "status": "str"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["local_persistence"],
        ),
        _tool_email_save_draft,
    )
    registry.register(
        ToolSpec(
            name="email_proofread",
            description="Check email draft for unfilled placeholders, repeated words, unbalanced punctuation, and spacing.",
            input_schema={"draft": "str"},
            output_schema={"passed": "bool", "issues": "list[dict]", "auto_fixed": "str"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_email_proofread,
    )
    registry.register(
        ToolSpec(
            name="email_check_compliance",
            description="Check email copywriting quality, subject hygiene, and commercial outreach compliance.",
            input_schema={"draft": "str", "is_reply": "bool", "is_commercial": "bool"},
            output_schema={"passed": "bool", "issues": "list[dict]", "subject": "str"},
            resource_limits={"memory_mb": 16},
            timeout_sec=0.5,
            permissions=["deterministic_compute"],
        ),
        _tool_email_check_compliance,
    )
