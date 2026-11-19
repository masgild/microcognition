"""Lightweight Email Resource Scheduler with Fast, Contextual, and Complex paths."""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.components.budget import check_allowance, estimate_tokens, record_usage
from backend.components.email_knowledge import (
    EmailKnowledgeStore,
    extract_email_knowledge,
    retrieve_email_context,
)
from backend.components.email_quality import EmailQualityController
from backend.components.email_skills import (
    compose_skill_guidance,
    is_commercial_email_request,
    select_email_skills,
)
from backend.components.email_tools import DraftManager, format_email_draft, parse_email_input
from backend.components.resource_scheduler import read_system_resources
from backend.components.tool_registry import TOOL_REGISTRY
from backend.schemas.messages import BudgetState

ExecutionPath = Literal["fast", "contextual", "complex"]

_SENSITIVE_RE = re.compile(
    r"\b(?:confidential|nda|legal|contract|salary|termination|disciplinary|medical|hipaa|gdpr|password|incident|breach)\b",
    re.I,
)
_REWRITE_OR_SIMPLE_RE = re.compile(
    r"\b(?:rewrite|rephrase|fix grammar|grammar|proofread|make it (?:shorter|warmer|more formal|more direct)|shorten|tone)\b",
    re.I,
)
_REPLY_OR_THREAD_RE = re.compile(
    r"(?im)(?:^Subject:\s*Re:|\b(?:reply|respond|follow[- ]up|previous email|thread|wrote:|asked|they said)\b)"
)


class EmailSchedulerConfig(BaseModel):
    max_revisions: int = Field(2, ge=0, le=3)
    default_total_tokens: int = Field(16000, ge=1000, le=500000)
    reserved_tokens: int = Field(2000, ge=0, le=100000)
    cache_ttl_seconds: float = Field(300.0, ge=0.0)
    max_context_chars: int = Field(1600, ge=256, le=8000)
    max_wall_seconds: float = Field(120.0, ge=1.0, le=600.0)


class EmailMetrics(BaseModel):
    inference_tokens: int = 0
    model_calls: int = 0
    generation_latency_ms: float = 0.0
    context_length: int = 0
    available_memory_mb: int | None = None
    revision_attempts: int = 0
    cache_hits: int = 0


class EmailLedger(BaseModel):
    conversation_id: str
    objective: str = ""
    execution_path: ExecutionPath = "fast"
    active_skills: list[str] = Field(default_factory=list)
    context_references: list[str] = Field(default_factory=list)
    status: Literal[
        "pending",
        "generating",
        "validating",
        "revising",
        "accepted",
        "needs_revision",
        "failed",
        "budget_exhausted",
    ] = "pending"
    validation_results: dict = Field(default_factory=dict)
    token_consumption: int = 0
    remaining_budget: int = 16000
    revision_history: list[dict] = Field(default_factory=list)
    metrics: EmailMetrics = Field(default_factory=EmailMetrics)
    last_draft_id: str | None = None
    last_error: str | None = None
    updated_at: float = Field(default_factory=time.time)


def select_execution_path(
    text: str,
    *,
    form=None,
    has_prior_knowledge: bool = False,
    constraints: dict | None = None,
) -> ExecutionPath:
    """Select fast, contextual, or complex execution path based on request characteristics."""
    constraints = constraints or {}
    length = getattr(form, "length", None)
    constraint_count = sum(
        1
        for k in ("language", "tone", "max_words", "required_info", "prohibited_content")
        if constraints.get(k)
    )
    if length == "Detailed" or _SENSITIVE_RE.search(text) or constraint_count >= 3:
        return "complex"
    if (
        has_prior_knowledge
        or _REPLY_OR_THREAD_RE.search(text)
        or (form is not None and length == "Medium")
    ):
        return "contextual"
    if _REWRITE_OR_SIMPLE_RE.search(text) or len(text.split()) <= 45:
        return "fast"
    return "contextual"


def compact_email_ledger_snapshot(ledger: EmailLedger) -> dict:
    """Return a compact ledger metadata snapshot (never full ledger or sensitive content)."""
    return {
        "conversation_id": ledger.conversation_id,
        "execution_path": ledger.execution_path,
        "active_skills": list(ledger.active_skills),
        "status": ledger.status,
        "token_consumption": ledger.token_consumption,
        "remaining_budget": ledger.remaining_budget,
        "revision_attempts": ledger.metrics.revision_attempts,
        "context_ref_count": len(ledger.context_references),
    }


class EmailResourceScheduler:
    """Coordinate email generation across Fast, Contextual, and Complex paths."""

    def __init__(
        self,
        runtime,
        evaluator,
        generator,
        memory=None,
        config: EmailSchedulerConfig | None = None,
    ):
        self.runtime = runtime
        self.evaluator = evaluator
        self.generator = generator
        self.memory = memory
        self.config = config or EmailSchedulerConfig()
        self.quality = EmailQualityController(
            evaluator, max_revisions=self.config.max_revisions
        )
        self.drafts = DraftManager(memory)
        self._context_cache: dict[str, tuple[float, dict]] = {}
        self._ephemeral_knowledge: dict[str, EmailKnowledgeStore] = {}
        self._ephemeral_ledgers: dict[str, EmailLedger] = {}

    def _load_knowledge(self, conv_id: str) -> EmailKnowledgeStore | None:
        if self.memory is not None:
            raw = self.memory.get_email_knowledge(conv_id)
            return EmailKnowledgeStore.model_validate(raw) if raw else None
        return self._ephemeral_knowledge.get(conv_id)

    def _save_knowledge(self, store: EmailKnowledgeStore) -> None:
        if self.memory is not None:
            self.memory.save_email_knowledge(
                store.conversation_id, store.model_dump(), store.updated_at
            )
        else:
            self._ephemeral_knowledge[store.conversation_id] = store

    def load_ledger(self, conv_id: str) -> EmailLedger | None:
        if self.memory is not None:
            raw = self.memory.get_email_ledger(conv_id)
            return EmailLedger.model_validate(raw) if raw else None
        return self._ephemeral_ledgers.get(conv_id)

    def _save_ledger(self, ledger: EmailLedger) -> None:
        ledger.updated_at = time.time()
        if self.memory is not None:
            self.memory.save_email_ledger(
                ledger.conversation_id, ledger.model_dump(), ledger.updated_at
            )
        else:
            self._ephemeral_ledgers[ledger.conversation_id] = ledger

    def invalidate_cache(self, conv_id: str) -> None:
        prefix = f"{conv_id}:"
        for key in [k for k in self._context_cache if k.startswith(prefix)]:
            del self._context_cache[key]

    def _build_plan(
        self,
        objective: str,
        path: ExecutionPath,
        constraints: dict,
        context_refs: list[str],
    ) -> dict:
        return {
            "path": path,
            "objective_summary": objective[:160],
            "constraints": {
                k: v for k, v in constraints.items() if k != "mode" and v is not None
            },
            "context_refs": context_refs[:6],
        }

    def run_email_turn(
        self,
        request,
        state,
        previous,
        policy: dict,
        settings,
        deadline: float,
        cancel,
        *,
        is_correction: bool = False,
        budget: BudgetState | None = None,
        resume: bool = False,
        explicit_skills: list[str] | None = None,
        style_samples: list[str] | None = None,
    ) -> dict:
        """Execute an email generation turn under resource constraints."""
        start = time.perf_counter()
        conv_id = str(request.conversation_id)
        text = request.text
        sys_res = read_system_resources()

        prior_ledger = self.load_ledger(conv_id)
        if resume and prior_ledger and prior_ledger.status in ("failed", "budget_exhausted"):
            budget_state = BudgetState(
                total_tokens=self.config.default_total_tokens,
                consumed_tokens=prior_ledger.token_consumption,
                reserved_tokens=self.config.reserved_tokens,
                remaining_tokens=max(
                    self.config.reserved_tokens + 256, prior_ledger.remaining_budget
                ),
            )
        else:
            budget_state = budget or BudgetState(
                total_tokens=self.config.default_total_tokens,
                reserved_tokens=self.config.reserved_tokens,
                remaining_tokens=self.config.default_total_tokens,
            )

        prior_store = self._load_knowledge(conv_id)
        has_prior = bool(
            prior_store
            and (prior_store.facts or prior_store.recipients or prior_store.conversation.previous_messages)
        )
        constraints = dict(state.constraints or {})
        path = select_execution_path(
            text,
            form=request.form,
            has_prior_knowledge=has_prior,
            constraints=constraints,
        )

        # Invalidate context cache when new info or corrections arrive
        if is_correction or _REPLY_OR_THREAD_RE.search(text) or request.regenerate:
            self.invalidate_cache(conv_id)

        ledger = EmailLedger(
            conversation_id=conv_id,
            objective=text[:240],
            execution_path=path,
            status="pending",
            token_consumption=budget_state.consumed_tokens,
            remaining_budget=budget_state.remaining_tokens,
            metrics=EmailMetrics(available_memory_mb=sys_res.get("mem_available_mb")),
        )

        context_package = ""
        knowledge_dict: dict = {}
        context_refs: list[str] = []

        is_reply = bool(_REPLY_OR_THREAD_RE.search(text))
        is_commercial = is_commercial_email_request(text)

        # Fast Path skips knowledge retrieval when unnecessary
        if path in ("contextual", "complex"):
            parsed = (
                TOOL_REGISTRY.invoke("email_parse", {"raw_email": text}).data
                if is_reply
                else None
            )
            store = extract_email_knowledge(
                conv_id,
                text,
                form=request.form,
                parsed_email=parsed,
                store=prior_store,
                is_correction=is_correction,
                style_samples=style_samples,
            )
            self._save_knowledge(store)
            knowledge_dict = store.model_dump()

            cache_key = f"{conv_id}:{hashlib.sha1(text.encode('utf-8')).hexdigest()[:8]}"
            cached = self._context_cache.get(cache_key)
            now = time.time()
            if (
                cached is not None
                and (now - cached[0]) <= self.config.cache_ttl_seconds
                and not is_correction
            ):
                ctx_res = cached[1]
                ledger.metrics.cache_hits += 1
            else:
                ctx_res = retrieve_email_context(
                    store,
                    objective=text,
                    max_chars=self.config.max_context_chars,
                )
                self._context_cache[cache_key] = (now, ctx_res)

            context_package = ctx_res["context_package"]
            context_refs = ctx_res["context_references"]
            ledger.context_references = context_refs
            ledger.metrics.context_length = len(context_package)

        has_style_profile = bool(
            (knowledge_dict.get("user_preferences") or {}).get("style_profile")
        )
        active_skills = select_email_skills(
            text,
            path=path,
            form=request.form,
            has_thread=is_reply,
            has_style_profile=has_style_profile,
            is_commercial=is_commercial,
            explicit_skills=explicit_skills,
        )
        ledger.active_skills = [s.id for s in active_skills]
        skill_guidance = compose_skill_guidance(active_skills)

        plan = (
            self._build_plan(text, path, constraints, context_refs)
            if path == "complex"
            else None
        )

        max_revs = 0 if path == "fast" else min(
            self.config.max_revisions, max(0, settings.max_generations - 1)
        )
        feedback = ""
        prev_candidate = None
        best_candidate = None
        best_report = None
        last_gen_meta = None

        for attempt in range(max_revs + 1):
            if cancel and cancel.is_set():
                ledger.status = "failed"
                ledger.last_error = "cancelled"
                self._save_ledger(ledger)
                return {
                    "status": "cancelled",
                    "response": None,
                    "ledger": ledger.model_dump(),
                    "quality": None,
                    "generation": last_gen_meta,
                    "plan": plan,
                }

            est_in = estimate_tokens(f"{text}\n{context_package}\n{feedback}", self.runtime)
            req_out = settings.generator_max_tokens or policy["max_tokens"]
            allowed, adj_out, reason = check_allowance(budget_state, est_in, req_out)
            if not allowed:
                ledger.status = "budget_exhausted"
                ledger.last_error = reason
                self._save_ledger(ledger)
                if best_candidate is not None:
                    break
                return {
                    "status": "budget_exhausted",
                    "response": None,
                    "ledger": ledger.model_dump(),
                    "quality": best_report.model_dump() if best_report else None,
                    "generation": last_gen_meta,
                    "plan": plan,
                }

            ledger.status = "generating" if attempt == 0 else "revising"
            if attempt > 0:
                ledger.metrics.revision_attempts += 1
            self._save_ledger(ledger)

            gen_settings = settings.model_copy(update={"generator_max_tokens": adj_out})
            gen_start = time.perf_counter()
            candidate = self.generator.generate(
                state,
                text,
                policy,
                gen_settings,
                deadline,
                cancel,
                feedback,
                None,
                request.form,
                seed=42 + len(state.history) + request.variation + attempt,
                regenerate=request.regenerate,
                previous_candidate=prev_candidate,
                email_context=context_package or None,
                skill_guidance=skill_guidance or None,
            )
            gen_ms = (time.perf_counter() - gen_start) * 1000
            ledger.metrics.generation_latency_ms += round(gen_ms, 2)
            ledger.metrics.model_calls += 1

            raw_draft = candidate["text"]
            out_tokens = estimate_tokens(raw_draft, self.runtime)
            budget_state = record_usage(budget_state, est_in, out_tokens)
            ledger.token_consumption = budget_state.consumed_tokens
            ledger.remaining_budget = budget_state.remaining_tokens
            ledger.metrics.inference_tokens = budget_state.consumed_tokens
            last_gen_meta = candidate

            # Deterministic formatting normalization
            fmt_res = format_email_draft(raw_draft)
            formatted_draft = fmt_res["formatted"] or raw_draft
            prev_candidate = formatted_draft
            best_candidate = formatted_draft

            if path == "fast":
                # Fast path: minimal deterministic check only
                c_res = TOOL_REGISTRY.invoke(
                    "email_validate_constraints",
                    {"draft": formatted_draft, "constraints": constraints},
                ).data
                ledger.validation_results = c_res
                ledger.status = "accepted"
                break

            ledger.status = "validating"
            use_semantic = path == "complex" and self.evaluator is not None
            report = self.quality.evaluate(
                formatted_draft,
                objective=text,
                constraints=constraints,
                knowledge=knowledge_dict,
                allowed_text=text,
                use_semantic_eval=use_semantic,
                is_reply=is_reply,
                is_commercial=is_commercial,
            )
            if use_semantic:
                ledger.metrics.model_calls += 1
            best_report = report
            ledger.validation_results = {
                "status": report.status,
                "issues": report.issues,
                "relevance_logit": report.relevance_logit,
            }
            ledger.revision_history.append(
                {
                    "attempt": attempt,
                    "status": report.status,
                    "issue_count": len(report.issues),
                    "timestamp": time.time(),
                }
            )
            if report.status == "accepted" or attempt >= max_revs:
                ledger.status = "accepted" if report.status == "accepted" else "needs_revision"
                break
            feedback = self.quality.build_targeted_revision_feedback(
                report, formatted_draft
            )

        # Persist sensitive draft separately from general ledger metadata
        draft_record = None
        if best_candidate:
            subj = format_email_draft(best_candidate).get("subject", "")
            draft_record = self.drafts.save_draft(
                conv_id,
                subject=subj,
                body=best_candidate,
                metadata={"execution_path": path, "status": ledger.status},
            )
            ledger.last_draft_id = draft_record["draft_id"]

        ledger.status = "accepted" if best_candidate else ledger.status
        self._save_ledger(ledger)

        return {
            "status": "accepted" if best_candidate else ledger.status,
            "response": best_candidate,
            "ledger": ledger.model_dump(),
            "ledger_snapshot": compact_email_ledger_snapshot(ledger),
            "active_skills": list(ledger.active_skills),
            "quality": best_report.model_dump() if best_report else None,
            "draft": draft_record,
            "generation": last_gen_meta,
            "plan": plan,
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
        }
