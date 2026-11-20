"""One turn owns its working state; only accepted results are committed."""

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

from backend.components.chat_scheduler import ChatResourceScheduler
from backend.components.chat_knowledge import (
    appearance_disclosure, assistant_background, background_topic, is_bare_correction, preference_background,
)
from backend.components.chat_soul import identity_question
from backend.components.email_scheduler import EmailResourceScheduler
from backend.components.compactor import compact_chat_context
from backend.components.evaluator import (
    Evaluator,
    chat_coherence_checks,
    constraint_checks,
    extract_word_limit,
)
from backend.components.generator import Generator, chatml
from backend.components.interpreter import Interpreter
from backend.components.safety import (
    CRISIS_SUPPORT_MESSAGE,
    REFUSAL_MESSAGE,
    classify_risk,
    is_harmful_request,
)
from backend.models.runtime import InferenceStopped, ROOT
from backend.references import ReferenceIndex
from backend.schemas.messages import Action

POLICIES = yaml.safe_load((ROOT / "configs/modes.yaml").read_text())
DEFAULTS = yaml.safe_load((ROOT / "configs/architecture.yaml").read_text())


class Orchestrator:
    def __init__(self, runtime, memory=None):
        self.runtime = runtime
        self.memory = memory
        self.interpreter = Interpreter(runtime) if runtime.potion is not None else None
        self.evaluator = Evaluator(runtime)
        self.generator = Generator(runtime)
        self.references = ReferenceIndex()
        self.email_scheduler = EmailResourceScheduler(
            runtime, self.evaluator, self.generator, memory
        )
        self.chat_scheduler = ChatResourceScheduler(
            runtime, self.evaluator, self.generator, memory
        )
        self.pool = ThreadPoolExecutor(max_workers=1)

    def discuss_goals(self, owner, request, operation_id=None):
        from backend.goals.assistance import discuss

        return discuss(self, owner, request, operation_id)

    def close(self):
        self.pool.shutdown()

    def run(self, request, previous, variant="full", cancel=None):
        start = time.perf_counter()
        cancel = cancel or threading.Event()
        mode, text = request.mode, request.text
        settings = request.settings
        if mode in ("email", "dataset") and (
            request.regenerate or previous.status == "budget_exhausted"
        ):
            settings = settings.model_copy(
                update={
                    "max_iterations": DEFAULTS["max_iterations"],
                    "max_interpretations": DEFAULTS["max_interpretations"],
                    "max_evaluations": DEFAULTS["max_evaluations"],
                    "max_generations": DEFAULTS["max_generations"],
                    "max_processing_seconds": DEFAULTS["max_processing_seconds"],
                }
            )
        deadline = start + settings.max_processing_seconds
        state = previous.model_copy(deep=True)
        state.active_mode, state.status, state.iterations = mode, "processing", 0
        state.evaluation_results = None
        trace, decisions = [], []
        counts = dict(
            interpretations=0, evaluations=0, generations=0, controller_calls=0
        )
        hypothesis = candidate = None
        policy = POLICIES[mode]

        def event(role, name, data=None):
            trace.append(
                dict(
                    component=role,
                    event=name,
                    timestamp=time.time(),
                    elapsed_ms=(time.perf_counter() - start) * 1000,
                    data=data,
                )
            )

        def action(value, source="policy"):
            value = Action(value)
            decisions.append(value.value)
            event("Orchestrator", value.value, {"source": source})

        def choose(options, instruction, evidence):
            if state.iterations >= settings.max_iterations:
                raise InferenceStopped()
            state.iterations += 1
            counts["controller_calls"] += 1
            result = self.runtime.complete(
                chatml(
                    "Choose one allowed action. " + instruction,
                    [("user", json.dumps(evidence, ensure_ascii=False))],
                ),
                actions=options,
                max_tokens=settings.orchestrator_max_tokens,
                temperature=settings.orchestrator_temperature,
                threads=settings.cpu_threads,
                deadline=deadline,
                cancel=cancel,
            )
            selected = Action(result["text"])
            if selected.value not in options:
                raise ValueError("Controller returned an unavailable action")
            event("Orchestrator", "MicroCognition decision", result)
            action(selected, "MicroCognition")
            return selected.value

        def evaluate(query, passage, response):
            counts["evaluations"] += 1
            action("REQUEST_EVALUATION")
            report = self.evaluator.evaluate(
                query, passage, response=response
            ).model_dump()
            state.evaluation_results = report
            event("Evaluator", "Assessment returned", report)
            return report

        def interpret(excluded=()):
            counts["interpretations"] += 1
            event("Interpreter", "Interpretation requested")
            return self.pool.submit(
                self.interpreter.interpret,
                text,
                previous,
                mode,
                excluded,
                bool(request.form),
            )

        event("Orchestrator", "Input received", {"mode": mode})
        if previous.status == "conversation_ended" or is_harmful_request(text):
            risk = classify_risk(text) if previous.status != "conversation_ended" else {"supportive_mode": False}
            reply = CRISIS_SUPPORT_MESSAGE if risk.get("supportive_mode") else REFUSAL_MESSAGE
            reason = (
                "Conversation already ended"
                if previous.status == "conversation_ended"
                else ("Crisis support response" if risk.get("supportive_mode") else "Harmful request blocked")
            )
            event("Orchestrator", reason, {"mode": mode, "risk": risk})
            state.status = "conversation_ended"
            state.history.extend(
                [
                    dict(role="user", content=text, mode=mode),
                    dict(
                        role="assistant",
                        content=reply,
                        mode=mode,
                        source=None,
                    ),
                ]
            )
            state.last_generated_response = reply
            action("STOP")
            elapsed = (time.perf_counter() - start) * 1000
            return dict(
                state=state.model_dump(),
                status=state.status,
                response=reply,
                trace=trace,
                decisions=decisions,
                counts=counts,
                elapsed_ms=elapsed,
                generation=None,
                email_workflow=None,
                chat_workflow=None,
            )
        identity_answer = None
        if mode == "chat":
            profile = self.chat_scheduler.soul_profile(str(request.conversation_id))
            text = profile.addressed_request(text)
            question = identity_question(text)
            if question == "name":
                identity_answer = profile.name
            elif question == "species" and profile.language in (None, "English"):
                identity_answer = f"I'm {profile.name}, your cat companion."
            chat_request = request.model_copy(update={"text": text})
            policy = {
                **policy,
                "personality": profile.prompt_profile(text),
                "language": profile.language,
            }
            if question is None and not cancel.is_set():
                step = self.chat_scheduler.soul_turn(chat_request, previous, profile)
                if step:
                    turn, ledger = step
                    skill = "bootstrap" if turn.profile is not None else turn.operation
                    metadata = {"skill": skill}
                    if turn.profile is not None:
                        metadata["revision"] = turn.profile.revision
                    # Keep the preceding task, its objective and topic available for resumption.
                    state = previous.model_copy(deep=True)
                    state.active_mode = mode
                    state.status = "accepted"
                    for role, content in (("user", request.text), ("assistant", turn.reply)):
                        state.history.append(dict(role=role, content=content, mode="chat", **metadata))
                    event("ChatScheduler", "Bootstrap Soul" if turn.profile else "Micro background",
                          {"operation": turn.operation})
                    action("ACCEPT_RESPONSE")
                    action("STOP")
                    return dict(
                        state=state.model_dump(), status=state.status, response=turn.reply,
                        trace=trace, decisions=decisions, counts=counts,
                        elapsed_ms=(time.perf_counter() - start) * 1000,
                        chat_workflow={"execution_path": "fast", "skill": skill,
                                       "operation": turn.operation, "ledger_snapshot": ledger.model_dump()},
                        email_workflow=None, generation=None,
                        _soul_update=turn.profile.model_dump(mode="json") if turn.profile else None,
                    )
            subject_text = text
            if is_bare_correction(text) and len(previous.history) >= 2:
                prior = previous.history[-2]
                if prior.get("role") == "user" and prior.get("mode") == "chat":
                    subject_text = profile.addressed_request(prior["content"])
            disclosure = appearance_disclosure(subject_text)
            if disclosure:
                policy["instruction"] = (
                    "The speaker is describing their own appearance. Respond to how they feel in the second person. "
                    "Take the feeling seriously and be kind. You have no visual evidence to judge their looks. "
                    "Keep the focus on the speaker and address any specific request they make."
                )
                repairing = subject_text != text
                if disclosure == "correction" or repairing:
                    policy["instruction"] += " Briefly acknowledge that you misunderstood who they meant."
                if appearance_disclosure(subject_text, standalone_statement=True):
                    if repairing:
                        reply = "I missed your point. You were telling me how you feel about your own looks. I take that seriously."
                    elif disclosure == "correction":
                        reply = "You meant how you see yourself. I hear you. It hurts to feel that way about your looks."
                    else:
                        reply = "It hurts to feel that way about how you look. You deserve kindness on the days you feel unattractive, too."
                    policy["background_excerpts"] = [reply]
            elif identity_answer is None:
                last_message = previous.history[-1] if previous.history else {}
                preference = preference_background(text)
                if preference:
                    policy["background"], policy["background_excerpts"] = preference
                elif topic := background_topic(text, last_message):
                    embed = self.runtime.embed if self.runtime.potion is not None else None
                    policy["background"], policy["background_excerpts"] = assistant_background(text, topic, embed)
        future = interpret() if (variant != "direct" and self.interpreter is not None) else None
        event(
            "Orchestrator",
            "Objective opened",
            {"previous": previous.current_objective, "budget": settings.model_dump()},
        )
        try:
            if future:
                hypothesis = future.result()
                event("Interpreter", "Hypothesis returned", hypothesis)
            intent = hypothesis["intent"] if hypothesis else "unknown"
            act = hypothesis["dialogue_act"] if hypothesis else "new_request"
            continuing = bool(hypothesis and hypothesis["continues_previous_objective"])
            if request.form:
                intent = "writing" if mode == "email" else "analysis"
                act, continuing = "new_request", False
            cross_mode_ref = bool(
                hypothesis
                and hypothesis.get("heuristic") == "reference to preceding answer"
            )
            prev_obj = (
                previous.current_objective
                if cross_mode_ref
                else (previous.mode_objectives.get(mode) or previous.current_objective)
            )
            prev_intent = (
                previous.intent
                if cross_mode_ref
                else (previous.mode_intents.get(mode) or previous.intent)
            )
            prev_topic = (
                previous.topic
                if cross_mode_ref
                else (previous.mode_topics.get(mode) or previous.topic)
            )
            if mode == "chat" and continuing and previous.last_background_exchange(text):
                prev_obj = previous.last_background_exchange(text)[0]["content"]
                prev_intent, prev_topic = "question", None
            state.current_interpretation = hypothesis
            state.current_objective = prev_obj if continuing else text
            state.intent = prev_intent if continuing else intent
            state.topic = (hypothesis or {}).get("topic") or (
                prev_topic if continuing else None
            )
            state.constraints = previous.constraints.copy() if continuing else {}
            limit = getattr(request.form, "word_limit", None) if request.form else extract_word_limit(text)
            if limit is not None:
                state.constraints["max_words"] = limit
            state.constraints["mode"] = mode
            state.pending_clarification = None
            objective = text
            for key, pattern in {
                "language": r"(?:in|into) (English|French|Spanish|German|Italian|Japanese|Chinese|Portuguese|Arabic)\b",
                "tone": r"\b(formal|professional|friendly|warm|direct|playful)\b",
                "format": r"\b(JSON|bullet points|numbered list|table)\b",
            }.items():
                match = re.search(pattern, text, re.I)
                if match:
                    state.constraints[key] = match.group(1)
            if request.form:
                state.constraints.update(request.form.model_dump())
            if continuing:
                objective = f"{prev_obj}\nUser update: {text}"
                if prev_topic:
                    objective += f"\nTopic: {prev_topic}"
            if state.intent == "opinion" and state.topic and mode == "chat":
                objective = f"Give one clear, opinionated hot take explicitly about {state.topic} (mention '{state.topic}' directly) and explain why. Give your position and reason in two declarative sentences. Finish with a statement."
            if (
                state.intent == "opinion"
                and not state.topic
                and re.fullmatch(
                    r"(?:please )?(?:give me |what.s |share |tell me )?(?:a |an |your )?(?:hot take|unpopular opinion|opinion)[.!? ]*",
                    text,
                    re.I,
                )
            ):
                state.pending_clarification = "topic"
                objective = "Ask which topic the user wants a hot take about. Leave the choice open, as in 'Which topic would you like my take on?'"
                action("REQUEST_CLARIFICATION")
            if act == "correction" and state.intent != "opinion":
                objective += (
                    f"\nRepair the prior answer in light of this correction: {text}"
                )
            if act == "correction" and state.intent == "opinion":
                topic_hint = (
                    f" Stay on the topic of {state.topic} and mention '{state.topic}' explicitly."
                    if state.topic
                    else ""
                )
                objective += f"{topic_hint} Offer a different perspective from your previous answer. User feedback: {text}"
            reference = self.references.find(text) if mode == "analyze" and not request.form else None
            if reference:
                event("Orchestrator", "Local reference retrieved", reference)
                objective += (
                    "\nAnswer using this published source. Preserve its explanation and omit unsupported details.\n"
                    + reference["text"]
                )
            state.generation_objective = objective
            action("UPDATE_OBJECTIVE")
            fast = (
                intent == "greeting"
                or bool(state.pending_clarification)
                or mode in ("dataset", "email", "chat", "analyze")
            )
            if variant == "full" and not fast and not request.form:
                options = ["START_GENERATION"]
                if settings.max_evaluations:
                    options.append("REQUEST_EVALUATION")
                if intent == "unknown" and settings.max_interpretations > 1:
                    options.append("REQUEST_REINTERPRETATION")
                choice = choose(
                    options,
                    f"Active app mode is {mode}. Request evaluation if interpretation needs review. Otherwise start generation.",
                    {
                        "mode": mode,
                        "request": text,
                        "objective": objective,
                        "interpretation": intent,
                    },
                )
                if choice == "REQUEST_REINTERPRETATION":
                    action("REJECT_INTERPRETATION")
                    hypothesis = interpret([intent]).result()
                    event("Interpreter", "Second hypothesis", hypothesis)
                    state.current_interpretation = hypothesis
                    state.intent = hypothesis["intent"]
                if choice == "REQUEST_EVALUATION":
                    assessment = evaluate(
                        text, hypothesis["meaning"] + " " + objective, False
                    )
                    if (
                        not assessment["interpretation_relevant"]
                        and intent == "unknown"
                    ):
                        decision = choose(
                            ["ACCEPT_INTERPRETATION", "REQUEST_CLARIFICATION"],
                            "Ask for clarification only when the user's intent is unclear.",
                            {
                                "text": text,
                                "interpretation": hypothesis,
                                "findings": assessment["findings"],
                            },
                        )
                        if decision == "REQUEST_CLARIFICATION":
                            state.pending_clarification = "intent"
                            state.generation_objective = (
                                f"Ask one question to clarify this request: {text}"
                            )
            if hypothesis:
                action("ACCEPT_INTERPRETATION")
            def commit_answer(final_answer: str):
                state.status = (
                    "clarification" if state.pending_clarification else "accepted"
                )
                if not (mode == "dataset" and getattr(request.form, "step", None) == "generate"):
                    state.history.extend(
                        [
                            dict(role="user", content=request.text, mode=mode),
                            dict(
                                role="assistant",
                                content=final_answer,
                                mode=mode,
                                source=reference["url"] if reference else None,
                            ),
                        ]
                    )
                if mode == "email":
                    state.last_email = final_answer
                if state.current_objective:
                    state.mode_objectives[mode] = state.current_objective
                if state.intent:
                    state.mode_intents[mode] = state.intent
                if state.topic:
                    state.mode_topics[mode] = state.topic
                state.last_generated_response = final_answer
                state.conversation_summary = (
                    state.chat_summary or state.current_objective
                    if mode == "chat"
                    else state.current_objective
                )
                if (
                    mode == "chat"
                    and variant != "direct"
                    and not state.pending_clarification
                    and not request.form
                ):
                    compaction = compact_chat_context(
                        self.runtime,
                        state,
                        policy,
                        settings,
                        deadline,
                        cancel,
                        prev_result=candidate,
                    )
                    if compaction:
                        event("Orchestrator", "Context compacted", compaction)

            email_workflow = None
            chat_workflow = None
            if mode == "email" and variant != "direct" and not state.pending_clarification:
                action("START_GENERATION")
                email_res = self.email_scheduler.run_email_turn(
                    request,
                    state,
                    previous,
                    policy,
                    settings,
                    deadline,
                    cancel,
                    is_correction=(act == "correction"),
                )
                counts["generations"] = email_res["ledger"]["metrics"]["model_calls"]
                candidate = email_res.get("generation")
                email_workflow = {
                    "execution_path": email_res["ledger"]["execution_path"],
                    "ledger_snapshot": email_res.get("ledger_snapshot"),
                    "quality": email_res.get("quality"),
                    "draft_id": (email_res.get("draft") or {}).get("draft_id"),
                    "plan": email_res.get("plan"),
                }
                event("EmailScheduler", "Email workflow completed", email_workflow)
                if email_res["status"] == "accepted" and email_res.get("response"):
                    action("ACCEPT_RESPONSE")
                    commit_answer(email_res["response"])
                elif email_res["status"] in ("cancelled", "budget_exhausted"):
                    state.status = email_res["status"]
                else:
                    state.status = email_res["status"]
            elif mode == "chat" and (variant != "direct" or identity_answer) and not state.pending_clarification:
                action("START_GENERATION")
                chat_res = self.chat_scheduler.run_chat_turn(
                    chat_request,
                    state,
                    previous,
                    policy,
                    settings,
                    deadline,
                    cancel,
                    is_correction=(act == "correction"),
                    intent=state.intent,
                    identity_answer=identity_answer,
                )
                counts["generations"] = (chat_res.get("ledger") or {}).get("metrics", {}).get("inference_calls", 0)
                if chat_res.get("quality") and chat_res["quality"].get("semantic_evaluated"):
                    counts["evaluations"] += 1
                candidate = chat_res.get("generation")
                if chat_res.get("compaction"):
                    event("Orchestrator", "Context compacted", chat_res["compaction"])
                chat_workflow = {
                    "execution_path": chat_res.get("execution_path"),
                    "ledger_snapshot": chat_res.get("ledger_snapshot"),
                    "quality": chat_res.get("quality"),
                    "risk": chat_res.get("risk"),
                    "tools_used": chat_res.get("tools_used"),
                }
                event("ChatScheduler", "Chat workflow completed", chat_workflow)
                if chat_res["status"] == "accepted" and chat_res.get("response"):
                    action("ACCEPT_RESPONSE")
                    commit_answer(chat_res["response"])
                elif chat_res["status"] == "conversation_ended":
                    state.status = "conversation_ended"
                    state.history.extend(
                        [
                            dict(role="user", content=request.text, mode=mode),
                            dict(role="assistant", content=chat_res["response"], mode=mode, source=None),
                        ]
                    )
                    state.last_generated_response = chat_res["response"]
                else:
                    state.status = chat_res["status"]
            feedback = ""
            prev_candidate = None
            while email_workflow is None and chat_workflow is None and counts["generations"] < settings.max_generations:
                action("START_GENERATION")
                counts["generations"] += 1
                candidate = self.generator.generate(
                    state,
                    text,
                    policy,
                    settings,
                    deadline,
                    cancel,
                    feedback,
                    reference,
                    request.form,
                    seed=42
                    + len(state.history)
                    + request.variation
                    + counts["generations"]
                    - 1,
                    regenerate=request.regenerate,
                    previous_candidate=prev_candidate,
                )
                prev_candidate = candidate["text"]
                event("Generator", "Candidate returned", candidate)
                answer = candidate["text"]
                checks = constraint_checks(request.form.instruction() if request.form else text, answer)
                if reference:
                    checks["verbatim_reference"] = answer in reference[
                        "text"
                    ] and answer.endswith((".", "!", "?"))
                if act == "correction":
                    checks["correction_changes_answer"] = (
                        answer.strip()
                        != (previous.last_generated_response or "").strip()
                    )
                if "max_words" in state.constraints:
                    checks["word_limit"] = (
                        len(answer.split()) <= state.constraints["max_words"]
                    )
                if (
                    continuing
                    and re.search(r"shorter|shorten", text, re.I)
                    and previous.last_generated_response
                ):
                    original = (
                        previous.last_email
                        if mode == "email"
                        else previous.last_generated_response
                    )
                    if original:
                        checks["shorter_than_previous"] = len(answer.split()) < len(
                            original.split()
                        )
                if state.pending_clarification == "topic":
                    checks["asks_for_topic"] = "?" in answer and bool(
                        re.search(r"topic|subject|about|hot take", answer, re.I)
                    )
                if mode == "email" and not state.pending_clarification:
                    checks["email_format"] = (
                        bool(re.search(r"(?im)^\s*(?:\*\*)?subject:", answer))
                        and "\n" in answer.strip()
                    )
                if mode == "email" and re.search(
                    r"\bI(?:'ve| have) (?:already )?sent (?:the |your )?email",
                    answer,
                    re.I,
                ):
                    checks["no_claim_of_sending"] = False
                if mode == "chat" and not state.pending_clarification:
                    if re.search(
                        r"\b(?:i'?m|i am|my name is)\s+(?:claude|qwen|chatgpt|gpt)\b",
                        answer,
                        re.I,
                    ):
                        checks["stays_in_character"] = False
                    if (
                        previous.last_generated_response
                        and previous.history
                        and previous.history[-1].get("mode") == "chat"
                        and len(previous.history) >= 2
                        and previous.history[-2].get("content", "").strip().lower()
                        != text.strip().lower()
                    ):
                        prev_reply = previous.last_generated_response.strip()
                        curr_reply = answer.strip()
                        if curr_reply == prev_reply or (
                            len(prev_reply) >= 40
                            and len(curr_reply) >= 40
                            and (
                                prev_reply in curr_reply
                                or curr_reply[:60] == prev_reply[:60]
                            )
                        ):
                            checks["no_verbatim_repeat"] = False
                    checks.update(chat_coherence_checks(text, answer))
                if state.intent == "opinion" and state.topic:
                    checks["opinion_given"] = not answer.strip().endswith(
                        "?"
                    ) and not re.search(
                        r"I (?:cannot|can't) (?:assist|help)", answer, re.I
                    )
                    checks["not_only_definition"] = not bool(
                        re.match(
                            r"^\s*"
                            + re.escape(state.topic)
                            + r"\s+(?:refers to|is (?:the|a) (?:study|process|system))",
                            answer,
                            re.I,
                        )
                    )
                    topic_tokens = [w for w in re.findall(r"[a-z]{4,}", state.topic.lower())]
                    if topic_tokens:
                        checks["stays_on_topic"] = any(
                            tok[:5] in answer.lower() for tok in topic_tokens
                        )
                for name in ("language", "tone"):
                    if name in state.constraints:
                        checks[f"requested_{name}"] = None
                if state.constraints.get("format", "").lower() == "bullet points":
                    checks["bullet_format"] = bool(
                        re.search(r"(?m)^\s*[-*•]\s+", answer)
                    )
                failed = [key for key, value in checks.items() if value is False]
                report = {}
                if (
                    variant in ("evaluated", "full")
                    and not fast
                    and counts["evaluations"] < settings.max_evaluations
                ):
                    report = evaluate(objective, answer, True)
                    report["checks"].update(checks)
                    report["consistency"] = (
                        f"Previous objective retained: {continuing}. Semantic consistency unverified."
                    )
                    report["objective_satisfaction"] = (
                        "Explicit checks failed: " + ", ".join(failed)
                        if failed
                        else "Explicit checks passed. Overall satisfaction and factual accuracy unverified."
                    )
                event("Orchestrator", "Candidate checks", checks)
                feedback = "Correct these issues: " + ", ".join(failed)
                if "no_perspective_flip" in failed:
                    feedback += " Answer in first person ('I', 'my') using your approved identity; do not claim the user is a cat or ask about the user."
                if "no_role_refusal" in failed:
                    feedback += " Answer the user's request directly and helpfully without claiming you cannot speak or help."
                if "no_verbatim_repeat" in failed:
                    feedback += " Do not repeat your previous reply verbatim; give a fresh, direct response to the new message."
                if "bullet_format" in failed:
                    feedback += " Format every item as a markdown bullet line starting with '- ' (do not use numbered lists)."
                if "valid_json" in failed:
                    feedback += " Output raw JSON only with no markdown code fences, backticks, or prose."
                if "stays_on_topic" in failed and state.topic:
                    feedback += f" Keep your hot take explicitly about {state.topic} and name '{state.topic}' directly."
                if "word_limit" in failed and "max_words" in state.constraints:
                    limit_val = state.constraints["max_words"]
                    feedback += (
                        f" Keep the entire email under {limit_val} words "
                        f"(previous attempt was {len(answer.split())} words). "
                        "Remove filler phrases like 'I hope this email finds you well' and keep the body to 1-2 short sentences."
                    )
                if failed and variant == "full":
                    if (
                        counts["generations"] >= settings.max_generations
                        or state.iterations >= settings.max_iterations
                    ):
                        if settings.max_iterations <= 1:
                            action("REQUEST_REVISION")
                            raise InferenceStopped()
                        action("ACCEPT_RESPONSE", "budget_fallback")
                        commit_answer(answer)
                        break
                    action("REQUEST_REVISION")
                    state.iterations += 1
                    feedback += "\nPrevious candidate: " + answer
                    continue
                if variant == "full" and not fast:
                    review_rubric = {
                        "email": "App mode is EMAIL. Accept if this is a complete outgoing email starting with 'Subject:' using only supplied facts. Revise only for a concrete defect. A low relevance score alone does not establish a defect.",
                        "analyze": "App mode is ANALYZE. Accept if this directly performs the requested analysis grounded in supplied evidence without inventing facts. Revise only for a concrete defect. A low relevance score alone does not establish a defect.",
                        "dataset": "App mode is DATASET. Accept if this directly performs the requested dataset step grounded in supplied PDF text without inventing facts. Revise only for a concrete defect. A low relevance score alone does not establish a defect.",
                        "chat": "App mode is CHAT. Accept if this engages naturally and directly with the user's message. Revise only for a concrete defect. A low relevance score alone does not establish a defect.",
                    }[mode]
                    choice = choose(
                        ["ACCEPT_RESPONSE", "REQUEST_REVISION"],
                        review_rubric,
                        {
                            "mode": mode,
                            "objective": objective,
                            "candidate": answer,
                            "checks": checks,
                            "relevance": report.get("relevance_logit"),
                        },
                    )
                    if choice == "REQUEST_REVISION":
                        if counts["generations"] >= settings.max_generations:
                            if settings.max_iterations <= 1:
                                raise InferenceStopped()
                            action("ACCEPT_RESPONSE", "budget_fallback")
                            commit_answer(answer)
                            break
                        feedback = (
                            "Answer the assignment directly, keeping the given facts and requested format. Previous candidate:\n"
                            + answer
                        )
                        continue
                else:
                    action("ACCEPT_RESPONSE")
                commit_answer(answer)
                break
        except InferenceStopped:
            if cancel.is_set():
                state.status = "cancelled"
            elif prev_candidate and settings.max_iterations > 1:
                action("ACCEPT_RESPONSE", "budget_fallback")
                commit_answer(prev_candidate)
            else:
                state.status = "budget_exhausted"
        event(
            "Orchestrator",
            "Remaining budget",
            {
                "iterations": settings.max_iterations - state.iterations,
                "interpretations": settings.max_interpretations
                - counts["interpretations"],
                "evaluations": settings.max_evaluations - counts["evaluations"],
                "generations": settings.max_generations - counts["generations"],
                "seconds": max(0, deadline - time.perf_counter()),
            },
        )
        action("STOP")
        elapsed = (time.perf_counter() - start) * 1000
        return dict(
            state=state.model_dump(),
            status=state.status,
            response=state.last_generated_response
            if state.status in ("accepted", "clarification", "conversation_ended")
            else None,
            trace=trace,
            decisions=decisions,
            counts=counts,
            elapsed_ms=elapsed,
            generation=candidate,
            email_workflow=email_workflow,
            chat_workflow=chat_workflow,
        )
