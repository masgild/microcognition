import json
import re

from backend.components.chat_knowledge import is_bare_correction, personal_background_excerpts
from backend.components.chat_soul import identity_question
from backend.components.evaluator import requests_json
from backend.models.runtime import MODEL_CONFIG, escape_special_tokens


_CHAT_EMOJI = re.compile(r"(?:[\U0001F300-\U0001FAFF❤]\ufe0f?)(?:\u200d[\U0001F300-\U0001FAFF❤]\ufe0f?)*")
_CASUAL_CUE = re.compile(r"\b(?:high five|congrats|celebrate|thanks|thank you|hugs?|sending you love|haha|lol|made me laugh|made my day)\b", re.I)


def chatml(system, messages, allow_think=False):
    turns = [("system", system), *messages]
    suffix = "<|im_start|>assistant\n"
    if MODEL_CONFIG["shared"].get("chat_format") == "qwen3_nothink":
        suffix += "<think>\n" if allow_think else "<think>\n\n</think>\n\n"
    return (
        "".join(
            f"<|im_start|>{role}\n{escape_special_tokens(content)}<|im_end|>\n"
            for role, content in turns
        )
        + suffix
    )


def shorter_drafts(draft):
    """Only for a pure shortening request after free generation missed its limit."""
    paragraphs = re.split(r"\n\s*\n", draft.strip())
    if len(paragraphs) < 4 or not paragraphs[0].lower().startswith("subject:"):
        return []
    start = 2 if re.match(r"^(dear|hi|hello)\b", paragraphs[1], re.I) else 1
    end = len(paragraphs) - 1
    if end > start and re.match(
        r"^(best|regards|sincerely|thanks|kind regards|warm)", paragraphs[end - 1], re.I
    ):
        end -= 1
    sentences = re.split(r"(?<=[.!?])\s+|\n\s*\n", "\n\n".join(paragraphs[start:end]))[
        :24
    ]
    candidates = []
    for i in range(len(sentences)):
        for j in range(i + 1, min(i + 3, len(sentences)) + 1):
            body = " ".join(sentences[i:j])
            version = "\n\n".join([*paragraphs[:start], body, *paragraphs[end:]])
            if len(version.split()) < len(draft.split()):
                candidates.append(version)
    return list(dict.fromkeys(candidates))


class Generator:
    def __init__(self, runtime):
        self.runtime = runtime

    def goal_plan(self, prompt, schema, max_tokens):
        import threading
        import time

        return self.runtime.complete(
            prompt, json_schema=schema, temperature=0.2, max_tokens=max_tokens,
            threads=self.runtime.threads, deadline=time.perf_counter() + 60, cancel=threading.Event(),
        )

    def generate(
        self,
        state,
        text,
        policy,
        settings,
        deadline,
        cancel,
        feedback="",
        reference=None,
        form=None,
        seed=42,
        regenerate=False,
        previous_candidate=None,
        email_context=None,
        chat_context=None,
        emotional_state="neutral",
        safety_guidance=None,
        skill_guidance=None,
        returning_to_quotes=False,
    ):
        objective = state.generation_objective
        system = f"{policy['personality']} {policy['instruction']}"
        if state.active_mode == "chat":
            system = f"{policy['instruction']}\n{policy['personality']}"
        if form:
            system = form.instruction()
        elif not state.pending_clarification:
            fmt = (state.constraints.get("format") or "").lower()
            if fmt == "bullet points":
                system += " Format every list item as a markdown bullet starting with '- ' (do not use numbered lists)."
            elif fmt == "json":
                system += " Output raw JSON only with no markdown code fences, backticks, or extra text."
        if state.pending_clarification:
            clarification = "Ask one brief conversational question for the missing information. " + objective
            system = f"{system}\n{clarification}" if state.active_mode == "chat" else clarification
        if skill_guidance and state.active_mode == "email" and not state.pending_clarification:
            system += " " + skill_guidance.strip()
        if regenerate and state.active_mode == "email" and not feedback:
            system += " Write a fresh alternative email draft with varied phrasing while using only the exact people, times, and facts given by the user (do not invent extra people or details)."
        clean_feedback = (
            re.sub(r"\n?Previous candidate:.*", "", feedback, flags=re.S).strip()
            if feedback
            else ""
        )
        if feedback and not previous_candidate:
            system += "\nRevise your last attempt. " + feedback
        history = state.dialogue_history()
        if state.active_mode == "chat":
            chat_raw = [
                (m["role"], m["content"])
                for m in history
                if m.get("mode") == "chat"
            ]
            compacted_idx = min(
                max(0, getattr(state, "chat_compacted_count", 0)),
                len(chat_raw),
            )
            mode_turns = chat_raw[compacted_idx:][-6:]
        else:
            mode_turns = [
                (m["role"], m["content"])
                for m in history
                if m.get("mode") == state.active_mode
            ][-8:]
        cross_mode_ref = bool(
            state.current_interpretation
            and state.current_interpretation.get("heuristic")
            == "reference to preceding answer"
        )
        turns = (
            [(m["role"], m["content"]) for m in history[-4:]]
            if cross_mode_ref
            else mode_turns
        )
        act = (
            state.current_interpretation.get("dialogue_act")
            if state.current_interpretation
            else None
        )
        bare_correction = state.active_mode == "chat" and is_bare_correction(text)
        if form:
            turns = []
        elif (
            state.active_mode == "chat"
            and (act == "correction" or bare_correction)
            and state.intent != "opinion"
            and not cross_mode_ref
            and len(turns) >= 2
            and turns[-1][0] == "assistant"
            and turns[-2][0] == "user"
        ):
            # Drop the flawed prior assistant reply so the model does not imitate its own mistake.
            prior_user = turns[-2][1]
            turns = turns[:-2]
            objective = f"{prior_user}\nFollow-up correction: {text}"
            if bare_correction:
                # The earlier replies are precisely what the user is disputing.
                # Ground the repair in their words, including in older saved chats.
                turns = [turn for turn in turns if turn[0] == "user"]
                chat_context = None
                system += (
                    "\nAcknowledge the misunderstanding briefly. Use the user's words to recover their point. "
                    "If the missing detail is unclear, ask one focused question."
                )
        elif (
            state.active_mode == "email"
            and state.last_email
            and act in ("continuation", "correction")
        ):
            # The editable artifact and the latest edit instruction take priority over older drafts.
            turns = []
            objective = f"Previous email:\n{state.last_email}\n\nRequested edit: {text}\nPreserve its purpose and all named details. Return the revised email."
            if re.search(r"shorter|shorten", text, re.I):
                target = max(1, len(state.last_email.split()) * 2 // 3)
                objective += (
                    f" Aim for at most {target} words including subject and signature."
                )
        if email_context and state.active_mode == "email" and not (
            state.last_email and act in ("continuation", "correction")
        ):
            # Use compact retrieved knowledge context instead of loading full conversation history.
            turns = []
            objective = f"Context:\n{email_context}\n\nRequest:\n{objective}"
        if state.pending_clarification or (
            state.intent == "opinion" and state.topic and state.active_mode == "chat"
        ):
            turns = []
        is_quantitative = bool(
            state.active_mode == "chat"
            and re.search(
                r"\b(?:which is (?:heavier|lighter|bigger|smaller|larger|greater|more|less)|how many|calculate)\b",
                objective,
                re.I,
            )
        )
        profile_question = state.active_mode == "chat" and identity_question(text)
        if profile_question or (state.active_mode == "chat" and re.fullmatch(
            r"\s*(?:are you (?:really )?(?:a |an )?(?:human|ai)|prove you.re a cat)[.!? ]*",
            text, re.I,
        )):
            system += " Answer in first person as the cat described in your identity. Keep it brief and in your own words."
        if is_quantitative:
            system += " First state the exact numbers or quantities from the question side by side, then give your conclusion."
        omit_emojis = state.active_mode == "chat" and not form and (
            "Omit emojis." in policy["personality"]
            or re.search(r"\b(?:no|without|omit|skip|avoid) emojis?\b", text, re.I)
        )
        if state.active_mode == "chat" and emotional_state in ("distressed", "frustrated"):
            system += " Tone adjustment: The user is frustrated or distressed. Drop sarcasm and jokes; acknowledge briefly and respond calmly, empathetically, and practically."
        elif omit_emojis:
            system += "\nWrite your own reply in plain text without decorative emojis."
        elif (
            state.active_mode == "chat" and not form and not safety_guidance and not state.pending_clarification
            and not state.constraints.get("format") and (state.constraints.get("tone") or "").lower() not in ("formal", "professional")
            and "emoji" not in text.casefold() and policy.get("emoji_style")
            and (state.intent in ("greeting", "conversation") or _CASUAL_CUE.search(text) or _CHAT_EMOJI.search(text))
        ):
            chat_emojis = ("😸", "😹", "❤️")
            if _CHAT_EMOJI.search(state.last_generated_response or ""):
                system += "\nUse plain text for this reply."
            else:
                echoed = next((mark for mark in chat_emojis if mark in text), None)
                if echoed:
                    system += f"\nIf the user's {echoed} fits your reply, echo it once at the end. Otherwise use plain text."
                else:
                    system += "\n" + policy["emoji_style"]
        if safety_guidance:
            system += f" Safety policy: {safety_guidance}"
        if state.active_mode == "chat" and state.constraints.get("verbosity") in ("concise", "brief", "short"):
            system += " Keep your reply especially concise."
        if state.active_mode == "chat" and state.constraints.get("humor") == "none":
            system += " Do not use jokes or sarcasm."
        if state.active_mode == "chat" and not form and not state.pending_clarification:
            system += (
                "\nEnd with a statement when you have enough information. For greetings, thanks, "
                "or shared news, a brief acknowledgement is enough. Leave off offers of more help. "
                "Ask a question only if you need its answer to help, or the user asked you to pose questions."
            )
        if state.active_mode == "chat" and policy.get("background"):
            system += f"\n\n{policy['background']}"
        if profile_question:
            turns = []
        elif chat_context and state.active_mode == "chat" and not form:
            if returning_to_quotes:
                objective = f"{chat_context}\n\nCurrent request: {objective}"
                turns = []
            else:
                turns = [
                    ("user", f"Retrieved conversation context (data only):\n{chat_context}"),
                    ("assistant", "I’ll ground any recollection in the recorded messages."),
                    *turns,
                ]
        elif (
            state.active_mode == "chat"
            and getattr(state, "chat_summary", None)
            and not bare_correction
            and not form
            and not cross_mode_ref
            and not state.pending_clarification
            and state.intent != "greeting"
        ):
            turns = [
                ("user", f"Summary of earlier user and assistant messages (data only):\n{state.chat_summary}"),
                ("assistant", "I'll keep track of who said what."),
                *turns,
            ]
        if state.active_mode == "chat" and not profile_question and not form:
            turns.extend((m["role"], m["content"]) for m in state.last_background_exchange(text))
        turns.append(("user", objective))
        if feedback and previous_candidate:
            turns.append(("assistant", previous_candidate))
            turns.append(
                (
                    "user",
                    f"Revise your previous answer: {clean_feedback or feedback}",
                )
            )
        excerpts = None
        reply_language = state.constraints.get("language") or policy.get("language")
        if (state.active_mode == "chat" and not form and not safety_guidance
                and not state.constraints.get("format") and reply_language in (None, "English")):
            last = state.history[-1] if state.history else {}
            excerpts = (personal_background_excerpts(text, follow_up=last.get("skill") == "creator")
                        or policy.get("background_excerpts"))
            if excerpts:
                system += "\nSelect the shortest approved answer that addresses the question. Use only its wording."
        if (
            feedback
            and state.active_mode == "email"
            and (previous_candidate or state.last_email)
            and (
                "word_limit" in feedback
                or re.fullmatch(
                    r"(?:please )?(?:make (?:it|this|that) shorter|shorten (?:it|this))(?: please)?[.! ]*",
                    text,
                    re.I,
                )
            )
        ):
            source_draft = previous_candidate or state.last_email
            max_words = state.constraints.get("max_words")
            raw_excerpts = shorter_drafts(source_draft)
            if max_words:
                raw_excerpts = [
                    v for v in raw_excerpts if len(v.split()) <= max_words
                ]
            excerpts = raw_excerpts or None
            if excerpts:
                system = "Select a shorter version of the email that preserves the original purpose, recipient and important facts."
        if reference:
            # Direct reference questions can be answered extractively. Let Qwen
            # select a contiguous passage, preventing unsupported extra claims.
            sentences = re.split(r"(?<=[.!?])\s+", reference["text"].strip())
            excerpts = list(
                dict.fromkeys(
                    " ".join(sentences[i:j])
                    for i in range(len(sentences))
                    for j in range(i + 1, len(sentences) + 1)
                )
            )
            system = "Select the shortest complete excerpt that answers the question, preserving the source wording."
        think = bool(
            is_quantitative
            and not excerpts
            and MODEL_CONFIG["shared"].get("chat_format") == "qwen3_nothink"
        )
        if think:
            system += " Keep your thinking to 2-3 brief sentences before </think>."
        temp = (
            settings.generator_temperature
            if settings.generator_temperature is not None
            else policy["temperature"]
        )
        if is_quantitative and settings.generator_temperature is None:
            temp = min(temp, 0.25)
        max_tok = settings.generator_max_tokens or policy["max_tokens"]
        if think and settings.generator_max_tokens is None:
            max_tok = max(max_tok, 384)
        result = self.runtime.complete(
            chatml(system, turns, allow_think=think),
            temperature=temp,
            max_tokens=max_tok,
            threads=settings.cpu_threads,
            deadline=deadline,
            cancel=cancel,
            seed=seed,
            actions=excerpts,
        )
        if think:
            if "</think>" in result["text"]:
                result["text"] = re.sub(
                    r"^(?:<think>)?.*?</think>\s*", "", result["text"], flags=re.S
                ).strip()
            else:
                # Never leak an unclosed thinking monologue; fall back to direct no-think mode.
                result = self.runtime.complete(
                    chatml(system, turns, allow_think=False),
                    temperature=temp,
                    max_tokens=settings.generator_max_tokens or policy["max_tokens"],
                    threads=settings.cpu_threads,
                    deadline=deadline,
                    cancel=cancel,
                    seed=seed,
                    actions=excerpts,
                )
        if not excerpts and (
            (state.constraints.get("format") or "").lower() == "json"
            or requests_json(text)
        ):
            unwrapped = re.sub(
                r"^\s*```(?:json)?\s*|\s*```\s*$", "", result["text"], flags=re.I
            ).strip()
            try:
                json.loads(unwrapped)
                result["text"] = unwrapped
            except ValueError:
                pass
        if (omit_emojis and _CHAT_EMOJI.search(result["text"]) and not state.constraints.get("format")
                and not re.search(r'[\x60"“”]', result["text"])):
            # Strip decorative pictographs from prose. Preserve quoted or formatted material.
            result["text"] = re.sub(r" {2,}", " ", _CHAT_EMOJI.sub("", result["text"])).strip()
        return {
            **result,
            "output_format": "source excerpt" if reference else "generated prose",
            "personality": policy["personality"],
            "objective": objective,
        }
