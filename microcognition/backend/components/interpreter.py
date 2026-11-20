"""POTION supplies similarities. Dialogue acts and state transitions are rules."""

import re
from time import perf_counter

import numpy as np

from backend.components.chat_knowledge import appearance_disclosure
from backend.components.chat_soul import identity_question

PROTOTYPES = {
    "greeting": "hello, hi, good morning",
    "explanation": "explain why something happens, how does it work?",
    "question": "what is the answer to my question?",
    "opinion": "give me your hot take or unpopular opinion",
    "instruction": "please do this for me, follow these instructions",
    "writing": "write an email, draft a reply, compose a message",
    "revision": "rewrite the previous draft, make it shorter or friendlier",
    "correction": "that is not what I asked, you misunderstood me",
    "clarification": "here is the missing detail you asked for",
    "continuation": "continue the previous response, tell me more",
    "emotion": "I feel unhappy and frustrated",
    "conversation": "let's chat, here's a joke",
    "analysis": "analyze these findings, compare the options",
}


class Interpreter:
    def __init__(self, runtime):
        self.runtime = runtime
        self.labels = list(PROTOTYPES)
        values = list(PROTOTYPES.values())
        raw = runtime.embed_many(values) if hasattr(runtime, "embed_many") else [runtime.embed(text) for text in values]
        vectors = np.array(raw)
        self.prototypes = vectors / np.maximum(
            np.linalg.norm(vectors, axis=1, keepdims=True), 1e-10
        )

    def interpret(self, text, state, mode, excluded=(), has_form=False):
        start = perf_counter()
        if has_form:
            intent = "writing" if mode == "email" else "analysis"
            meaning = (
                "Structured email composer request"
                if mode == "email"
                else "Structured dataset creation request"
                if mode == "dataset"
                else "Structured document analysis request"
            )
            return dict(
                meaning=meaning,
                intent=intent,
                context=f"{mode} structured form",
                dialogue_act="new_request",
                continues_previous_objective=False,
                topic=None,
                uncertainty=None,
                heuristic="structured form",
                learned_similarities={},
                processing_ms=(perf_counter() - start) * 1000,
            )
        vector = np.array(self.runtime.embed(text))
        scores = self.prototypes @ vector / max(np.linalg.norm(vector), 1e-10)
        ranked = sorted(zip(self.labels, scores), key=lambda pair: -pair[1])
        candidates = [(k, v) for k, v in ranked if k not in excluded]
        intent = candidates[0][0] if candidates[0][1] >= 0.35 else "unknown"
        act = "new_request"
        rule = None
        meaning = None
        same_mode = state.active_mode == mode
        has_mode_prev = bool(
            state.mode_objectives.get(mode)
            or any(m.get("mode") == mode for m in state.history)
            or (same_mode and state.current_objective)
        )
        has_any_prev = bool(state.current_objective or state.history)
        identity = identity_question(text) if mode == "chat" else None
        disclosure = appearance_disclosure(text) if mode == "chat" else None
        if identity:
            intent, rule = "question", f"asks for assistant {identity}"
            meaning = f"The user asks about the assistant's {identity}."
        elif disclosure:
            intent, rule = "emotion", "user describes their own appearance"
            meaning = "The user feels bad about their own appearance."
            if disclosure == "correction":
                act = "correction"
        elif has_any_prev and re.search(
            r"\b(that.?s (?:not|wrong|a definition)|that didn.?t answer|you didn.?t answer|i (?:meant|asked (?:for|how|what|why|who|if|about|whether)|was asking)|you misunderstood|not what i asked)\b",
            text,
            re.I,
        ):
            intent, act, rule = "correction", "correction", "explicit correction"
        elif (
            re.match(
                r"^(?:make (?:it|this|that)|shorten|rewrite|translate (?:it|this)|more formal|continue|tell me more|go on|can you elaborate)\b",
                text,
                re.I,
            )
            and has_mode_prev
        ):
            intent, act, rule = (
                "revision",
                "continuation",
                "revision or follow-up wording",
            )
        elif has_any_prev and re.search(
            r"\b(?:that (?:opinion|answer|response|email)|your reasoning|the previous (?:draft|message)|explain that)\b",
            text,
            re.I,
        ):
            intent, act, rule = (
                "continuation",
                "continuation",
                "reference to preceding answer",
            )
        elif (
            same_mode
            and state.pending_clarification
            and not re.match(
                r"^(?:instead|new topic|why|how|what|write|give|tell|explain)\b",
                text,
                re.I,
            )
        ):
            intent, act, rule = (
                state.intent,
                "clarification",
                "reply to outstanding question",
            )
        elif re.search(r"\b(hot take|unpopular opinion|your opinion)\b", text, re.I):
            intent, rule = "opinion", "explicit opinion request"
        elif re.match(r"^(hi|hello|hey|good morning)[!. ]*$", text, re.I):
            intent, rule = "greeting", "greeting only"
        else:
            if mode == "email" and intent not in ("writing", "revision", "greeting"):
                intent, rule = "writing", "email workspace prior"
            elif mode == "analyze":
                if re.match(r"^(?:why|how|what causes)\b", text, re.I):
                    intent, rule = "explanation", "analytical question"
                elif intent in ("unknown", "instruction", "writing", "conversation"):
                    intent, rule = "analysis", "analysis workspace prior"
            elif mode == "chat" and intent == "unknown":
                intent, rule = "conversation", "chat workspace fallback"
            if has_mode_prev:
                act = "new_request_or_topic_change"
        topic = None
        if act == "clarification":
            topic = text.strip(" .!?")
        elif intent == "opinion":
            match = re.search(r"\b(?:on|about|regarding)\s+(.+)", text, re.I)
            topic = match.group(1).strip(" .!?") if match else None
        return dict(
            meaning=meaning or PROTOTYPES.get(intent, "Uncertain communicative function"),
            intent=intent,
            context=f"{mode} with {len(state.history)} prior messages",
            dialogue_act=act,
            continues_previous_objective=(
                (has_mode_prev and not disclosure and act in ("continuation", "correction", "clarification"))
                or (
                    has_any_prev
                    and act == "continuation"
                    and rule == "reference to preceding answer"
                )
            ),
            topic=topic,
            uncertainty=None,
            heuristic=rule,
            learned_similarities=dict(candidates[:3]),
            processing_ms=(perf_counter() - start) * 1000,
        )
