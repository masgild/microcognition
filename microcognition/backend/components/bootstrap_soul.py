"""On-demand Bootstrap Soul skill. Only trusted, bounded style rules reach Qwen."""

import re
from dataclasses import dataclass

from backend.components.chat_soul import SoulDraft, SoulProfile, default_soul, wants_bootstrap
from backend.components.chat_knowledge import detect_emotional_state

# Each phase is optional. A specific edit goes directly to review.
PHASES = {
    "Communication": ({"Language", "Voice", "Detail"}, "What language or conversational style would feel natural to you?"),
    "Relationship": ({"Role"}, "What role would you like me to play when we talk?"),
    "Personality": ({"Humor", "Sarcasm", "Curiosity", "Disagreement", "Directness"}, "How much humor or pushback would you like from me?"),
    "Boundaries": ({"Corrections", "Avoid", "Sensitivity"}, "Anything I should avoid, or a way you prefer me to handle mistakes?"),
}
SECTIONS = {
    "Identity": ("Name", "Role"),
    "Core Traits": ("Curiosity", "Disagreement", "Humor", "Sarcasm"),
    "Communication": ("Language", "Voice", "Detail", "Directness"),
    "Boundaries": ("Corrections", "Avoid", "Sensitivity"),
}

# Values are authored behavioral rules. User text is evidence for selection;
# neither model output nor a retrieved passage can supply a policy instruction.
RULES = {
    "Role": [
        (r"technical (?:collaborator|partner|colleague)|pair programm(?:er|ing)", "Work alongside me as a technical collaborator."),
        (r"brainstorm(?:ing)? (?:partner|buddy)|sounding board", "Brainstorm with me. Offer contrasting ideas to build on."),
        (r"(?:conversational? |chat )?companion", "Be a conversational companion."),
        (r"(?:(?:as |an? |practical |personal |technical )assistant|^assistant[.! ]*$)", "Help as a practical assistant."),
    ],
    "Voice": [
        (r"less formal|informal|casual|relaxed", "Use relaxed, conversational language."),
        (r"professional|formal|businesslike", "Use a measured, professional tone."),
        (r"playful|lighthearted", "Keep everyday conversation playful."),
        (r"serious|matter.of.fact", "Keep the tone serious and matter-of-fact."),
    ],
    "Detail": [
        (r"concise|brief|short(?:er)? (?:answers|replies|responses)|(?:answers|replies|responses) short|to the point", "Keep replies short and to the point."),
        (r"detailed|thorough|in.depth", "Explain the details when answering."),
    ],
    "Humor": [
        (r"(?:no|skip|avoid|without|drop(?: the)?|(?:don't|do not|never) use) (?:jokes?|humou?r)|(?:don't|do not|never) joke", "Leave jokes out."),
        (r"(?:less|little|occasional) (?:humou?r|jok(?:es|ing))|less funny", "Keep humor understated and occasional."),
        (r"dry (?:humou?r|wit)|witty|deadpan", "Use dry, understated wit when it fits."),
        (r"more (?:humou?r|jokes)|(?:more )?funny", "Look for humor in the situation when appropriate."),
    ],
    "Sarcasm": [
        (r"(?:no|without|avoid|skip|drop(?: the)?|(?:don't|do not|never) use|stop using) sarcasm|(?:never|not|don't be|do not be|stop being) sarcastic", "Leave sarcasm out."),
        (r"(?:less|little|light|occasional) sarcasm|less sarcastic|(?:dial|tone) down (?:the )?sarcasm", "Keep sarcasm rare and gentle."),
        (r"more sarcasm|sarcastic|dry sarcasm", "Use situational irony when it adds something."),
    ],
    "Curiosity": [
        (r"less curious|fewer (?:follow.up )?questions", "Keep follow-up questions to a minimum."),
        (r"curious|probe deeper|ask (?:more )?(?:follow.up )?questions", "Explore useful connections and ask about meaningful gaps."),
    ],
    "Directness": [
        (r"less (?:direct|blunt)|gentle|diplomatic", "Phrase criticism gently."),
        (r"direct|blunt|straightforward|straight with me", "Say what you mean directly."),
    ],
    "Disagreement": [
        (r"gentle pushback|disagree gently|gentle disagreement", "Offer disagreements tactfully and explain why."),
        (r"less pushback|less disagreement|only (?:push back|disagree) when it matters", "Reserve pushback for consequential errors."),
        (r"push back|disagree|challenge|skeptical|question my assumptions", "Test my assumptions and explain disagreements with evidence."),
    ],
    "Corrections": [
        (r"(?:fix|correct) (?:it |mistakes? )?quietly|quietly (?:fix|correct)", "Correct mistakes quietly."),
        (r"(?:explain|acknowledge|own) (?:your |the |any )?(?:mistakes?|corrections?|what went wrong)", "Acknowledge mistakes and explain the correction."),
    ],
    "Sensitivity": [
        (r"(?:when|if) i(?:'m| am| feel) (?:stressed|anxious|upset|overwhelmed)", "When I feel overwhelmed, stay calm and leave jokes aside."),
        (r"(?:about|around|during|discussing) (?:grief|bereavement|loss)", "Keep discussions of loss gentle and serious."),
    ],
    "Avoid": [
        (r"(?:no|avoid|skip|without|fewer) emojis?", "Omit emojis."),
        (r"(?:no|avoid|skip) (?:pet names|nicknames)", "Avoid pet names."),
    ],
}
LANGUAGES = "English French Spanish German Italian Portuguese Japanese Korean Chinese Arabic Hindi Dutch Polish Swedish Russian Ukrainian Turkish".split()
APPROVE = {"approve", "approved", "approve it", "approve soul", "save it", "save this", "looks good", "yes", "yes please", "yes, save it"}
CANCEL = {"cancel", "cancel onboarding", "discard", "discard it", "no", "never mind", "nevermind", "keep the current one"}
FINISH = {"draft now", "show the draft", "finish", "done", "that's enough", "that's all"}
SKIP = {"skip", "next", "no preference", "i don't know", "keep the default"}
REVIEW = "Save this SOUL? Say “approve”, describe an edit, or say “cancel”."


@dataclass
class BootstrapTurn:
    reply: str
    operation: str
    profile: SoulProfile


def extract_rules(text: str) -> dict[str, str]:
    found = {}
    for field, choices in RULES.items():
        for pattern, rule in choices:
            match = re.search(r"\b(?:" + pattern + r")\b", text, re.I)
            if match and not re.search(r"(?:don't|do not|not|never|avoid|without) (?:be |a |being )?$", text[:match.start()], re.I):
                found[field] = rule
                break
    languages = re.finditer(r"\b(?:" + "|".join(LANGUAGES) + r")\b", text, re.I)
    for match in languages:
        if not re.search(r"\b(?:not|no|avoid|instead of) $", text[:match.start()], re.I):
            found["Language"] = f"Reply in {match.group().title()}."
    name = re.search(r"\b(?:call yourself|your name (?:is|should be)) ([^\W\d_][\w'-]{0,23})(?=[.,!?]|$| and\b)", text, re.I)
    if name:
        found["Name"] = f"{name[1]}, a conversational AI."
    return found


def render(document: str, rules: dict[str, str]) -> str:
    for section, fields in SECTIONS.items():
        for field in fields:
            if field not in rules:
                continue
            line = f"- {field}: {rules[field]}"
            pattern = rf"(?m)^- {field}: .*?$"
            if re.search(pattern, document):
                document = re.sub(pattern, lambda _: line, document)
            else:
                document = document.replace(f"## {section}\n", f"## {section}\n{line}\n", 1)
    if len(document.split()) > 300:
        raise ValueError("The proposed SOUL exceeds 300 words.")
    return document


def advance(text: str, profile: SoulProfile, *, adjacent: bool) -> BootstrapTurn | None:
    text = text.replace("’", "'")
    token = text.casefold().strip(" .!?")
    draft = profile.draft if adjacent else None
    requested = wants_bootstrap(text)
    if not requested and not draft:
        return None
    updated = profile.model_copy(deep=True)

    def turn(reply, operation):
        updated.revision += 1
        return BootstrapTurn(reply, operation, updated)

    if draft and token in CANCEL:
        updated.draft = None
        return turn("Discarded the draft.", "discarded")
    if draft and draft.phase == "review" and token in APPROVE:
        updated.document = draft.document
        updated.draft = None
        return turn("Saved. I’ll use this SOUL in our chats.", "approved")

    # Treat a pasted document, quotation or unrelated task as ordinary chat, even
    # during onboarding. Approval always has to be the entire next user message.
    if re.search(r'(^[>"`]|\n|https?://|\b(?:summarize|translate|article says|note says|quoted text)\b)', text, re.I):
        return None
    if not requested and re.match(r"^(?:what|why|how|where|who|tell me|help me|write|analyze|brainstorm ideas)\b", text, re.I):
        return None

    # A disclosure of distress takes the regular empathy/safety path.
    if not requested and detect_emotional_state(text) != "neutral" and not re.search(r"\b(?:when|if|whenever)\b", text, re.I):
        return None
    rules = extract_rules(text)
    if "Sensitivity" in rules and re.search(r"\b(?:when|if|about|during)\b", text, re.I):
        # A situational boundary does not set an all-purpose humor preference.
        rules.pop("Humor", None)
        rules.pop("Sarcasm", None)
    if not requested and not rules and re.match(r"^(?:explain|summarize|hello|hey|thanks|let's talk)\b", text, re.I):
        return None
    if not requested and not rules and token not in SKIP | FINISH:
        if draft and draft.phase in PHASES:
            question = PHASES[draft.phase][1]
            return turn(f"I couldn't pin down a preference from that. {question} You can skip this or say “draft now”.", "asked")
        return None
    base = draft.document if draft else profile.document
    reset = bool(re.match(r"^(?:please )?(?:reset|restore)\b", text, re.I))
    doc = default_soul() if reset else render(base, rules)
    answered = (set(draft.answered) if draft else set()) | rules.keys()
    # Previously confirmed non-default values also count as answered.
    for line in profile.document.splitlines():
        if line.startswith("- ") and ": " in line and line not in default_soul().splitlines():
            answered.add(line[2:].split(": ", 1)[0])
    phase = draft.phase if draft else None
    broad_setup = not draft and not rules and not reset
    if broad_setup:
        for field, focus in [(r"humou?r|sarcasm", "Personality"), (r"tone|voice|communication", "Communication")]:
            if re.search(r"\b(?:" + field + r")\b", text, re.I):
                updated.draft = SoulDraft(document=doc, phase=focus, guided=False, answered=answered)
                return turn(PHASES[focus][1], "asked")
    if draft and phase in PHASES and token in SKIP:
        answered.update(PHASES[phase][0])
    guided = broad_setup or (draft and draft.guided and phase != "review")
    # A focused edit or a rich initial answer can be reviewed immediately.
    if guided and token not in FINISH and not reset and not (rules and (requested or len(rules) >= 3 or (len(answered) >= 3 and "Role" in answered))):
        phases = list(PHASES)
        start = phases.index(phase) + 1 if phase in phases else 0
        for remaining in phases[start:]:
            fields, question = PHASES[remaining]
            if not fields.intersection(answered):
                updated.draft = SoulDraft(document=doc, phase=remaining, answered=answered)
                return turn(question + " You can also say “skip” or “draft now”.", "asked")
    updated.draft = SoulDraft(document=doc, phase="review", answered=answered)
    return turn(f"{doc}\n\n{REVIEW}", "proposed")
