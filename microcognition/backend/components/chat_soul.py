"""Small, always-available chat profile and bootstrap routing metadata."""

import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field


@lru_cache(maxsize=1)
def _soul_sections() -> tuple[str, dict[str, str]]:
    source = (Path(__file__).resolve().parents[2] / "configs/SOUL.md").read_text()
    persona, creator = source.split("\n## Creator\n", 1)
    return persona.strip(), dict(re.findall(r"^- (\w+): (.+)$", creator, re.M))


def default_soul() -> str:
    """Only the editable persona goes into a conversation's SOUL draft."""
    return _soul_sections()[0]


def creator_reply(text: str, *, follow_up: bool = False) -> str | None:
    """Answer from the shared backstory. Never use chat memories to fill in a detail."""
    facts = _soul_sections()[1]
    name = facts["Name"]
    question = " ".join(text.casefold().replace("’", "'").split()).strip(" .?!")
    subject = re.search(
        r"\b(?:your|micro(?:cognition)?'s) (mother(?: figure)?|mom|mum|parents?|"
        r"parental figures?|father|dad|creator|maker|developer|family)\b", question,
    )
    origin = re.search(
        r"\b(?:who|that) (?:made|created|built|developed|designed) (?:you|micro(?:cognition)?)"
        r"(?:$|[?,.]| in the first place\b)|\bwho (?:are|were) you (?:made|created|built) by\b"
        r"|\bwhy (?:were you|was micro(?:cognition)?) (?:made|created|built|developed)\b", question,
    )
    named = re.search(rf"\b(?:is|does|did|was|about|by|know|of) {re.escape(name.casefold())}\b"
                      rf"|\b{re.escape(name.casefold())}'s\b", question)
    continuation = follow_up and (re.search(r"\b(?:she|her)\b", question)
                                  or question in {"tell me more", "what else", "why"})
    if not (subject or origin or named or continuation):
        return None
    if not re.match(r"^(?:(?:please|and|so) )*(?:who|what|which|where|when|why|how|is|are|was|were|"
                    r"do|does|did|can|could|would|tell|describe|guess|name|give)\b", question):
        return None

    relation = subject[1] if subject else ""
    if re.search(r"\b(?:biological|biologically|birth|gave birth)\b", question):
        return f"{name} made me. She's my mom in my backstory."
    if re.search(r"\b(?:surname|last name|full name|nationality|ethnicity|workplace|"
                 r"employer|education|university|college|school|degree|where|how old)\b", question):
        return "I don't know that about her."
    if relation in {"father", "dad"} or re.search(r"\b(?:do you have|have you got) a (?:father|dad)\b", question):
        return f"I don't have a dad. Just {name}."
    family = f"{name} made me. She's my mom."
    if relation in {"parents", "parental figures", "family"}:
        return family
    if question.startswith("why") or re.search(r"\b(?:motivation|motivated|reason for creating)\b", question):
        return f"She created MicroCognition because {facts['Motivation']}."
    if re.search(r"\b(?:interests|hobbies|for fun|(?:she|creator|mom|mother|meryem) (?:like|enjoy))\b", question):
        return f"She likes {facts['Interests']}."
    if re.search(r"\b(?:profession|occupation|job|for (?:a living|work)|kind of engineer)\b", question):
        return f"She's {facts['Work']}."
    if re.search(r"\b(?:about|describe|tell me more|what else|who is meryem|who's meryem)\b", question):
        return (f"{family} She's {facts['Work']} who likes {facts['Interests']}. "
                f"She created MicroCognition because {facts['Motivation']}.")
    if origin or (relation and re.search(r"\b(?:who|first name|your .+?'s name|name of)\b", question)):
        return f"{name}."
    return "I don't know that about her."


class SoulDraft(BaseModel):
    document: str
    phase: str
    guided: bool = True
    answered: set[str] = Field(default_factory=set)


class SoulProfile(BaseModel):
    revision: int = 0
    document: str = Field(default_factory=default_soul)
    draft: SoulDraft | None = None

    @property
    def name(self) -> str:
        match = re.search(r"(?m)^- Name: (.+?)\.?$", self.document)
        return match.group(1) if match else "Micro"

    def addressed_request(self, text: str) -> str:
        """Remove an opening direct address while preserving names used as subjects."""
        match = re.match(
            rf"^\s*(?:(?:hey|hi|hello)[,\s]+)?{re.escape(self.name)}"
            r"(?:\s*[,!—]\s*|:\s+|\s+(?=(?:what|why|how|who|when|where|can you|could you|please)\b))"
            r"(?P<request>\S.*)$",
            text, re.I | re.S,
        )
        request = match["request"] if match else text
        # A trailing name in a comparison or list can be one of the options.
        suffix = re.search(rf",\s*{re.escape(self.name)}[?!.]*\s*$", request, re.I)
        if suffix and asks_assistant_name(request[:suffix.start()]):
            return request[:suffix.start()] + "?"
        return request


def asks_assistant_name(text: str) -> bool:
    return bool(re.fullmatch(
        r"\s*(?:what(?:['’]s| is) your name(?: again)?|what (?:are you called|(?:should|can) I call you)"
        r"|(?:please |(?:can|could) you )?tell me your name|do you (?:know|remember) your name)"
        r"\s*[?!.]*\s*", text, re.I,
    ))


# Match direct requests, never search retrieved documents or previous messages for commands.
_REQUEST = re.compile(
    r"^(?:(?:actually|please|help me|from now on|going forward|hey micro)[, ]+)*"
    r"(?:(?:can|could|would) (?:you|we) |i(?:'d like| want) (?:you )?to |let['’]?s )?"
    r"(?:"
    r"(?:create|set up|bootstrap|reset|restore|change|tweak|update|edit|personalize|customize|adjust|define)"
    r" (?:my |our |the |your |this )?(?:ai(?:'s| partner)? |chat(?:bot)? )?"
    r"(?:personality|identity|soul(?:\.md)?|communication (?:style|preferences)|tone|humou?r|sarcasm|voice)\b"
    r"|(?:personalize|customize|bootstrap|set up) (?:my |this |the )?(?:ai(?: partner)?|assistant|chatbot|agent)\b"
    r"|i(?: want| would like|'d like| prefer) (?:your|my ai's) (?:personality|tone|voice) to be\b"
    r"|(?:give you|set up) (?:a |your )?(?:new )?personality\b"
    r"|(?:start|do|walk me through) (?:personality |soul )?onboarding\b"
    r"|(?:i(?:'d)? (?:prefer|want|like)|be) (?:a |my )?(?:technical collaborator|brainstorming partner|conversational companion)\b"
    r"|(?:you(?:'re| are) (?:a (?:bit|little) )?too (?:sarcastic|formal|blunt|verbose)"
    r"|i (?:don't like|dislike) (?:jokes|sarcasm|emojis))\b"
    r"|(?:make (?:your|our) (?:conversations|chats|replies|tone)|make you) (?:a (?:bit|little) )?(?:more|less)\b"
    r"|(?:don't|do not|stop|never) (?:be |being |use |using )?(?:sarcasm|sarcastic|jokes|emojis)\b"
    r"|(?:change|customize) (?:the way|how) (?:you|we) (?:talk|speak|chat|respond)\b"
    r"|(?:call yourself|your name (?:is|should be)|be my|act as my)\s+"
    r"|(?:be|sound|become) (?:a (?:little|bit) |much )?(?:(?:more|less) )?"
    r"(?:sarcastic|curious|concise|brief|formal|casual|direct|blunt|gentle|playful|witty|professional|serious|detailed|skeptical|funny)\b"
    r"|(?:use|try|(?:dial|tone) (?:up|down)|drop|skip|avoid|no|more|less) (?:a |the |more |less |dry |fewer )?"
    r"(?:humou?r|sarcasm|jokes?|wit|emojis?)\b"
    r"|(?:keep|make) (?:your |our )?(?:answers|responses|replies) (?:short|brief|concise|detailed)\b"
    r"|(?:always |usually )?(?:speak|reply|respond) (?:to me )?in [\w -]{2,28}[.! ]*$"
    r"|i(?:'d)? (?:prefer|like|want) (?:your |you to |a |more |less |short(?:er)? |concise |direct |dry |no )*"
    r"(?:humou?r|wit|sarcasm|answers|replies|responses|tone)\b"
    r")", re.I,
)
_TEMPORARY = re.compile(r"\b(?:for (?:this|one) (?:answer|reply|turn|message)|just this once|in this (?:answer|reply)|(?:of|in|for) (?:this|that|the) (?:email|paragraph|document|text|story|draft)|in (?:json|bullet points|a table))\b", re.I)


def wants_bootstrap(text: str) -> bool:
    text = text.replace("’", "'")
    return bool(_REQUEST.match(text) and not _TEMPORARY.search(text))
