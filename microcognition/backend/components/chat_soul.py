"""Small, always-available chat profile and bootstrap routing metadata."""

import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field


@lru_cache(maxsize=1)
def default_soul() -> str:
    return (Path(__file__).resolve().parents[2] / "configs/SOUL.md").read_text().strip()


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
        return match["request"] if match else text


def asks_assistant_name(text: str) -> bool:
    return bool(re.fullmatch(
        r"\s*(?:what(?:['’]s| is) your name|what (?:are you called|should I call you)"
        r"|(?:please )?tell me your name)\s*[?!.]*\s*", text, re.I,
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
