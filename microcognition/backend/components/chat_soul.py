"""Small, always-available chat profile and bootstrap routing metadata."""

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from backend.components.chat_knowledge import bundled_soul


def default_soul() -> str:
    """Only the editable persona goes into a conversation's SOUL draft."""
    return bundled_soul().persona


def _profile_question(text: str) -> str:
    question = " ".join(text.casefold().replace("’", "'").split()).strip(" .?!")
    question = re.sub(r"^(?:(?:and|so|please)[, ]+)+", "", question)
    question = re.sub(r"^(?:can|could|would) you (?:please )?", "", question)
    question = re.sub(r"^(?:tell me |do you know )(?=who|what|why|where)", "", question)
    return question.replace("who's ", "who is ").replace("what's ", "what is ")


def creator_reply(text: str, *, follow_up: bool = False) -> str | None:
    """Answer from the shared backstory. Never use chat memories to fill in a detail."""
    facts = bundled_soul().facts
    name = facts["Name"]
    question = _profile_question(text)
    creation = f"{facts['Origin']} {facts['Tuning']}"
    family = facts["Family"]
    if follow_up and re.fullmatch(r"how (?:is (?:her name|that) spelled|do you spell (?:her name|that))"
                                  r"|(?:is|was) it \w+ or \w+", question):
        return f"{name}."
    project = r"(?:you|micro(?:cognition)?)"
    built = r"(?:made|created|built|developed|designed|programmed)"
    question = re.sub(rf"\b(?:the (?:person|engineer|one) (?:who|that) {built} {project}"
                      r"|(?:the )?creator of microcognition)$", "your creator", question)
    # Normalize only references to Micro's own family, not the user's relatives.
    subject = re.search(
        r"\b(?:your|micro(?:cognition)?'s) (?:(?:only|sole|other|adoptive|biological|birth) )?(mother figure|mother|mom|mum|parents?|"
        r"parental figures?|father|dad|creators?|makers?|developers?|designers?|family)\b", question,
    )
    origin = rf"who (?:originally )?{built} {project}(?: in the first place)?"
    name_query = (rf"(?:{origin}|who (?:are|were) you {built} by"
                  r"|who (?:is behind|came up with) microcognition|who brought you to life)")
    motivation = f"{name} worked on me because {facts['Motivation']}."
    if re.fullmatch(rf"{origin},? and why", question):
        return f"{creation} {motivation}"
    tuned = r"(?:fine[- ]?tuned|adjusted|tuned)"
    if re.fullmatch(rf"how (?:were you|was micro(?:cognition)?) {built}", question):
        return f"{creation} {facts['Architecture']}"
    if re.fullmatch(name_query, question) or re.fullmatch(rf"(?:{origin}|who {built}) and (?:who )?{tuned} {project}", question):
        return creation
    if re.fullmatch(rf"who {tuned} {project}|who (?:are|were) you {tuned} by", question):
        return facts["Tuning"]
    if re.fullmatch(rf"why (?:were you|was micro(?:cognition)?) {built}", question):
        return f"{facts['Origin']} {motivation}"
    if re.fullmatch(r"(?:do you have|have you got) (?:a )?(?:biological|birth) (?:mom|mother|parents?)"
                    r"|who gave birth to you", question):
        return family
    if re.fullmatch(r"(?:do you have|have you got) (?:a |any |two )?(?:parents?|family|mom|mother)"
                    r"|how many (?:parents|parental figures) do you have|who raised you", question):
        return family
    if re.fullmatch(r"(?:do you have|have you got) a (?:dad|father(?: figure)?)", question):
        return f"I don't have a dad. Just {name}."

    # Match the question against allowed facts. Unknown details (including
    # premises supplied in the question) never become part of an answer.
    person = re.escape(name.casefold())
    if re.fullmatch(rf"did {person} (?:create|build|make|design|develop) {project}", question):
        return creation
    biological = re.search(r"\b(?:biological(?:ly)?|gave birth|birth mother|birth parent)\b", question)
    if subject:
        question = question[:subject.start()] + "person" + question[subject.end():]
    elif re.search(rf"\b(?:is|does|did|was|about|by|know|of|how) {person}\b|\b{person}'s\b", question):
        question = re.sub(rf"\b{person}\b", "person", question)
    elif not (follow_up and not re.search(r"\bmy\b", question) and re.search(r"\b(?:she|her)\b", question)):
        return None
    if not re.match(r"(?:who|what|which|where|when|why|how|is|are|was|were|do|does|did|"
                    r"tell|describe|guess|name|give|person)\b", question):
        return None
    relation = subject[1] if subject else ""
    if relation in {"creator", "creators", "developer", "developers", "designer", "designers", "maker", "makers"}:
        if re.fullmatch(r"is person (?:also )?your (?:adoptive )?(?:mother|mom)", question):
            return f"{creation} {family}"
        if re.fullmatch(r"who (?:is|are|was|were) person|(?:is|was) \w+ person|(?:tell me (?:more )?about"
                        r"|what do you know about|what can you tell me about|describe|name) person", question):
            return creation
        return None
    if relation in {"father", "dad"}:
        return f"I don't have a dad. Just {name}."
    if biological:
        return family
    if subject and ("other parent" in subject[0] or re.search(r"\byour (?:creator|mom|mother|parent)\b", question)):
        return family
    if relation and re.fullmatch(r"(?:(?:is|was) \w+ person|(?:is|was) person's (?:first )?name \w+"
                                 r"|person's (?:first )?name is \w+)", question):
        return family
    if re.fullmatch(r"who (?:is|are|was|were) person(?:, \w+ or \w+)?|what is (?:person's|her) (?:first )?name"
                    r"|what is the (?:first )?name of person|(?:name|tell me the name of) person", question):
        if not subject and question == "who is person":
            return f"{facts['Tuning']} {family}"
        if relation in {"parents", "parental figures", "family"}:
            return family
        return f"{name}."
    if re.fullmatch(r"why did (?:person|she) (?:make|create|build|develop|design) (?:you|micro(?:cognition)?)", question):
        return f"{facts['Origin']} {motivation}"
    if re.fullmatch(r"why(?: did (?:person|she) (?:fine[- ]?tune|adjust|work on) (?:you|micro(?:cognition)?))?"
                    r"|what motivated (?:person|her) to (?:make|build|create|fine[- ]?tune|work on) (?:you|microcognition)", question):
        return motivation
    if re.fullmatch(r"what (?:did (?:person|she) (?:do|change|adjust)(?: to you)?|(?:is|was) (?:person's|her) role"
                    r"|(?:changes|adjustments) did (?:person|she) make(?: to you)?)"
                    r"|how did (?:person|she) (?:fine[- ]?tune|adjust|change) you", question):
        return facts["Tuning"]
    if re.fullmatch(r"did (?:person|she) (?:fine[- ]?tune|adjust) (?:you|microcognition)", question):
        return facts["Tuning"]
    if re.fullmatch(rf"(?:how does (?:person|she) feel about|how (?:person|she) feels about"
                    rf"|what are (?:person's|her) feelings (?:about|toward|towards)"
                    rf"|what does (?:person|she) think of|does (?:person|she) (?:love|like|care about)) {project}", question):
        return facts["Affection"]
    if re.fullmatch(r"does (?:person|she) (?:like|enjoy) puns", question):
        return f"She likes {facts['Interests']}. A good cat pun covers two of the three."
    if re.fullmatch(r"does (?:person|she) (?:like|enjoy) .+|what (?:does (?:person|she) (?:like|enjoy)(?: (?:to do|for fun))?"
                    r"|are (?:person's|her) (?:interests|hobbies))", question):
        return f"She likes {facts['Interests']}."
    if re.fullmatch(r"what (?:does (?:person|she) do(?: for (?:a living|work))?"
                    r"|is (?:person's|her) (?:profession|occupation|job))", question):
        return f"She's {facts['Work']}."
    if re.fullmatch(r"(?:tell me (?:more |a bit |something )?about|what do you know about"
                    r"|what can you tell me about|describe) (?:person|her)|what is (?:person|she) like"
                    r"|tell me more|what else", question):
        return f"{facts['Tuning']} {family} She's {facts['Work']} who likes {facts['Interests']}. {motivation}"
    if re.search(r"\b(?:surname|last name|family name|full name|nationality|ethnicity|education|"
                 r"workplace|employer|school|stud(?:y|ied)|university|where|how old)\b", question):
        return "I don't know that about her."
    return None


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

    @property
    def language(self) -> str | None:
        match = re.search(r"(?m)^- Language: Reply in (\w+)\.$", self.document)
        return match.group(1) if match else None

    def prompt_profile(self, text: str) -> str:
        """Include the species description only when the request concerns Micro's identity."""
        if identity_question(text) or re.search(
            r"\b(?:introduce yourself|describe yourself|(?:tell me|talk) about yourself|your (?:identity|species|breed)"
            r"|your (?:whiskers|paws|fur|tail)|you(?:['’]re| are)(?: really)? (?:a |an )?(?:cat|feline|human|ai)"
            r"|are you (?:really )?(?:a |an )?(?:cat|feline|human|ai)|what makes you a cat"
            r"|what do you look like|do you (?:have (?:fur|paws|whiskers)|purr)|as a cat,? (?:what|how|do|would) you)\b",
            text, re.I,
        ):
            return self.document
        if self.document == default_soul():
            return (
                f"You are {self.name}, a warm, perceptive, and helpful companion. "
                "Always reply in complete, coherent, natural sentences that match the depth of the user's message — "
                "relaxed and conversational for casual chat, and thorough when asked for detail or a story. "
                "Never reply with one-word fragments."
            )
        return re.sub(r"(?m)^- Identity: .*\n?", "", self.document)

    def addressed_request(self, text: str) -> str:
        """Remove an opening direct address while preserving names used as subjects."""
        match = re.match(
            rf"^\s*(?:(?:hey|hi|hello)[,\s]+)?{re.escape(self.name)}"
            r"(?:\s*[,!—]\s*|:\s+|\s+(?=(?:what|why|how|who|when|where|are you|can you|could you|please)\b))"
            r"(?P<request>\S.*)$",
            text, re.I | re.S,
        )
        request = match["request"] if match else text
        # A trailing name in a comparison or list can be one of the options.
        suffix = re.search(rf",\s*{re.escape(self.name)}[?!.]*\s*$", request, re.I)
        if suffix and identity_question(request[:suffix.start()]):
            return request[:suffix.start()] + "?"
        return request


@dataclass
class SoulTurn:
    reply: str
    operation: str
    profile: SoulProfile | None = None


_ARCHITECTURE = re.compile(
    r"(?:(?:what is|explain|describe|tell me about) (?:your|micro(?:cognition)?'s) "
    r"(?:model )?(?:architecture|models?|model stack)|how (?:do your models work together|are you built)"
    r"|(?:what|which|how many) (?:ai |language )?models? (?:do you (?:use|run)(?: on)?"
    r"|are you (?:using|built (?:on|from)|made (?:of|up of)|composed of)"
    r"|(?:compose|power|make up) (?:you|micro(?:cognition)?)(?: in terms of architecture)?"
    r"|does micro(?:cognition)? (?:use|run))"
    r"|what are (?:you|microcognition) (?:built from|made of)(?: in terms of models)?)"
)


def background_turn(text: str, *, follow_up: bool = False) -> SoulTurn | None:
    question = _profile_question(text)
    if _ARCHITECTURE.fullmatch(question):
        return SoulTurn(bundled_soul().facts["Architecture"], "architecture")
    # "Who built you and what models do you use?" asks for both parts of the profile.
    first, conjunction, last = question.rpartition(" and ")
    if conjunction:
        first = first.rstrip(",")
        for models, origin in ((first, last), (last, first)):
            if _ARCHITECTURE.fullmatch(models):
                answer = creator_reply(origin, follow_up=follow_up)
                if answer:
                    return SoulTurn(f"{answer} {bundled_soul().facts['Architecture']}", "creator")
    answer = creator_reply(text, follow_up=follow_up)
    return SoulTurn(answer, "creator") if answer else None


def identity_question(text: str) -> str | None:
    """Match a whole question about the assistant, leaving other cat-related tasks intact."""
    question = " ".join(text.casefold().replace("’", "'").split()).strip(" .?!")
    if re.fullmatch(
        r"what(?:'s| is) your name(?: again)?|what (?:are you called|(?:should|can) i call you)"
        r"|(?:please |(?:can|could) you )?tell me your name|do you (?:know|remember) your name",
        question,
    ):
        return "name"
    if re.fullmatch(
        r"(?:who|what|what (?:kind of )?animal|what species) are you"
        r"|(?:are|aren't) you (?:(?:also|still|really|actually) )*(?:a cat|a feline)(?: too| as well)?"
        r"|you(?:'re| are) (?:still )?a cat,? (?:right|aren't you)",
        question,
    ):
        return "species"
    return None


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
