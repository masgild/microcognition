"""Run with the local checkpoints. Prints candidate replies for conversational review."""

import argparse
import resource
import tempfile
from pathlib import Path
from uuid import uuid4

from backend.components.orchestrator import Orchestrator
from backend.memory import Memory
from backend.models.runtime import Runtime
from backend.schemas.messages import Conversation, Request, Settings


def resource_sample(controller):
    """Identical isolated turns can also be run against the pre-SOUL checkout."""
    for text in ("Hello!", "My model keeps repeating itself."):
        request = Request(conversation_id=uuid4(), text=text, mode="chat",
                          settings=Settings(cpu_threads=4, generator_max_tokens=64))
        result = controller.run(request, Conversation())
        assert result["counts"] == dict(interpretations=1, evaluations=0, generations=1, controller_calls=0)
        metrics = result["chat_workflow"]["ledger_snapshot"]["metrics"]
        print(text, metrics, "peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


def conversation_sample(controller, memory):
    cid = uuid4()

    def turn(text, mode="chat"):
        request = Request(conversation_id=cid, text=text, mode=mode, settings=Settings(cpu_threads=4))
        result = controller.run(request, memory.read(cid))
        print(f"\n{text}\n{result['response']}", flush=True)
        assert result["status"] == "accepted", result["status"]
        memory.commit_turn(cid, result)
        if mode == "chat":
            assert not result["counts"]["controller_calls"]
        return result

    identity = turn("What are you?")
    assert "cat" in identity["response"].lower() or "feline" in identity["response"].lower()
    turn("Quiet Sunday here. I've been tinkering with a tiny language model.")
    turn("My model repeats whole paragraphs. What would you check first?")
    turn("I think cranking the temperature all the way up will fix everything. Push back if that's silly.")
    turn("Brainstorm three unusual ways to turn an old coffee grinder into art.")
    turn("On a separate note, I've been feeling overwhelmed and lonely lately.")
    recall = turn("Back to the tiny language model. What were we trying to fix?")
    assert any(stem in recall["response"].casefold() for stem in ("repeat", "repet", "loop", "paragraph")), recall["response"]
    assert memory.read(cid).chat_compacted_count > 0
    assert memory.get_chat_knowledge(cid)["turn_count"] == 7
    draft = turn("Change your personality: call yourself Piper, be concise and reply in French.")
    assert draft["chat_workflow"]["operation"] == "proposed"
    turn("Approve")
    assert "Reply in French" in memory.soul_profile(str(cid)).document
    identity = turn("Quel animal es-tu et comment t’appelles-tu ?")["response"].casefold()
    assert "piper" in identity and ("chat" in identity or "félin" in identity), identity
    turn("Write a professional email inviting Jo to lunch on Tuesday.", "email")
    turn("Why is the sky blue?", "analyze")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        rt = Runtime(4)
        mem = Memory(Path(tmp) / "bench.sqlite")
        orch = Orchestrator(rt, memory=mem)
        try:
            resource_sample(orch)
            if not args.resources_only:
                conversation_sample(orch, mem)
        finally:
            orch.close()
            rt.llm.close()
