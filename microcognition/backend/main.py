import asyncio
import os
import threading
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request as HttpRequest
from fastapi.middleware.cors import CORSMiddleware

from backend.components.orchestrator import DEFAULTS, POLICIES, Orchestrator
from backend.components.tool_registry import TOOL_REGISTRY
from backend.memory import Memory
from backend.schemas.messages import Request, Settings

app = FastAPI()
origins = [s for s in os.getenv("MICROCOGNITION_ORIGINS", "").split(",") if s]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/api/status")
def status():
    return {
        **app.state.controller.runtime.metadata(),
        "defaults": Settings(**DEFAULTS).model_dump(),
        "policies": POLICIES,
    }


@app.get("/api/conversations/{key}")
def read(key: UUID):
    return app.state.memory.read(key)


@app.delete("/api/conversations/{key}")
async def clear(key: UUID):
    async with app.state.lock:
        app.state.memory.clear(key)
    return {"cleared": True}


@app.get("/api/tools")
def list_tools():
    return {"tools": TOOL_REGISTRY.list_tools()}


@app.get("/api/chat/knowledge/{conversation_id}")
def get_chat_knowledge(conversation_id: UUID):
    return {"knowledge": app.state.memory.get_chat_knowledge(conversation_id)}


@app.get("/api/chat/ledger/{conversation_id}")
def get_chat_ledger(conversation_id: UUID):
    return {"ledger": app.state.memory.get_chat_ledger(conversation_id)}


@app.post("/api/turn")
async def turn(body: Request, request: HttpRequest):
    async with app.state.lock:
        stop = threading.Event()
        prior = app.state.memory.read(body.conversation_id)
        job = asyncio.create_task(
            asyncio.to_thread(app.state.controller.run, body, prior, "full", stop)
        )
        try:
            while not job.done():
                if await request.is_disconnected():
                    stop.set()
                await asyncio.wait({job}, timeout=0.1)
            result = await job
            app.state.memory.commit_turn(body.conversation_id, result, cancelled=stop.is_set())
            return result
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        finally:
            stop.set()
            if not job.done():
                await asyncio.shield(job)
