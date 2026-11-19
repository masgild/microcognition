import asyncio
import hashlib
import json
import re
import time
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import Field

from backend.goals.assistance import review
from backend.goals.models import Command, Discussion, Edit, Input
from backend.goals.reminders import BotFailure, disconnect, issue_link
from backend.goals.storage import fingerprint, linked, log, preferences, snapshot, transaction
from backend.goals.tools import invoke
from backend.models.runtime import InferenceStopped, ROOT

router = APIRouter(prefix="/api/goals")
PRESETS = json.loads((ROOT / "configs/goal_presets.json").read_text())


def principal(authorization: Annotated[str | None, Header()] = None):
    match = re.fullmatch(r"Bearer ([0-9a-f]{64})", authorization or "")
    if not match:
        raise HTTPException(401, "A workspace credential is required.")
    return hashlib.sha256(match[1].encode()).hexdigest()


Owner = Annotated[str, Depends(principal)]


@router.get("")
def workspace(request: Request, owner: Owner):
    state = request.app.state
    with transaction(state.memory) as db:
        return {
            "history": state.memory.read("goal-discussion:" + owner).dialogue_history(),
            "items": snapshot(db, owner),
            "presets": PRESETS,
            "preferences": preferences(db, owner),
            "proposals": [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT changes FROM goal_proposals WHERE owner=? ORDER BY rowid DESC", (owner,)
                )
            ],
            "deliveries": [
                dict(r)
                for r in db.execute(
                    """SELECT id,day,channel,status,message FROM goal_deliveries
                WHERE owner=? ORDER BY rowid DESC LIMIT 30""",
                    (owner,),
                )
            ],
            "telegram": {"available": bool(state.goal_bot), "connected": linked(db, owner)},
        }


@router.post("/commands")
def command(body: Command, request: Request, owner: Owner):
    memory = request.app.state.memory
    signature = fingerprint(body)
    key = str(body.request_id)
    try:
        with transaction(memory, write=True) as db:
            prior = db.execute(
                "SELECT * FROM goal_ledger WHERE owner=? AND request_id=?", (owner, key)
            ).fetchone()
            if prior:
                if prior["fingerprint"] == signature and prior["status"] == "completed":
                    return {"id": prior["artifact"]}
                raise ValueError("This request identifier has already been used.")
            result = invoke(
                db,
                owner,
                Edit(**body.model_dump(exclude={"request_id", "confirmed"})),
                time.time(),
                write=True,
            )
            log(
                db,
                owner,
                key,
                body.operation,
                "completed",
                artifact=result["id"],
                objective=body.values.get("title") or body.operation,
                fingerprint=signature,
            )
            return result
    except ValueError as exc:
        with transaction(memory, write=True) as db:
            log(db, owner, uuid4(), body.operation, "failed", artifact=key)
        raise HTTPException(409, str(exc)) from exc


@router.post("/query")
def query(body: Edit, request: Request, owner: Owner):
    try:
        with transaction(request.app.state.memory) as db:
            return invoke(db, owner, body, time.time())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class Preferences(Input):
    preferences: str = Field(max_length=600)


@router.post("/preferences")
def save_preferences(body: Preferences, request: Request, owner: Owner):
    with transaction(request.app.state.memory, write=True) as db:
        db.execute("INSERT OR REPLACE INTO goal_preferences VALUES(?,?)", (owner, body.preferences))
        log(db, owner, uuid4(), "save_preferences", "completed")
    return {"saved": True}


@router.post("/discuss")
async def discuss(body: Discussion, request: Request, owner: Owner):
    state = request.app.state
    operation_id = str(uuid4())
    with transaction(state.memory, write=True) as db:
        log(db, owner, operation_id, "discuss", "active", objective=body.text)
    try:
        async with state.lock:
            return await asyncio.to_thread(state.controller.discuss_goals, owner, body, operation_id)
    except (ValueError, InferenceStopped) as exc:
        with transaction(state.memory, write=True) as db:
            partial = getattr(exc, "partial", None) or {}
            usage = {k: partial[k] for k in ("prompt_tokens", "token_count", "inference_ms") if k in partial}
            db.execute(
                "UPDATE goal_ledger SET status='failed',usage=? WHERE owner=? AND request_id=?",
                (json.dumps({"calls": int(isinstance(exc, InferenceStopped)), **usage}), owner, operation_id),
            )
        raise HTTPException(422, str(exc)) from exc


class Decision(Input):
    decision: Literal["approve", "dismiss"]


@router.post("/proposals/{key}")
def decide(key: UUID, body: Decision, request: Request, owner: Owner):
    key = str(key)
    with transaction(request.app.state.memory, write=True) as db:
        row = db.execute("SELECT changes FROM goal_proposals WHERE owner=? AND id=?", (owner, key)).fetchone()
        status = "completed" if body.decision == "approve" else "dismissed"
        if not row:
            prior = db.execute(
                "SELECT status,artifact FROM goal_ledger WHERE owner=? AND request_id=?", (owner, key)
            ).fetchone()
            if prior and prior["status"] == status:
                return {"id": prior["artifact"]}
            raise HTTPException(409, "This proposal is no longer pending.")
        edit = Edit.model_validate(json.loads(row[0])["edit"])
        artifact = None
        if body.decision == "approve":
            items = snapshot(db, owner)
            if review(edit, items, [i["title"] for i in items]) is None:
                raise HTTPException(409, "A matching item already exists. Dismiss this suggestion.")
            try:
                artifact = invoke(db, owner, edit, time.time(), write=True)["id"]
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
        db.execute("DELETE FROM goal_proposals WHERE owner=? AND id=?", (owner, key))
        db.execute(
            "UPDATE goal_ledger SET status=?,artifact=?,at=? WHERE owner=? AND request_id=?",
            (status, artifact, time.time(), owner, key),
        )
        return {"id": artifact}


@router.post("/telegram/link")
def connect_telegram(request: Request, owner: Owner):
    try:
        return {"url": issue_link(request.app.state.memory, owner, request.app.state.goal_bot, time.time())}
    except (BotFailure, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.delete("/telegram")
def disconnect_telegram(request: Request, owner: Owner):
    disconnect(request.app.state.memory, owner)
    return {"connected": False}
