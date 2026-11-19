"""Structured workspace knowledge and a compact operation ledger in Memory's database."""

import hashlib
import json
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

from backend.goals.models import Edit, MODELS, Reminder


SCHEMA = """
CREATE TABLE IF NOT EXISTS goal_items (
 owner TEXT NOT NULL, id TEXT NOT NULL, kind TEXT NOT NULL, revision INTEGER NOT NULL,
 payload TEXT NOT NULL, next_due REAL, PRIMARY KEY(owner,id));
CREATE INDEX IF NOT EXISTS goal_due ON goal_items(next_due) WHERE next_due IS NOT NULL;
CREATE TABLE IF NOT EXISTS habit_history (
 owner TEXT NOT NULL, id TEXT NOT NULL, day TEXT NOT NULL, PRIMARY KEY(owner,id,day));
CREATE TABLE IF NOT EXISTS goal_ledger (
 owner TEXT NOT NULL, request_id TEXT NOT NULL, fingerprint TEXT, operation TEXT NOT NULL,
 status TEXT NOT NULL, artifact TEXT, objective TEXT, usage TEXT, at REAL NOT NULL,
 PRIMARY KEY(owner,request_id));
CREATE TABLE IF NOT EXISTS goal_proposals (
 owner TEXT NOT NULL, id TEXT NOT NULL, changes TEXT NOT NULL, PRIMARY KEY(owner,id));
CREATE TABLE IF NOT EXISTS goal_preferences (owner TEXT PRIMARY KEY, preferences TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS goal_links (
 owner TEXT PRIMARY KEY, token_hash TEXT UNIQUE, expires REAL, chat_id INTEGER UNIQUE);
CREATE TABLE IF NOT EXISTS goal_deliveries (
 owner TEXT NOT NULL, id TEXT NOT NULL, day TEXT NOT NULL, status TEXT NOT NULL,
 channel TEXT NOT NULL, message TEXT NOT NULL, attempts INTEGER NOT NULL, retry_at REAL,
 revision INTEGER NOT NULL, PRIMARY KEY(owner,id,day));
CREATE INDEX IF NOT EXISTS goal_retries ON goal_deliveries(retry_at) WHERE retry_at IS NOT NULL;
CREATE TABLE IF NOT EXISTS goal_bot_cursor (bot TEXT PRIMARY KEY, offset INTEGER NOT NULL);
"""


@contextmanager
def transaction(memory, *, write=False):
    with closing(memory.connect()) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield db


def snapshot(db, owner):
    items = [
        dict(json.loads(r["payload"]), id=r["id"], kind=r["kind"], revision=r["revision"])
        for r in db.execute("SELECT * FROM goal_items WHERE owner=? ORDER BY rowid", (owner,))
    ]
    history = {}
    for row in db.execute("SELECT id,day FROM habit_history WHERE owner=? ORDER BY day", (owner,)):
        history.setdefault(row["id"], []).append(row["day"])
    counts = {}
    for task in items:
        if task.get("goal_id"):
            count = counts.setdefault(task["goal_id"], [0, 0])
            count[0] += task["completed"]
            count[1] += 1
    for item in items:
        if item["kind"] == "habit":
            item["history"] = history.get(item["id"], [])
        if item["kind"] == "goal":
            item["tasks_done"], item["tasks_total"] = counts.get(item["id"], (0, 0))
    return items


def item_row(db, owner, item_id, kind=None):
    row = db.execute("SELECT * FROM goal_items WHERE owner=? AND id=?", (owner, str(item_id))).fetchone()
    if not row or (kind and row["kind"] != kind):
        raise ValueError("This item is no longer available.")
    return row


def check_links(db, owner, item_id, data):
    for field, kind in (("goal_id", "goal"), ("item_id", None), ("depends_on", "task")):
        target = data.get(field)
        if not target:
            continue
        row = item_row(db, owner, target, kind)
        if row["kind"] == "reminder":
            raise ValueError("Choose a goal, habit or task for the reminder.")
        if field == "depends_on":
            seen = {item_id}
            while target:
                if target in seen:
                    raise ValueError("Task dependencies cannot form a cycle.")
                seen.add(target)
                target = json.loads(item_row(db, owner, target, "task")["payload"])["depends_on"]


def apply_edit(db, owner, edit: Edit, now):
    action, kind = edit.operation.split("_", 1)
    model = MODELS[kind]
    item_id = str(edit.id or uuid4())
    old = {}
    if action != "create":
        row = item_row(db, owner, item_id, kind)
        if edit.revision != row["revision"]:
            raise ValueError("This item changed. Refresh it before trying again.")
        old = json.loads(row["payload"])
    elif edit.id or edit.revision:
        raise ValueError("New items cannot specify an existing revision or ID.")
    if action in ("delete", "complete") and edit.values:
        raise ValueError("Unexpected changes for this operation.")
    if action == "delete":
        references = db.execute(
            """SELECT 1 FROM goal_items WHERE owner=? AND
            (json_extract(payload,'$.depends_on')=? OR json_extract(payload,'$.goal_id')=?
             OR json_extract(payload,'$.item_id')=?) LIMIT 1""",
            (owner, item_id, item_id, item_id),
        )
        if references.fetchone():
            raise ValueError("Unlink associated tasks or reminders before deleting this item.")
        db.execute("DELETE FROM goal_items WHERE owner=? AND id=?", (owner, item_id))
        db.execute("DELETE FROM habit_history WHERE owner=? AND id=?", (owner, item_id))
    elif action == "complete" and kind == "habit":
        day = datetime.fromtimestamp(now, ZoneInfo(old["timezone"])).date().isoformat()
        db.execute("INSERT OR IGNORE INTO habit_history VALUES(?,?,?)", (owner, item_id, day))
    else:
        patch = {"completed": True} if action == "complete" else edit.values
        obj = model.model_validate({**old, **patch})
        data = obj.model_dump(mode="json")
        check_links(db, owner, item_id, data)
        due = None
        if isinstance(obj, Reminder):
            if obj.enabled and obj.channel == "telegram" and not linked(db, owner):
                raise ValueError("Connect Telegram before enabling this reminder.")
            due = obj.next_due(now)
        db.execute(
            """INSERT INTO goal_items VALUES(?,?,?,?,?,?) ON CONFLICT(owner,id)
            DO UPDATE SET revision=excluded.revision,payload=excluded.payload,next_due=excluded.next_due""",
            (owner, item_id, kind, (edit.revision or 0) + 1, obj.model_dump_json(), due),
        )
    if kind == "reminder" and action in ("delete", "update"):
        db.execute(
            """UPDATE goal_deliveries SET status='cancelled',retry_at=NULL
            WHERE owner=? AND id=? AND status IN ('queued','retry')""",
            (owner, item_id),
        )
    return item_id


def linked(db, owner):
    return bool(
        db.execute("SELECT 1 FROM goal_links WHERE owner=? AND chat_id IS NOT NULL", (owner,)).fetchone()
    )


def preferences(db, owner):
    row = db.execute("SELECT preferences FROM goal_preferences WHERE owner=?", (owner,)).fetchone()
    return row[0] if row else ""


def log(db, owner, key, operation, status, *, artifact=None, objective=None, usage=None, fingerprint=None):
    db.execute(
        "INSERT INTO goal_ledger VALUES(?,?,?,?,?,?,?,?,?)",
        (
            owner,
            str(key),
            fingerprint,
            operation,
            status,
            artifact,
            objective,
            json.dumps(usage or {"calls": 0}),
            time.time(),
        ),
    )


def fingerprint(edit):
    raw = json.dumps(edit.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()
