"""Single-backend reminder worker. SQLite owns schedules, delivery claims and retry state."""

import hashlib
import json
import logging
import os
import re
import secrets
import socket
import sqlite3
import threading
import time
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4
from zoneinfo import ZoneInfo

from backend.goals.models import Reminder
from backend.goals.storage import linked, log, transaction

logger = logging.getLogger(__name__)


class BotFailure(Exception):
    def __init__(self, status=None, retry_after=None, *, not_sent=False):
        super().__init__("Telegram is unavailable.")
        self.status = status
        self.retry_after = retry_after
        self.not_sent = not_sent


class Telegram:
    def __init__(self, token):
        self.token = token
        self.identity = hashlib.sha256(token.encode()).hexdigest()

    def call(self, method, **params):
        req = Request(
            f"https://api.telegram.org/bot{self.token}/{method}",
            data=json.dumps(params).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=4) as response:
                body = json.load(response)
        except HTTPError as exc:
            try:
                body = json.load(exc)
            except (ValueError, OSError):
                body = {}
            raise BotFailure(exc.code, body.get("parameters", {}).get("retry_after")) from None
        except URLError as exc:
            raise BotFailure(
                not_sent=isinstance(exc.reason, (ConnectionRefusedError, socket.gaierror))
            ) from None
        except (OSError, ValueError):
            raise BotFailure() from None
        if not body.get("ok"):
            raise BotFailure(body.get("error_code"), body.get("parameters", {}).get("retry_after"))
        return body["result"]


def configured_bot():
    token = os.environ.get("MICROCOGNITION_TELEGRAM_BOT_TOKEN")
    return Telegram(token) if token else None


def issue_link(memory, owner, bot, now):
    if not bot:
        raise ValueError("Configure MICROCOGNITION_TELEGRAM_BOT_TOKEN on the backend to connect Telegram.")
    username = bot.call("getMe")["username"]
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode()).hexdigest()
    with transaction(memory, write=True) as db:
        if linked(db, owner):
            raise ValueError("Telegram is already connected.")
        db.execute(
            """INSERT INTO goal_links(owner,token_hash,expires) VALUES(?,?,?)
            ON CONFLICT(owner) DO UPDATE SET token_hash=excluded.token_hash,expires=excluded.expires""",
            (owner, digest, now + 600),
        )
    return f"https://t.me/{username}?start={token}"


def disconnect(memory, owner):
    with transaction(memory, write=True) as db:
        db.execute("DELETE FROM goal_links WHERE owner=?", (owner,))
        db.execute(
            """UPDATE goal_items SET payload=json_set(payload,'$.enabled',json('false')),
            revision=revision+1,next_due=NULL WHERE owner=? AND kind='reminder'
            AND json_extract(payload,'$.channel')='telegram'""",
            (owner,),
        )
        db.execute(
            """UPDATE goal_deliveries SET status='cancelled', retry_at=NULL
            WHERE owner=? AND channel='telegram' AND status IN ('queued','retry')""",
            (owner,),
        )
        log(db, owner, uuid4(), "disconnect_telegram", "completed")


def poll_links(memory, bot, now):
    with transaction(memory) as db:
        if not db.execute("SELECT 1 FROM goal_links WHERE expires>? LIMIT 1", (now,)).fetchone():
            return
        row = db.execute("SELECT offset FROM goal_bot_cursor WHERE bot=?", (bot.identity,)).fetchone()
    updates = bot.call("getUpdates", offset=row[0] if row else 0, allowed_updates=["message"], timeout=0)
    with transaction(memory, write=True) as db:
        for update in updates:
            message = update.get("message", {})
            chat = message.get("chat", {})
            match = re.fullmatch(r"/start ([A-Za-z0-9_-]{43})", message.get("text", ""))
            if (
                match
                and chat.get("type") == "private"
                and chat.get("id") == message.get("from", {}).get("id")
            ):
                digest = hashlib.sha256(match[1].encode()).hexdigest()
                db.execute(
                    """UPDATE OR IGNORE goal_links SET chat_id=?,token_hash=NULL,expires=NULL
                    WHERE token_hash=? AND expires>? AND chat_id IS NULL""",
                    (chat["id"], digest, now),
                )
            db.execute(
                """INSERT INTO goal_bot_cursor VALUES(?,?) ON CONFLICT(bot) DO UPDATE
                SET offset=max(offset,excluded.offset)""",
                (bot.identity, update["update_id"] + 1),
            )


def enqueue(memory, now):
    with transaction(memory, write=True) as db:
        due = db.execute(
            """SELECT * FROM goal_items WHERE next_due<=?
            ORDER BY next_due LIMIT 64""",
            (now,),
        ).fetchall()
        for row in due:
            reminder = Reminder.model_validate_json(row["payload"])
            occurrences = [row["next_due"]]
            # After a multi-day outage the stored cursor may precede a newer occurrence
            # which is still inside the catch-up window.
            if now - row["next_due"] >= 3600:
                recent = reminder.next_due(now - 3600)
                if recent is not None and recent <= now and recent > row["next_due"]:
                    occurrences.append(recent)
            for due_at in occurrences:
                local = datetime.fromtimestamp(due_at, ZoneInfo(reminder.timezone))
                status = "queued" if now - due_at < 3600 else "missed"
                db.execute(
                    """INSERT INTO goal_deliveries VALUES(?,?,?,?,?,?,0,?,?)
                    ON CONFLICT(owner,id,day) DO UPDATE SET
                        status=excluded.status, channel=excluded.channel, message='',
                        attempts=0, retry_at=excluded.retry_at, revision=excluded.revision
                    WHERE goal_deliveries.revision < excluded.revision
                      AND goal_deliveries.status IN ('cancelled','quiet','missed','failed','unavailable')""",
                    (
                        row["owner"],
                        row["id"],
                        local.date().isoformat(),
                        status,
                        reminder.channel,
                        "",
                        now if status == "queued" else None,
                        row["revision"],
                    ),
                )
            db.execute(
                "UPDATE goal_items SET next_due=? WHERE owner=? AND id=?",
                (reminder.next_due(now), row["owner"], row["id"]),
            )


def deliver(memory, key, bot, now):
    # Commit the claim BEFORE crossing the network boundary. A crash afterwards has
    # ambiguous outcome and must never replay a possibly accepted Telegram message.
    with transaction(memory, write=True) as db:
        claimed = db.execute(
            """UPDATE goal_deliveries SET status='sending',attempts=attempts+1,retry_at=NULL
            WHERE owner=? AND id=? AND day=? AND status IN ('queued','retry') AND retry_at<=?""",
            (*key, now),
        )
        if not claimed.rowcount:
            return
    # Serialize the final consent check and send with edits and disconnect.
    with transaction(memory, write=True) as db:
        delivery = db.execute(
            "SELECT * FROM goal_deliveries WHERE owner=? AND id=? AND day=?", key
        ).fetchone()
        row = db.execute("SELECT * FROM goal_items WHERE owner=? AND id=?", key[:2]).fetchone()
        status, message, retry_at = "cancelled", "", None
        if row and delivery["revision"] == row["revision"]:
            r = Reminder.model_validate_json(row["payload"])
            zone = ZoneInfo(r.timezone)
            local = datetime.fromtimestamp(now, zone)
            title, active = r.title, True
            if r.item_id:
                item = db.execute(
                    "SELECT payload FROM goal_items WHERE owner=? AND id=?", (key[0], str(r.item_id))
                ).fetchone()
                target = json.loads(item[0]) if item else {}
                active = (
                    bool(target)
                    and not target.get("completed")
                    and target.get("status", "active") == "active"
                )
                if active and "frequency" in target:
                    habit_day = datetime.fromtimestamp(now, ZoneInfo(target["timezone"])).date()
                    active = (
                        target["frequency"] == "daily" or habit_day.weekday() in target["days"]
                    ) and not db.execute(
                        "SELECT 1 FROM habit_history WHERE owner=? AND id=? AND day=?",
                        (key[0], str(r.item_id), str(habit_day)),
                    ).fetchone()
                title = target.get("title", title)
            chat = db.execute("SELECT chat_id FROM goal_links WHERE owner=?", (key[0],)).fetchone()
            if local.date().isoformat() != key[2]:
                status = "missed"
            elif r.quiet(local.strftime("%H:%M")) or r.quiet(r.target_time):
                status = "quiet"
            elif r.enabled and active:
                if r.channel == "workspace":
                    status, message = "delivered", title
                elif chat and chat[0] and bot:
                    message = title if r.include_title else "You have a scheduled MicroCognition reminder."
                    try:
                        bot.call("sendMessage", chat_id=chat[0], text=message)
                        status = "delivered"
                    except BotFailure as exc:
                        # Retry only when no connection was made or Telegram rejected the request.
                        if (exc.not_sent or exc.status == 429) and delivery["attempts"] < 4:
                            retry_at = now + max(1, exc.retry_after or 5 * 2 ** delivery["attempts"])
                            status = "retry"
                        else:
                            status = (
                                "failed"
                                if exc.not_sent or (exc.status and 400 <= exc.status < 500)
                                else "unknown"
                            )
                elif chat and chat[0]:
                    status = "unavailable"
        db.execute(
            """UPDATE goal_deliveries SET status=?,message=?,retry_at=?
            WHERE owner=? AND id=? AND day=?""",
            (status, message, retry_at, *key),
        )


def tick(memory, bot, now):
    enqueue(memory, now)
    with transaction(memory) as db:
        keys = db.execute(
            """SELECT owner,id,day FROM goal_deliveries WHERE retry_at<=?
            ORDER BY retry_at LIMIT 32""",
            (now,),
        ).fetchall()
    for key in keys:
        deliver(memory, tuple(key), bot, now)


class ReminderWorker:
    def __init__(self, memory, bot):
        self.memory, self.bot = memory, bot
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name="goal-reminders", daemon=True)

    def run(self):
        with transaction(self.memory, write=True) as db:
            db.execute("UPDATE goal_deliveries SET status='unknown' WHERE status='sending'")
            db.execute("UPDATE goal_ledger SET status='interrupted' WHERE status='active'")
        while not self.stop.is_set():
            try:
                tick(self.memory, self.bot, time.time())
                if self.bot:
                    poll_links(self.memory, self.bot, time.time())
            except (BotFailure, sqlite3.Error, OSError):
                logger.warning("Reminder worker could not finish this cycle.")
            self.stop.wait(5)
