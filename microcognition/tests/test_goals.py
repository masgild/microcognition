"""Exercise the real goal routes, SQLite transactions and backend reminder loop."""

import asyncio
import hashlib
import json
import io
import secrets
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.components.orchestrator import Orchestrator
from backend.components.tool_registry import TOOL_REGISTRY
from backend.goals.api import router
from backend.goals.models import Reminder
from backend.goals.reminders import (
    BotFailure,
    ReminderWorker,
    Telegram,
    enqueue,
    issue_link,
    poll_links,
    tick,
)
from backend.goals.storage import transaction
from backend.memory import Memory


class Bot:
    identity = "test"

    def __init__(self):
        self.updates = []
        self.sent = []
        self.failure = None

    def start(self, token, *, group=False, chat=12):
        self.updates.append(
            {
                "update_id": len(self.updates) + 1,
                "message": {
                    "from": {"id": chat},
                    "chat": {"type": "group" if group else "private", "id": chat},
                    "text": "/start " + token,
                },
            }
        )

    def call(self, method, **params):
        if method == "getMe":
            return {"username": "test_bot"}
        if method == "getUpdates":
            return [u for u in self.updates if u["update_id"] >= params["offset"]]
        if method == "sendMessage":
            if self.failure:
                raise self.failure
            self.sent.append(params)
            return {"message_id": len(self.sent)}
        raise AssertionError(method)


class GoalTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "conversations.sqlite"
        self.app = FastAPI()
        self.app.include_router(router)
        self.memory = self.app.state.memory = Memory(self.path)
        self.bot = self.app.state.goal_bot = Bot()
        self.app.state.lock = asyncio.Lock()
        self.controller = self.app.state.controller = SimpleNamespace(
            memory=self.memory, generator=Mock(), runtime=SimpleNamespace(count_tokens=lambda _: 200)
        )
        self.controller.discuss_goals = lambda *args: Orchestrator.discuss_goals(self.controller, *args)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        key = secrets.token_hex(32)
        self.client.headers["Authorization"] = "Bearer " + key
        self.owner = hashlib.sha256(key.encode()).hexdigest()

    def post(self, path, **payload):
        return self.client.post("/api/goals/" + path, json=payload)

    def state(self):
        return self.client.get("/api/goals").json()

    def mutate(self, op, values=None, item=None, key=None):
        return self.post(
            "commands",
            operation=op,
            values=values or {},
            request_id=key or str(uuid4()),
            confirmed=True,
            id=item and item["id"],
            revision=item and item["revision"],
        )

    def create(self, kind, **values):
        result = self.mutate("create_" + kind, values)
        self.assertEqual(result.status_code, 200, result.text)
        return self.get(result.json()["id"])

    def get(self, key):
        return next(i for i in self.state()["items"] if i["id"] == key)

    def test_mutations_relations_history_isolation_and_restart(self):
        self.assertEqual(len(self.state()["presets"]), 10)
        title = self.state()["presets"]["Education and Learning"][0]["values"]["title"] + " in June"
        goal = self.create("goal", title=title, category="Education and Learning")
        task = self.create("task", title="Read introduction", goal_id=goal["id"], list_name="Weekly")
        self.assertEqual(self.mutate("delete_goal", item=goal).status_code, 409)
        self.assertEqual(self.mutate("complete_task", item=task).status_code, 200)
        self.assertEqual(self.get(goal["id"])["tasks_done"], 1)
        self.assertEqual(self.mutate("update_task", {"title": "Stale edit"}, task).status_code, 409)
        self.assertEqual(
            self.mutate("update_goal", {"priority": "high", "deadline": "2028-01-01"}, goal).status_code, 200
        )
        habit = self.create(
            "habit", title="Practice French", frequency="selected", days=[1, 3], timezone="Europe/Paris"
        )
        self.mutate("complete_habit", item=habit)
        self.mutate("complete_habit", item=habit)
        self.app.state.memory = Memory(self.path)
        self.assertEqual(len(self.get(habit["id"])["history"]), 1)
        self.assertEqual(self.get(goal["id"])["priority"], "high")
        self.assertEqual(self.mutate("delete_task", item=self.get(task["id"])).status_code, 200)
        self.assertEqual(self.mutate("delete_goal", item=self.get(goal["id"])).status_code, 200)
        self.client.headers["Authorization"] = "Bearer " + secrets.token_hex(32)
        self.assertEqual(self.state()["items"], [])
        self.assertEqual(self.mutate("complete_habit", item=habit).status_code, 409)
        del self.client.headers["Authorization"]
        self.assertEqual(self.client.get("/api/goals").status_code, 401)
        self.controller.generator.goal_plan.assert_not_called()

    def test_read_tools_return_persisted_relations_and_history(self):
        goal = self.create("goal", title="Finish the course", progress=30)
        habit = self.create("habit", title="Practice daily")
        self.create("task", title="Finish lesson one", goal_id=goal["id"])
        self.mutate("complete_habit", item=habit)
        for op, count in (("list_goals", 1), ("list_tasks", 1), ("list_habits", 1), ("list_reminders", 0)):
            self.assertEqual(len(self.post("query", operation=op).json()["items"]), count)
        progress = self.post("query", operation="get_goal_progress", id=goal["id"]).json()
        self.assertEqual((progress["tasks_done"], progress["tasks_total"], progress["progress"]), (0, 1, 30))
        history = self.post("query", operation="get_habit_history", id=habit["id"]).json()
        self.assertEqual(len(history["history"]), 1)
        self.assertEqual(self.post("query", operation="delete_goal", id=goal["id"]).status_code, 422)
        self.assertEqual(
            self.post(
                "commands", operation="delete_goal", id=goal["id"], request_id=str(uuid4()), confirmed=False
            ).status_code,
            422,
        )

    def test_replay_and_failed_transaction(self):
        key = str(uuid4())

        def replay(_):
            return self.mutate("create_task", {"title": "Independent task"}, key=key).json()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(replay, range(2)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(len(self.state()["items"]), 1)
        self.assertEqual(self.mutate("create_task", {"title": "Different intent"}, key=key).status_code, 409)
        self.assertEqual(
            self.mutate("create_task", {"title": "Missing parent", "goal_id": str(uuid4())}).status_code, 409
        )
        self.assertEqual(len(self.state()["items"]), 1)
        task = self.get(results[0]["id"])
        self.assertEqual(self.mutate("update_task", {"depends_on": task["id"]}, task).status_code, 409)
        self.assertFalse(self.get(task["id"])["depends_on"])
        self.assertFalse(TOOL_REGISTRY.invoke("create_goal", {}, allowed_permissions={"goal_read"}).passed)

    def test_grounded_suggestions_require_approval_and_respect_budget(self):
        goal = self.create("goal", title="Interview preparation")
        self.post("preferences", preferences="Keep evenings free")
        simple = self.post("discuss", text="Add task: Read chapter one").json()
        self.assertEqual(simple["proposals"][0]["edit"]["values"]["title"], "Read chapter one")
        self.assertIn(
            goal["title"], self.post("discuss", text="What goals am I currently working on?").json()["answer"]
        )
        self.controller.generator.goal_plan.assert_not_called()
        self.controller.generator.goal_plan.return_value = {
            "text": json.dumps(
                {
                    "answer": "Try one practice round.",
                    "suggestions": [
                        {"operation": "create_task", "title": "Practice three questions", "target": 1},
                        {"operation": "create_goal", "title": goal["title"]},
                    ],
                }
            ),
            "prompt_tokens": 250,
            "token_count": 42,
        }
        answer = self.post("discuss", text="Break this goal into smaller tasks", focus=goal["id"]).json()
        self.assertEqual(len(self.state()["items"]), 1)
        self.assertEqual(len(answer["proposals"]), 1)
        prompt, _, limit = self.controller.generator.goal_plan.call_args.args
        self.assertIn(goal["title"], prompt)
        self.assertIn("Keep evenings free", prompt)
        self.assertLessEqual(limit, 400)
        proposal = answer["proposals"][0]["id"]
        for _ in range(2):
            self.assertEqual(self.post("proposals/" + proposal, decision="approve").status_code, 200)
        self.assertEqual(self.get(goal["id"])["tasks_total"], 1)
        self.post("proposals/" + simple["proposals"][0]["id"], decision="dismiss")
        self.assertEqual(self.state()["proposals"], [])
        with patch(
            "backend.goals.assistance.authorize_operation",
            return_value={"authorized": False, "reason": "low memory"},
        ):
            self.assertEqual(self.post("discuss", text="Suggest some goals").status_code, 422)
        self.controller.generator.goal_plan.assert_called_once()

    def link(self):
        token = issue_link(self.memory, self.owner, self.bot, 100).split("=")[1]
        self.bot.start(token)
        poll_links(self.memory, self.bot, 101)

    def test_one_use_expiring_private_link_and_disconnect(self):
        token = issue_link(self.memory, self.owner, self.bot, 100).split("=")[1]
        with transaction(self.memory) as db:
            self.assertNotIn(token, str(tuple(db.execute("SELECT * FROM goal_links").fetchone())))
        self.bot.start(token, group=True)
        poll_links(self.memory, self.bot, 101)
        self.assertFalse(self.state()["telegram"]["connected"])
        self.bot.start(token)
        poll_links(self.memory, self.bot, 701)
        self.assertFalse(self.state()["telegram"]["connected"])
        self.link()
        self.assertTrue(self.state()["telegram"]["connected"])
        self.client.delete("/api/goals/telegram")
        self.bot.start(token)
        poll_links(self.memory, self.bot, 702)
        self.assertFalse(self.state()["telegram"]["connected"])

    def due(self, item):
        with transaction(self.memory) as db:
            return db.execute("SELECT next_due FROM goal_items WHERE id=?", (item["id"],)).fetchone()[0]

    def reminder(self, **overrides):
        return self.create(
            "reminder",
            **(
                {"target_time": "09:30", "enabled": True, "channel": "telegram", "title": "Private title"}
                | overrides
            ),
        )

    def test_scheduled_rate_limit_retry_safe_replay_and_disconnect(self):
        self.link()
        item = self.reminder()
        now = self.due(item)
        tick(self.memory, self.bot, now - 1)
        self.assertFalse(self.bot.sent)
        self.bot.failure = BotFailure(429, 6)
        tick(self.memory, self.bot, now)
        self.assertEqual(self.state()["deliveries"][0]["status"], "retry")
        self.bot.failure = None
        tick(Memory(self.path), self.bot, now + 5)
        self.assertFalse(self.bot.sent)
        for _ in range(2):
            tick(Memory(self.path), self.bot, now + 6)
        self.assertEqual(len(self.bot.sent), 1)
        self.assertNotIn(item["title"], self.bot.sent[0]["text"])
        self.assertEqual(self.state()["deliveries"][0]["status"], "delivered")
        now = self.due(item)
        enqueue(self.memory, now)
        self.client.delete("/api/goals/telegram")
        tick(self.memory, self.bot, now)
        self.assertEqual(len(self.bot.sent), 1)
        self.assertFalse(self.get(item["id"])["enabled"])

    def test_rescheduling_a_queued_occurrence_allows_the_new_time_once(self):
        self.link()
        item = self.reminder()
        due = self.due(item)
        enqueue(self.memory, due)
        with patch("backend.goals.api.time.time", return_value=due + 10):
            self.mutate("update_reminder", {"target_time": "10:30"}, item).raise_for_status()
        tick(self.memory, self.bot, due + 11)
        self.assertFalse(self.bot.sent)
        changed = self.due(item)
        self.assertEqual(changed, due + 3600)
        tick(self.memory, self.bot, changed)
        self.assertEqual(len(self.bot.sent), 1)
        with patch("backend.goals.api.time.time", return_value=changed + 10):
            self.mutate("update_reminder", {"target_time": "11:30"}, self.get(item["id"])).raise_for_status()
        tick(self.memory, self.bot, self.due(item))
        self.assertEqual(len(self.bot.sent), 1)

    def test_cancel_edit_quiet_hours_and_local_delivery(self):
        item = self.reminder(channel="workspace")
        prior = self.due(item)
        self.mutate("update_reminder", {"timezone": "Europe/Paris"}, item)
        changed = self.due(item)
        self.assertNotEqual(prior, changed)
        enqueue(self.memory, changed)
        self.mutate("delete_reminder", item=self.get(item["id"]))
        tick(self.memory, self.bot, changed)
        self.assertEqual(self.state()["deliveries"][0]["status"], "cancelled")
        quiet = self.reminder(channel="workspace", quiet_start="22:00", quiet_end="10:00")
        tick(self.memory, None, self.due(quiet))
        self.assertEqual(self.state()["deliveries"][0]["status"], "quiet")
        local = self.reminder(channel="workspace")
        tick(self.memory, None, self.due(local))
        self.assertEqual(self.state()["deliveries"][0]["message"], local["title"])
        self.assertFalse(self.bot.sent)

    def test_bot_transport_keeps_credentials_and_delivery_content_scoped(self):
        bot = Telegram("fake-test-token")
        with patch(
            "backend.goals.reminders.urlopen",
            return_value=io.BytesIO(b'{"ok":true,"result":{"message_id":3}}'),
        ) as send:
            self.assertEqual(bot.call("sendMessage", chat_id=12, text="Check in"), {"message_id": 3})
        req = send.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.telegram.org/botfake-test-token/sendMessage")
        self.assertEqual(json.loads(req.data), {"chat_id": 12, "text": "Check in"})
        with patch("backend.goals.reminders.urlopen", side_effect=TimeoutError):
            with self.assertRaises(BotFailure) as error:
                bot.call("getUpdates")
            self.assertNotIn("fake-test-token", str(error.exception))

    def test_titled_delivery_only_with_opt_in_and_no_send_after_completion(self):
        self.link()
        task = self.create("task", title="Private course")
        reminder = self.reminder(item_id=task["id"], include_title=True)
        tick(self.memory, self.bot, self.due(reminder))
        self.assertEqual(self.bot.sent[0]["text"], task["title"])
        self.mutate("complete_task", item=task)
        tick(self.memory, self.bot, self.due(reminder))
        self.assertEqual(len(self.bot.sent), 1)

    def test_stale_approval_and_weekday_preference_review(self):
        task = self.create("task", title="Finish the workbook")
        pending = self.post("discuss", focus=task["id"], text="Set its priority to high").json()["proposals"][
            0
        ]
        self.mutate("update_task", {"priority": "low"}, task)
        self.assertEqual(self.post("proposals/" + pending["id"], decision="approve").status_code, 409)
        self.assertEqual(self.get(task["id"])["priority"], "low")
        self.controller.generator.goal_plan.assert_not_called()
        self.post("preferences", preferences="Weekdays only")
        self.controller.generator.goal_plan.return_value = {
            "text": json.dumps(
                {
                    "answer": "Review a short session.",
                    "suggestions": [
                        {
                            "operation": "create_habit",
                            "title": "Study on Saturday",
                            "frequency": "weekly",
                            "days": [5],
                        }
                    ],
                }
            )
        }
        suggestion = self.post("discuss", text="Suggest a study routine").json()["proposals"][0]
        self.assertIn("weekday", " ".join(suggestion["notes"]))

    def test_restart_catches_the_current_occurrence_after_a_long_outage(self):
        reminder = self.reminder(channel="workspace")
        now = self.due(reminder) + 3 * 86400 + 30
        tick(Memory(self.path), None, now)
        statuses = [row["status"] for row in self.state()["deliveries"]]
        self.assertEqual(statuses, ["delivered", "missed"])
        tick(Memory(self.path), None, now + 1)
        self.assertEqual(len(self.state()["deliveries"]), 2)

    def test_dst_spring_gap_and_fall_fold(self):
        tz = ZoneInfo("Europe/Paris")
        r = Reminder(timezone="Europe/Paris", target_time="02:30", enabled=True)

        def epoch(s):
            return datetime.fromisoformat(s).replace(tzinfo=tz).timestamp()

        self.assertEqual(r.next_due(epoch("2026-03-28T03:00")), epoch("2026-03-30T02:30"))
        fall = r.next_due(epoch("2026-10-24T03:00"))
        self.assertEqual(fall, epoch("2026-10-25T02:30"))
        self.assertEqual(r.next_due(fall), epoch("2026-10-26T02:30"))

    def test_ambiguous_send_and_interrupted_claim_are_never_replayed(self):
        self.link()
        first = self.reminder()
        self.bot.failure = BotFailure()
        now = self.due(first)
        tick(self.memory, self.bot, now)
        self.assertEqual(self.state()["deliveries"][0]["status"], "unknown")
        self.bot.failure = None
        tick(self.memory, self.bot, now + 2)
        second = self.reminder()
        now = self.due(second)
        enqueue(self.memory, now)
        with transaction(self.memory, write=True) as db:
            db.execute(
                "UPDATE goal_deliveries SET status='sending',retry_at=NULL WHERE id=?", (second["id"],)
            )
        worker = ReminderWorker(Memory(self.path), self.bot)
        worker.stop.set()
        worker.run()
        self.assertEqual(self.state()["deliveries"][0]["status"], "unknown")
        tick(Memory(self.path), self.bot, now)
        self.assertFalse(self.bot.sent)


if __name__ == "__main__":
    unittest.main()
