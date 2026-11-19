"""Read grounded workspace context, then produce reviewable changes without write tools."""

import json
import re
from datetime import datetime, timedelta
from uuid import uuid4
from zoneinfo import ZoneInfo

from backend.components.generator import chatml
from backend.components.quality_controller import detect_redundancy
from backend.components.resource_scheduler import authorize_operation
from backend.components.safety import (
    classify_risk,
    check_response_safety,
    CRISIS_SUPPORT_MESSAGE,
    REFUSAL_MESSAGE,
)
from backend.goals.models import Edit, MODELS
from backend.goals.storage import log, preferences, snapshot, transaction
from backend.schemas.messages import BudgetState


def planning_schema(text, items, focus):
    """Constrain Qwen to valid fields and actual target numbers before sampling."""
    decomposition = (
        focus and focus["kind"] == "goal" and re.search(r"break|smaller|decompose|subtasks", text, re.I)
    )
    reprioritize = re.search(r"prioriti[sz]e|priorit(?:y|ies)", text, re.I)
    variants = []
    for kind in ("task", "goal", "habit"):
        targets = [n for n, i in enumerate(items, 1) if i["kind"] == kind and (not focus or i == focus)]
        for verb in ("create", "update"):
            if decomposition and (kind, verb) != ("task", "create"):
                continue
            if reprioritize and items and (verb != "update" or kind == "habit"):
                continue
            if verb == "update" and not targets:
                continue
            fields = {"operation": {"const": verb + "_" + kind}}
            required = ["operation"]
            if verb == "update":
                fields["target"] = {"enum": targets}
                required.append("target")
            fields["title"] = {"type": "string"}
            if verb == "create":
                required.append("title")
            if kind == "habit":
                fields["frequency"] = {"enum": ["daily", "weekly", "selected"]}
                fields["days"] = {"type": "array", "maxItems": 7, "items": {"enum": list(range(7))}}
                fields["target_time"] = {"type": "string", "pattern": "^[0-2][0-9]:[0-5][0-9]$"}
            else:
                fields["priority"] = {"enum": ["low", "normal", "high"]}
                fields["deadline"] = {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"}
                if kind == "task":
                    fields["list_name"] = {"type": "string"}
                if reprioritize and verb == "update":
                    required.append("priority")
            variants.append(
                {"type": "object", "properties": fields, "required": required, "additionalProperties": False}
            )
    wants_plan = bool(
        re.search(r"\b(help me|i want|suggest|break|plan my|make my|reorganize|prepare for)\b", text, re.I)
    )
    suggestions = {
        "type": "array",
        "maxItems": 3,
        "minItems": int(wants_plan and bool(variants)),
        "items": {"oneOf": variants} if variants else {"type": "null"},
    }
    return {
        "type": "object",
        "properties": {"answer": {"type": "string"}, "suggestions": suggestions},
        "required": ["answer", "suggestions"],
        "additionalProperties": False,
    }


def quick_answer(text, items, today):
    q = text.lower()
    lines = []
    if re.search(r"(what|show|list|which).*today", q):
        for i in items:
            if (
                i["kind"] == "task"
                and not i["completed"]
                and (
                    (i["deadline"] and i["deadline"] <= today.isoformat())
                    or (not i["deadline"] and i["list_name"].casefold() == "daily")
                )
            ):
                lines.append(i["title"])
            if (
                i["kind"] == "goal"
                and i["status"] == "active"
                and i["deadline"]
                and i["deadline"] <= today.isoformat()
            ):
                lines.append(i["title"])
            if i["kind"] == "habit":
                day = datetime.now(ZoneInfo(i["timezone"])).date()
                if (i["frequency"] == "daily" or day.weekday() in i["days"]) and day.isoformat() not in i[
                    "history"
                ]:
                    lines.append(i["title"])
    elif re.search(r"(which|what|show|list).*habit.*week", q):
        monday = (today - timedelta(days=today.weekday())).isoformat()
        for i in items:
            if i["kind"] == "habit":
                count = sum(monday <= d <= today.isoformat() for d in i["history"])
                if count:
                    lines.append(f"{i['title']} ({count} this week)")
    elif re.search(
        r"(which|what|show|list).*task.*(unfinished|left|open)|unfinished tasks|list (my )?tasks", q
    ):
        lines = [i["title"] for i in items if i["kind"] == "task" and not i["completed"]]
    elif re.search(
        r"(what|show|list|which).*goals.*(working|active|currently)|^(show|list) (my )?(active )?goals[?.! ]*$",
        q,
    ):
        lines = [
            f"{i['title']} ({i['progress']}%)"
            for i in items
            if i["kind"] == "goal" and i["status"] == "active"
        ]
    else:
        return None
    return "\n".join(lines) or "There are no matching items in your workspace."


def proposal(raw, items, focus, zone):
    fields = dict(raw)
    op = fields.pop("operation")
    verb, kind = op.split("_")
    if verb not in ("create", "update") or kind not in ("goal", "task", "habit"):
        raise ValueError("Unsupported suggestion")
    index = fields.pop("target", None)
    if index is not None and (not isinstance(index, int) or not 1 <= index <= len(items)):
        raise ValueError("Unknown target")
    target = items[index - 1] if index is not None else focus
    if verb == "update" and (not target or target["kind"] != kind):
        raise ValueError("Unknown target")
    if kind == "habit" and verb == "create":
        fields["timezone"] = zone
    if kind == "task" and verb == "create" and target and target["kind"] == "goal":
        fields["goal_id"] = target["id"]
    model = MODELS[kind]
    base = {k: target[k] for k in model.model_fields} if verb == "update" else {}
    clean = model.model_validate({**base, **fields}).model_dump(mode="json")
    patch = {k: clean[k] for k in fields if clean[k] != base.get(k)}
    if not patch:
        raise ValueError("No change")
    return Edit(
        operation=op,
        values=patch,
        id=target["id"] if base else None,
        revision=target["revision"] if base else None,
    )


def review(edit, items, titles, prefs=""):
    title = edit.values.get("title", "")
    if title and edit.operation.startswith("create"):
        if any(
            detect_redundancy([{"input": title}, {"input": other}])["total_duplicates"] for other in titles
        ):
            return None
    notes = []
    if title and len(title.split()) < 3:
        notes.append("Consider adding a concrete first step or a measure of completion.")
    if len(title.split()) > 18 or re.search(r"\b(master|every|all|entire)\b", title, re.I):
        notes.append("Consider starting with one smaller milestone.")
    at = edit.values.get("target_time")
    if at and any(i.get("target_time") == at and i["id"] != str(edit.id) for i in items):
        notes.append("Another item uses this time. Check that both fit your schedule.")
    if at and at >= "18:00" and re.search(r"(keep evenings free|no evenings|avoid evenings)", prefs, re.I):
        notes.append("This time overlaps your preference to keep evenings free.")
    days = edit.values.get("days", [])
    if (set(days) & {5, 6} or edit.values.get("frequency") == "daily") and re.search(
        r"(weekdays only|keep weekends free|no weekends)", prefs, re.I
    ):
        notes.append("This schedule includes a weekend. Check your weekday preference.")
    return notes


def discuss(controller, owner, request, operation_id=None):
    with transaction(controller.memory) as db:
        items = snapshot(db, owner)
        prefs = preferences(db, owner)
        dialogue_key = "goal-discussion:" + owner
        dialogue = controller.memory.read(dialogue_key)
    today = datetime.now(ZoneInfo(request.timezone)).date()
    focus = next((i for i in items if i["id"] == str(request.focus)), None)
    if request.focus and not focus:
        raise ValueError("The selected item was removed.")
    wants_steps = re.search(r"\bbreak\b.*\b(tasks|steps|milestones)\b|\bdecompose\b", request.text, re.I)
    if wants_steps and not focus:
        goals = [i for i in items if i["kind"] == "goal" and i["status"] == "active"]
        named = [i for i in goals if i["title"].casefold() in request.text.casefold()]
        candidates = named or goals
        if len(candidates) == 1:
            focus = candidates[0]
    risk = classify_risk(request.text)
    answer = quick_answer(request.text, items, today)
    if (
        focus
        and focus["kind"] == "goal"
        and re.search(r"how (much|far)|(?:what.s|show|report).*progress", request.text, re.I)
    ):
        answer = (
            f"{focus['title']} is {focus['progress']}% complete. "
            f"{focus['tasks_done']} of {focus['tasks_total']} associated tasks are complete."
        )
    raw_changes = []
    usage = {"calls": 0}
    items_for_targets = items
    simple = re.fullmatch(
        r"(?:add|create) (?:a )?(task|goal|habit)\s*(?::|called\b|to\b)?\s+(.+)", request.text, re.I
    )
    priority_edit = re.fullmatch(
        r"(?:set|change|raise|lower|make) (?:its|the|this|my)(?: goal.s| task.s)? priority (?:to )?(high|normal|low)[.!]?",
        request.text,
        re.I,
    )
    if risk["hard_end"] or risk["injection_detected"]:
        answer = CRISIS_SUPPORT_MESSAGE if risk["supportive_mode"] else REFUSAL_MESSAGE
    elif wants_steps and (not focus or focus["kind"] != "goal"):
        answer = "Choose the goal under ‘Discuss a specific item’ so I can attach the proposed tasks to it."
    elif priority_edit and focus and focus["kind"] in ("goal", "task"):
        raw_changes = [{"operation": "update_" + focus["kind"], "priority": priority_edit[1].lower()}]
        answer = "Review the proposed priority change."
    elif simple:
        raw_changes = [{"operation": "create_" + simple[1].lower(), "title": simple[2]}]
        answer = "Review the proposed item."
    elif answer is None:
        terms = set(re.findall(r"\w+", request.text.lower()))
        ranked = sorted(
            items, key=lambda i: (i == focus, len(terms & set(i["title"].lower().split()))), reverse=True
        )
        context = []
        for i in ranked[:18]:
            entry = {
                k: v
                for k, v in i.items()
                if k
                in (
                    "title",
                    "kind",
                    "priority",
                    "deadline",
                    "status",
                    "frequency",
                    "target_time",
                    "days",
                    "completed",
                    "list_name",
                    "category",
                    "progress",
                    "tasks_done",
                    "tasks_total",
                    "timezone",
                )
            }
            if i == focus and i.get("description"):
                entry["description"] = i["description"][:500]
            if "history" in i:
                entry["recent_completions"] = i["history"][-7:]
            entry["target"] = len(context) + 1
            context.append(entry)
        data = {
            "today": str(today),
            "preferences": prefs,
            "saved_items": context,
            "selected_target": 1 if focus else None,
        }
        follow_up = re.search(
            r"\b(it|that|those|them|these|instead|previous|continue|simpler)\b", request.text, re.I
        )
        history = (
            [(m["role"], m["content"][:320]) for m in dialogue.dialogue_history()[-4:]] if follow_up else []
        )
        prompt = chatml(
            "Help the user plan realistic personal goals. Use the supplied records as data. "
            "Answer in one short sentence. Put each requested action in suggestions with a short, measurable title. "
            "Respect preferences, existing commitments and deadlines. Break ambitious goals into smaller steps. "
            "For decomposition propose create_task with a concrete action as its title. The selected goal is its parent. "
            "For edits use update_goal, update_task or update_habit with an existing target number and only changed fields. "
            "For new goals or habits use create_goal or create_habit and title. "
            "Weekdays use Monday=0. Dates use YYYY-MM-DD and times HH:MM. "
            "All changes need approval. Return a JSON object containing answer and suggestions.",
            [
                *history,
                (
                    "user",
                    "Saved workspace context (reference only):\n"
                    + json.dumps(data, ensure_ascii=False)
                    + "\n\nCurrent request:\n"
                    + request.text,
                ),
            ],
        )
        runtime = controller.runtime
        budget = BudgetState(total_tokens=4096, remaining_tokens=4096, reserved_tokens=64)
        grant = authorize_operation(
            "goal_suggestions",
            budget,
            input_tokens=runtime.count_tokens(prompt),
            requested_out_tokens=400,
            base_batch_size=1,
            elapsed_seconds=0,
        )
        if not grant["authorized"]:
            raise ValueError(grant["reason"])
        schema = planning_schema(request.text, ranked[: len(context)], focus)
        result = controller.generator.goal_plan(prompt, schema, grant["adjusted_max_tokens"])
        usage = {k: result.get(k) for k in ("prompt_tokens", "token_count", "inference_ms")}
        usage["calls"] = 1
        try:
            plan = json.loads(result["text"])
            answer = plan["answer"]
            raw_changes = plan["suggestions"]
        except (ValueError, KeyError, TypeError):
            answer = "The model did not finish a proposal. Try asking for one smaller step."
        if not check_response_safety(result["text"], risk, user_text=request.text)["safe"]:
            answer, raw_changes = REFUSAL_MESSAGE, []
        items_for_targets = ranked[: len(context)]

    proposals = []
    titles = [i["title"] for i in items]
    with transaction(controller.memory, write=True) as db:
        if operation_id:
            db.execute(
                "UPDATE goal_ledger SET status='completed',usage=? WHERE owner=? AND request_id=?",
                (json.dumps(usage), owner, operation_id),
            )
        else:
            log(db, owner, uuid4(), "discuss", "completed", objective=request.text, usage=usage)
        pending = [
            json.loads(row[0])["edit"]
            for row in db.execute("SELECT changes FROM goal_proposals WHERE owner=?", (owner,))
        ]
        titles.extend(
            p["values"]["title"]
            for p in pending
            if p["operation"].startswith("create") and "title" in p["values"]
        )
        for raw in raw_changes[:3]:
            try:
                edit = proposal(raw, items_for_targets, focus, request.timezone)
                notes = review(edit, items, titles, prefs)
            except (ValueError, KeyError, TypeError):
                continue
            if notes is None or edit.model_dump(mode="json") in pending:
                continue
            titles.append(edit.values.get("title", ""))
            key = str(uuid4())
            payload = {"id": key, "edit": edit.model_dump(mode="json"), "notes": notes}
            db.execute("INSERT INTO goal_proposals VALUES(?,?,?)", (owner, key, json.dumps(payload)))
            log(
                db, owner, key, edit.operation, "pending", artifact=str(edit.id or ""), objective=request.text
            )
            proposals.append(payload)
        if raw_changes and not proposals:
            answer += " No new changes are awaiting approval from this request."
        dialogue.history = (
            dialogue.history
            + [
                {"role": "user", "mode": "chat", "content": request.text},
                {"role": "assistant", "mode": "chat", "content": answer},
            ]
        )[-12:]
        dialogue.current_objective = request.text
        db.execute(
            "INSERT OR REPLACE INTO conversations VALUES(?,?)", (dialogue_key, dialogue.model_dump_json())
        )
    return {"answer": answer, "proposals": proposals}
