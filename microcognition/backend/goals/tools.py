"""Goal registry handlers receive an owner and transaction only from the trusted caller."""

from uuid import UUID

from backend.goals.models import Edit, MODELS
from backend.goals.storage import apply_edit, item_row, snapshot

WRITES = {f"{verb}_{kind}" for kind in MODELS for verb in ("create", "update", "delete")}
WRITES.update({"complete_task", "complete_habit"})
LISTS = {"list_goals": "goal", "list_tasks": "task", "list_reminders": "reminder", "list_habits": "habit"}
READS = set(LISTS) | {"get_goal_progress", "get_habit_history"}


def register_goal_tools(registry):
    from backend.components.tool_registry import ToolResult, ToolSpec

    def handle(args, spec):
        try:
            db, owner, now = args["context"]
            if spec.name in WRITES:
                edit = Edit(operation=spec.name, **args["input"])
                data = {"id": apply_edit(db, owner, edit, now)}
            else:
                items = snapshot(db, owner)
                if spec.name in LISTS:
                    data = {"items": [i for i in items if i["kind"] == LISTS[spec.name]]}
                else:
                    key = str(UUID(str(args["input"]["id"])))
                    kind = "goal" if spec.name == "get_goal_progress" else "habit"
                    item_row(db, owner, key, kind)
                    data = next(i for i in items if i["id"] == key)
            return ToolResult(tool=spec.name, passed=True, data=data)
        except (ValueError, KeyError, TypeError) as exc:
            return ToolResult(tool=spec.name, passed=False, error=str(exc), exit_code=1)

    for name in sorted(WRITES | READS):
        write = name in WRITES
        registry.register(
            ToolSpec(
                name=name,
                description=name.replace("_", " ").capitalize(),
                input_schema={
                    "input": "Edit fields" if write else "Item selector",
                    "context": "authorized transaction",
                },
                output_schema={"data": "record"},
                permissions=["goal_write" if write else "goal_read"],
            ),
            handle,
        )


def invoke(db, owner, edit, now, *, write=False):
    from backend.components.tool_registry import TOOL_REGISTRY

    allowed = WRITES if write else READS
    if edit.operation not in allowed:
        raise ValueError("Unknown goal operation.")
    result = TOOL_REGISTRY.invoke(
        edit.operation,
        {
            "context": (db, owner, now),
            "input": edit.model_dump(exclude={"operation"}),
        },
        allowed_permissions={"goal_write" if write else "goal_read"},
    )
    if not result.passed:
        raise ValueError(result.error)
    return result.data
