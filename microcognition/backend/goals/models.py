from datetime import date, datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


Title = Annotated[str, Field(min_length=1, max_length=160)]
Clock = Annotated[str, Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")]
Priority = Literal["low", "normal", "high"]


class Goal(Input):
    title: Title
    category: Title = "Custom Goals"
    description: str = Field("", max_length=2000)
    deadline: date | None = None
    priority: Priority = "normal"
    progress: int = Field(0, ge=0, le=100)
    status: Literal["active", "paused", "completed"] = "active"


class Task(Input):
    title: Title
    deadline: date | None = None
    priority: Priority = "normal"
    list_name: Title = "Daily"
    goal_id: UUID | None = None
    depends_on: UUID | None = None
    completed: bool = False


class Schedule(Input):
    frequency: Literal["daily", "weekly", "selected"] = "daily"
    days: list[Annotated[int, Field(ge=0, le=6)]] = Field(default_factory=list, max_length=7)
    timezone: str = "UTC"

    @field_validator("timezone")
    @classmethod
    def known_zone(cls, value):
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("Choose an IANA timezone, such as Europe/Paris.") from exc
        return value

    @model_validator(mode="after")
    def valid_days(self):
        n = len(set(self.days))
        if (
            n != len(self.days)
            or (self.frequency == "weekly" and n != 1)
            or (self.frequency == "selected" and not n)
        ):
            raise ValueError("Choose one weekday for weekly, or one or more for selected days.")
        return self

    def scheduled(self, day: date):
        return self.frequency == "daily" or day.weekday() in self.days


class Habit(Schedule):
    title: Title
    target_time: Clock | None = None


class Reminder(Schedule):
    title: Title = "Goal reminder"
    target_time: Clock
    enabled: bool = False
    channel: Literal["workspace", "telegram"] = "workspace"
    item_id: UUID | None = None
    include_title: bool = False
    quiet_start: Clock | None = None
    quiet_end: Clock | None = None

    @model_validator(mode="after")
    def valid_quiet_hours(self):
        if bool(self.quiet_start) != bool(self.quiet_end) or (
            self.quiet_start and self.quiet_start == self.quiet_end
        ):
            raise ValueError("Choose both ends of a quiet period, at different times.")
        return self

    def quiet(self, local_time):
        a, b = self.quiet_start, self.quiet_end
        if a is None:
            return False
        return a <= local_time < b if a < b else local_time >= a or local_time < b

    def next_due(self, after: float):
        if not self.enabled:
            return None
        zone = ZoneInfo(self.timezone)
        start = datetime.fromtimestamp(after, zone).date()
        # First fold only. Skip a wall time that does not exist during spring-forward.
        for delta in range(15):
            day = start + timedelta(days=delta)
            if self.scheduled(day):
                wall = datetime.fromisoformat(f"{day}T{self.target_time}").replace(tzinfo=zone)
                ts = wall.timestamp()
                if ts > after and datetime.fromtimestamp(ts, zone) == wall:
                    return ts
        raise ValueError("Could not find the next occurrence.")


class Edit(Input):
    operation: str = Field(max_length=40)
    id: UUID | None = None
    revision: int | None = Field(None, ge=1)
    values: dict = Field(default_factory=dict, max_length=24)


class Command(Edit):
    request_id: UUID
    confirmed: Literal[True]


class Discussion(Input):
    text: str = Field(min_length=1, max_length=1600)
    timezone: str = "UTC"
    focus: UUID | None = None

    _zone = field_validator("timezone")(Schedule.known_zone.__func__)


MODELS = {"goal": Goal, "habit": Habit, "task": Task, "reminder": Reminder}
