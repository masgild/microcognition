import { useState } from "react";
import { type Fields, type Kind, type Workspace, weekdays, zone } from "./goalClient";

export function GoalEditor({
  kind,
  initial,
  data,
  onSave,
  onCancel,
  busy,
}: {
  kind: Kind;
  initial: Fields;
  data: Workspace;
  busy: boolean;
  onSave: (fields: Fields) => void;
  onCancel: () => void;
}) {
  const scheduled = kind === "habit" || kind === "reminder";
  const [form, setForm] = useState<Fields>(() => ({
    ...(scheduled ? { frequency: "daily", days: [], timezone: zone() } : {}),
    ...(kind === "task" ? { list_name: "Daily", priority: "normal" } : {}),
    ...(kind === "goal"
      ? { priority: "normal", category: "Custom Goals", status: "active", progress: 0 }
      : {}),
    ...(kind === "reminder"
      ? { target_time: "09:00", enabled: false, channel: "workspace", include_title: false }
      : {}),
    ...initial,
  }));
  function change<K extends keyof Fields>(key: K, value: Fields[K]) {
    setForm((current) => ({ ...current, [key]: value }));
  }
  function input(label: string, key: keyof Fields, type = "text", required = false) {
    return (
      <label>
        {label}
        <input
          type={type}
          required={required}
          value={String(form[key] ?? "")}
          maxLength={key === "description" ? 2000 : 160}
          onChange={(e) => change(key, e.target.value || (required ? "" : null))}
        />
      </label>
    );
  }
  function select(label: string, key: keyof Fields, options: string[]) {
    return (
      <label>
        {label}
        <select value={String(form[key] ?? options[0])} onChange={(e) => change(key, e.target.value)}>
          {options.map((v) => (
            <option key={v}>{v}</option>
          ))}
        </select>
      </label>
    );
  }
  function relation(label: string, key: "goal_id" | "depends_on" | "item_id", kinds: Kind[]) {
    return (
      <label>
        {label}
        <select value={form[key] ?? ""} onChange={(e) => change(key, e.target.value || null)}>
          <option value="">None</option>
          {data.items
            .filter((i) => kinds.includes(i.kind))
            .map((i) => (
              <option key={i.id} value={i.id}>
                {i.title}
              </option>
            ))}
        </select>
      </label>
    );
  }
  return (
    <form
      className="goal-editor"
      onSubmit={(e) => {
        e.preventDefault();
        onSave(form);
      }}
    >
      <fieldset disabled={busy}>
        {input("Title", "title", "text", true)}
        {kind === "goal" && (
          <>
            <label>
              Description
              <textarea
                value={form.description ?? ""}
                maxLength={2000}
                onChange={(e) => change("description", e.target.value)}
              />
            </label>
            {select("Category", "category", Object.keys(data.presets))}
            {select("Status", "status", ["active", "paused", "completed"])}
            <label>
              Progress (%)
              <input
                type="number"
                min="0"
                max="100"
                required
                value={form.progress}
                onChange={(e) => change("progress", Number(e.target.value))}
              />
            </label>
          </>
        )}
        {!scheduled && (
          <>
            {input("Deadline", "deadline", "date")}
            {select("Priority", "priority", ["normal", "high", "low"])}
          </>
        )}
        {kind === "task" && (
          <>
            <label>
              List
              <input
                list="goal-task-lists"
                value={form.list_name}
                required
                maxLength={160}
                onChange={(e) => change("list_name", e.target.value)}
              />
            </label>
            <datalist id="goal-task-lists">
              {Array.from(
                new Set([
                  "Daily",
                  "Weekly",
                  ...data.items.flatMap((i) => (i.list_name ? [i.list_name] : [])),
                ]),
              ).map((v) => (
                <option key={v} value={v} />
              ))}
            </datalist>
            {relation("Associated goal", "goal_id", ["goal"])}
            {relation("Depends on task", "depends_on", ["task"])}
          </>
        )}
        {scheduled && (
          <>
            <label>
              Frequency
              <select
                value={form.frequency}
                onChange={(e) => {
                  const frequency = e.target.value;
                  setForm({ ...form, frequency, days: frequency === "daily" ? [] : [form.days?.[0] ?? 0] });
                }}
              >
                <option value="daily">Daily</option>
                <option value="weekly">Weekly</option>
                <option value="selected">Selected days</option>
              </select>
            </label>
            {form.frequency !== "daily" && (
              <fieldset className="goal-days">
                <legend>Weekdays</legend>
                {weekdays.map((day, index) => (
                  <label key={day}>
                    <input
                      type={form.frequency === "weekly" ? "radio" : "checkbox"}
                      name="weekday"
                      checked={form.days?.includes(index) ?? false}
                      onChange={(e) =>
                        change(
                          "days",
                          form.frequency === "weekly"
                            ? [index]
                            : e.target.checked
                              ? [...(form.days ?? []), index]
                              : form.days?.filter((n) => n !== index),
                        )
                      }
                    />
                    {day}
                  </label>
                ))}
              </fieldset>
            )}
            {input(
              kind === "habit" ? "Preferred time" : "Reminder time",
              "target_time",
              "time",
              kind === "reminder",
            )}
            {input("Timezone", "timezone", "text", true)}
          </>
        )}
        {kind === "reminder" && (
          <>
            {relation("Remind me about", "item_id", ["goal", "habit", "task"])}
            {select("Channel", "channel", ["workspace", "telegram"])}
            {input("Quiet hours start", "quiet_start", "time")}
            {input("Quiet hours end", "quiet_end", "time")}
            <label className="goal-check">
              <input
                type="checkbox"
                checked={form.enabled}
                onChange={(e) => change("enabled", e.target.checked)}
              />
              Enable reminder
            </label>
            {form.channel === "telegram" && (
              <label className="goal-check">
                <input
                  type="checkbox"
                  checked={form.include_title}
                  onChange={(e) => change("include_title", e.target.checked)}
                />
                Include the item title in Telegram messages
              </label>
            )}
          </>
        )}
        <div className="goal-actions">
          <button className="primary-button" type="submit">
            Save {kind}
          </button>
          <button type="button" onClick={onCancel}>
            Cancel
          </button>
        </div>
      </fieldset>
    </form>
  );
}
