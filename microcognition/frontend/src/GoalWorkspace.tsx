import { useCallback, useEffect, useRef, useState } from "react";
import { GoalEditor } from "./GoalEditor";
import {
  backendAddress,
  goalRequest,
  localDay,
  weekdays,
  zone,
  type Fields,
  type Item,
  type Kind,
  type Workspace,
} from "./goalClient";
import "./goals.css";

const tabs = {
  goal: "My Goals",
  habit: "My Habits",
  task: "My To-Do List",
  explore: "Explore Goals",
  reminder: "Reminders",
};
type Tab = keyof typeof tabs;
type Editor = { kind: Kind; initial: Fields; id?: string; revision?: number };
const label = (s: string) => s.replaceAll("_", " ");

function details(item: Item, items: Item[]) {
  const name = (id?: string | null) => items.find((i) => i.id === id)?.title;
  switch (item.kind) {
    case "goal":
      return [
        item.category,
        item.status,
        item.priority + " priority",
        item.progress + "%",
        item.tasks_total ? item.tasks_done + "/" + item.tasks_total + " tasks complete" : "",
        item.deadline && "Due " + item.deadline,
      ];
    case "task":
      return [
        item.list_name,
        item.completed ? "Completed" : "Open",
        item.priority + " priority",
        item.deadline && "Due " + item.deadline,
        name(item.goal_id),
        item.depends_on && "After " + name(item.depends_on),
      ];
    default:
      return [
        item.frequency === "daily" ? "Daily" : item.days?.map((d) => weekdays[d]).join(", "),
        item.target_time,
        item.timezone,
        item.kind === "habit"
          ? item.history?.length + " completions"
          : [item.enabled ? "Enabled" : "Disabled", item.channel, name(item.item_id)]
              .filter(Boolean)
              .join(" · "),
      ];
  }
}

export function GoalWorkspace({ onBack }: { onBack: () => void }) {
  const [tab, setTab] = useState<Tab>("goal");
  const [data, setData] = useState<Workspace | null>(null);
  const [editor, setEditor] = useState<Editor | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [category, setCategory] = useState("");
  const [list, setList] = useState("");
  const [focus, setFocus] = useState("");
  const [question, setQuestion] = useState("");
  const [link, setLink] = useState("");
  const [prefs, setPrefs] = useState<string | null>(null);
  const sequence = useRef(0);
  const locked = useRef(false);
  const refresh = useCallback(async () => {
    const generation = ++sequence.current;
    const next = await goalRequest<Workspace>("");
    if (generation === sequence.current) setData(next);
  }, []);
  useEffect(() => {
    void refresh().catch((e) => setError(e.message));
    return () => {
      sequence.current++;
    };
  }, [refresh]);
  useEffect(() => {
    if (tab !== "reminder") return;
    const timer = setInterval(() => {
      if (!locked.current) void refresh().catch((e) => setError(e.message));
    }, 5000);
    return () => clearInterval(timer);
  }, [tab, refresh]);
  async function act(fn: () => Promise<unknown>) {
    if (locked.current) return;
    locked.current = true;
    setBusy(true);
    setError("");
    try {
      await fn();
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      locked.current = false;
      setBusy(false);
    }
  }
  async function change(
    operation: string,
    values: Partial<Fields>,
    item?: { id?: string; revision?: number },
  ) {
    const payload = { operation, values, id: item?.id, revision: item?.revision };
    const key = "mc-pending-goal:" + backendAddress();
    const signature = JSON.stringify(payload);
    const prior = sessionStorage.getItem(key);
    const pending = prior && JSON.parse(prior);
    const request_id = pending?.signature === signature ? pending.id : crypto.randomUUID();
    sessionStorage.setItem(key, JSON.stringify({ signature, id: request_id }));
    await goalRequest("/commands", { ...payload, request_id, confirmed: true });
    sessionStorage.removeItem(key);
    setEditor(null);
  }
  function edit(item: Item) {
    const { id, revision, kind, history, tasks_done, tasks_total, ...initial } = item;
    setEditor({ id, revision, kind, initial });
  }
  const selectedCategory = category || Object.keys(data?.presets ?? {})[0];
  const items = data?.items ?? [];
  const visible = items.filter((i) => i.kind === tab && (tab !== "task" || !list || i.list_name === list));
  return (
    <main className="cognitive goal-page">
      <header>
        <button type="button" className="back-button" disabled={busy} onClick={onBack}>
          Back
        </button>
        <h1>Help Me Set Goals</h1>
      </header>
      <nav aria-label="Goal management">
        {(Object.keys(tabs) as Tab[]).map((k) => (
          <button
            key={k}
            aria-pressed={tab === k}
            disabled={busy}
            onClick={() => {
              setTab(k);
              setEditor(null);
              setError("");
            }}
          >
            {tabs[k]}
          </button>
        ))}
      </nav>
      {error && (
        <div role="alert">
          {error}{" "}
          <button disabled={busy} onClick={() => void act(async () => {})}>
            Refresh
          </button>
        </div>
      )}
      {!data && !error && <p role="status">Loading your workspace…</p>}
      {data && (
        <section aria-label={tabs[tab]}>
          <h2>{tabs[tab]}</h2>
          {tab !== "explore" && (
            <>
              {!editor && (
                <button disabled={busy} onClick={() => setEditor({ kind: tab, initial: { title: "" } })}>
                  Add {tab}
                </button>
              )}
              {editor && (
                <GoalEditor
                  key={editor.id ?? "new"}
                  {...editor}
                  data={data}
                  busy={busy}
                  onCancel={() => setEditor(null)}
                  onSave={(values) =>
                    void act(() => change((editor.id ? "update_" : "create_") + editor.kind, values, editor))
                  }
                />
              )}
              {tab === "task" && (
                <label>
                  Show list
                  <select value={list} onChange={(e) => setList(e.target.value)}>
                    <option value="">All lists</option>
                    {Array.from(new Set(items.filter((i) => i.kind === "task").map((i) => i.list_name))).map(
                      (v) => (
                        <option key={v}>{v}</option>
                      ),
                    )}
                  </select>
                </label>
              )}
              {!visible.length && (
                <p>{tab === "task" && list ? "This list is empty." : "No " + tab + "s yet."}</p>
              )}
              <ul className="goal-items">
                {visible.map((i) => (
                  <li key={i.id}>
                    <h3>{i.title}</h3>
                    <p>{details(i, items).filter(Boolean).join(" · ")}</p>
                    {i.description && <p>{i.description}</p>}
                    {i.kind === "habit" && !!i.history?.length && (
                      <details>
                        <summary>Completion history</summary>
                        {i.history.join(", ")}
                      </details>
                    )}
                    <div className="goal-actions">
                      {i.kind === "habit" && (
                        <button
                          disabled={busy || i.history?.includes(localDay(i.timezone ?? "UTC"))}
                          onClick={() => void act(() => change("complete_habit", {}, i))}
                        >
                          Complete today
                        </button>
                      )}
                      {i.kind === "task" && (
                        <button
                          disabled={busy}
                          onClick={() =>
                            void act(() =>
                              i.completed
                                ? change("update_task", { completed: false }, i)
                                : change("complete_task", {}, i),
                            )
                          }
                        >
                          {i.completed ? "Reopen" : "Complete"}
                        </button>
                      )}
                      {i.kind === "goal" && (
                        <button
                          disabled={busy}
                          onClick={() => {
                            setTab("task");
                            setEditor({ kind: "task", initial: { title: "", goal_id: i.id } });
                          }}
                        >
                          Add subtask
                        </button>
                      )}
                      <button disabled={busy} onClick={() => edit(i)}>
                        Edit
                      </button>
                      <button
                        disabled={busy}
                        onClick={() => {
                          if (window.confirm("Delete “" + i.title + "”?"))
                            void act(() => change("delete_" + i.kind, {}, i));
                        }}
                      >
                        Delete
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            </>
          )}
          {tab === "explore" && (
            <>
              <label>
                Category
                <select value={selectedCategory} onChange={(e) => setCategory(e.target.value)}>
                  {Object.keys(data.presets).map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
              </label>
              <div className="goal-actions">
                {data.presets[selectedCategory]?.map((preset) => (
                  <button
                    key={preset.values.title}
                    onClick={() => {
                      setTab(preset.kind);
                      setEditor({ kind: preset.kind, initial: preset.values });
                    }}
                  >
                    {preset.values.title}
                  </button>
                ))}
              </div>
              <h3>Discuss your goals</h3>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void act(async () => {
                    await goalRequest("/discuss", { text: question, focus: focus || null, timezone: zone() });
                    setQuestion("");
                  });
                }}
              >
                <label>
                  Discuss a specific item
                  <select value={focus} onChange={(e) => setFocus(e.target.value)}>
                    <option value="">Whole workspace</option>
                    {items
                      .filter((i) => i.kind !== "reminder")
                      .map((i) => (
                        <option key={i.id} value={i.id}>
                          {i.title}
                        </option>
                      ))}
                  </select>
                </label>
                <label>
                  Ask Micro
                  <textarea
                    required
                    maxLength={1600}
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    placeholder="What do I need to do today?"
                  />
                </label>
                <button disabled={busy || !question.trim()}>{busy ? "Working…" : "Ask Micro"}</button>
              </form>
              {data.history.length > 0 && (
                <div role="log" aria-label="Goal discussion">
                  {data.history.map((m, index) => (
                    <p className="goal-answer" key={index}>
                      <strong>{m.role === "user" ? "You" : "Micro"}</strong>
                      <br />
                      {m.content}
                    </p>
                  ))}
                </div>
              )}
              {data.proposals.length > 0 && (
                <>
                  <h3>Awaiting approval</h3>
                  <ul className="goal-items">
                    {data.proposals.map((p) => (
                      <li key={p.id}>
                        <strong>
                          {label(p.edit.operation)} {items.find((i) => i.id === p.edit.id)?.title}
                        </strong>
                        <dl>
                          {Object.entries(p.edit.values).map(([key, v]) => (
                            <div key={key}>
                              <dt>{label(key)}</dt>
                              <dd>
                                {key === "goal_id"
                                  ? (items.find((i) => i.id === v)?.title ?? "Removed goal")
                                  : key === "days" && Array.isArray(v)
                                    ? v.map((n) => weekdays[n]).join(", ")
                                    : String(v)}
                              </dd>
                            </div>
                          ))}
                        </dl>
                        {p.notes.map((n) => (
                          <p key={n}>{n}</p>
                        ))}
                        <div className="goal-actions">
                          {(["approve", "dismiss"] as const).map((decision) => (
                            <button
                              key={decision}
                              disabled={busy}
                              onClick={() => void act(() => goalRequest("/proposals/" + p.id, { decision }))}
                            >
                              {decision === "approve" ? "Approve" : "Dismiss"}
                            </button>
                          ))}
                        </div>
                      </li>
                    ))}
                  </ul>
                </>
              )}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void act(async () => {
                    await goalRequest("/preferences", { preferences: prefs ?? data.preferences });
                    setPrefs(null);
                  });
                }}
              >
                <label>
                  Planning preferences
                  <textarea
                    maxLength={600}
                    value={prefs ?? data.preferences}
                    placeholder="For example, keep evenings free."
                    onChange={(e) => setPrefs(e.target.value)}
                  />
                </label>
                <button disabled={busy || prefs === null}>Save preferences</button>
              </form>
            </>
          )}
          {tab === "reminder" && (
            <>
              <h3>Telegram</h3>
              {data.telegram.available || data.telegram.connected ? (
                <div className="goal-actions">
                  {data.telegram.connected ? (
                    <>
                      <span>Connected</span>
                      <button
                        disabled={busy}
                        onClick={() =>
                          void act(async () => {
                            await goalRequest("/telegram", undefined, "DELETE");
                            setLink("");
                          })
                        }
                      >
                        Disconnect Telegram
                      </button>
                    </>
                  ) : (
                    <>
                      <button
                        disabled={busy}
                        onClick={() =>
                          void act(async () => {
                            setLink((await goalRequest<{ url: string }>("/telegram/link", {})).url);
                          })
                        }
                      >
                        Connect Telegram
                      </button>
                      {link && (
                        <a href={link} target="_blank" rel="noreferrer">
                          Open the bot and press Start (valid for 10 minutes)
                        </a>
                      )}
                    </>
                  )}
                </div>
              ) : (
                <p>
                  {backendAddress() ? "Workspace reminders are available. To connect Telegram, configure the bot token on the backend." : "Workspace reminders are checked while the app is open. Telegram delivery requires the native service."}
                </p>
              )}
              <h3>Recent reminders</h3>
              {data.deliveries.length ? (
                <ul>
                  {data.deliveries.map((d) => (
                    <li key={d.id + d.day}>
                      {d.day} · {d.channel} · {d.status} ·{" "}
                      {d.message || items.find((i) => i.id === d.id)?.title}
                    </li>
                  ))}
                </ul>
              ) : (
                <p>No deliveries yet.</p>
              )}
            </>
          )}
        </section>
      )}
    </main>
  );
}
