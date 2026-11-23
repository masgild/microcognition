import { chatHistories } from "./browser/chatHistory";
import { Settings as SettingsIcon } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { MODE_LABELS, ModeIcon } from "./controls";
import {
  BackendUnavailable,
  localProvider,
  type FormOptions,
  type HistoryItem,
  type Metadata,
  type Run,
  type Settings,
} from "./localProvider";
import type { Mode } from "./workspace";

import { GoalWorkspace } from "./GoalWorkspace";
import { backendAddress } from "./goalClient";
import { ModelGate } from "./ModelGate";
import { BinaryLogo } from "./BinaryLogo";
import { DatasetWorkspace } from "./DatasetWorkspace";
import { TaskForm } from "./TaskForm";
import { AssistantReply } from "./AssistantReply";
import { MicroMascot } from "./MicroMascot";
import { CONVERSATION_ENDED_MESSAGE, isHarmfulRequest } from "./safety";
import { readChats } from "./storage";

function conversationId(browser: boolean) {
  const key = "mc-local-conversation";
  const saved = localStorage.getItem(key);
  if (saved && /^[a-f0-9-]{36}$/i.test(saved)) return saved;
  const id = crypto.randomUUID();
  localStorage.setItem(key, id);
  if (browser) chatHistories.set(id, []);
  return id;
}

const modes: Mode[] = ["email", "chat", "analyze", "dataset"];
const components = ["Orchestrator", "Interpreter", "Evaluator", "Generator"];
const labels: Record<string, string> = {
  max_iterations: "Controller iterations",
  max_interpretations: "Interpretation attempts",
  max_evaluations: "Evaluations",
  max_generations: "Generation attempts",
  cpu_threads: "CPU threads",
  max_processing_seconds: "Time limit (seconds)",
  orchestrator_max_tokens: "Controller token limit",
  orchestrator_temperature: "Controller temperature",
  generator_temperature: "Generator temperature",
  generator_max_tokens: "Generator token limit",
};

export default function App() {
  const [endpoint, setEndpoint] = useState(backendAddress);
  function connect(address: string) {
    sessionStorage.setItem("mc-inference-origin", address);
    setEndpoint(address);
  }
  const [home, setHome] = useState(true);
  const [goals, setGoals] = useState(false);
  const [visited, setVisited] = useState(false);
  const [mode, setMode] = useState<Mode>("chat");
  const homeButtons = useRef<HTMLDivElement>(null);

  function openMode(next: Mode) {
    setMode(next);
    setVisited(true);
    setHome(false);
  }

  function returnHome() {
    setGoals(false);
    setHome(true);
    requestAnimationFrame(() => homeButtons.current?.querySelector<HTMLButtonElement>("button")?.focus());
  }

  return (
    <>
      <main className="home" aria-label="Workspace" hidden={!home}>
        <div className="home-content">
          <BinaryLogo />
          <ModelGate key={endpoint} endpoint={endpoint} active={home} onConnect={connect}>
            <div className="home-modes" ref={homeButtons}>
              {modes.map((item) => (
                <button
                  key={item}
                  className={`mode-button mode-${item}`}
                  onClick={() => openMode(item)}
                >
                  <ModeIcon mode={item} size={12} pixel />
                  <span>{MODE_LABELS[item]}</span>
                </button>
              ))}
              <button className="mode-button" onClick={() => { setGoals(true); setHome(false); }}>
                <span>Help Me Set Goals</span>
              </button>
            </div>
          </ModelGate>
        </div>
      </main>
      {goals && <GoalWorkspace onBack={returnHome} />}
      {visited && <ToolWorkspace endpoint={endpoint} onConnect={connect} mode={mode} hidden={home || goals} onBack={returnHome} />}
    </>
  );
}

function ToolWorkspace({ mode, hidden, onBack, endpoint, onConnect }: {
  mode: Mode; hidden: boolean; onBack: () => void; endpoint: string; onConnect: (address: string) => void;
}) {
  const [id] = useState(() => conversationId(!endpoint));
  const [legacyChats] = useState(() => readChats().chats);
  const dialog = useRef<HTMLDialogElement>(null);
  const endedDialog = useRef<HTMLDialogElement>(null);
  const [utility, setUtility] = useState<"settings" | "inspection" | "archive">("settings");
  const [archiveId, setArchiveId] = useState("");
  const archive = legacyChats.find((chat) => chat.id === archiveId);
  function openUtility(view: typeof utility) {
    setUtility(view);
    dialog.current?.showModal();
  }

  const [focused, setFocused] = useState(false);
  const [address, setAddress] = useState(endpoint);
  useEffect(() => setAddress(endpoint), [endpoint]);
  const [browserProgress, setBrowserProgress] = useState("");
  const [streamText, setStreamText] = useState("");
  const [pendingUser, setPendingUser] = useState<string | null>(null);
  const streamedReply = useRef(false);
  useEffect(() => {
    const update = (e: Event) => setBrowserProgress((e as CustomEvent<string>).detail);
    const updateStream = (e: Event) => {
      const detail = (e as CustomEvent<string>).detail;
      if (detail) streamedReply.current = true;
      setStreamText(detail);
    };
    window.addEventListener("mc-browser-progress", update);
    window.addEventListener("mc-browser-stream", updateStream);
    return () => {
      window.removeEventListener("mc-browser-progress", update);
      window.removeEventListener("mc-browser-stream", updateStream);
    };
  }, []);
  const [attempt, setAttempt] = useState(0);
  const provider = useMemo(() => {
    try {
      return localProvider(endpoint);
    } catch {
      return null;
    }
  }, [endpoint]);
  const freshBrowserChat = useRef(!endpoint && chatHistories.get(id)?.length === 0);
  const [meta, setMeta] = useState<Metadata | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [drafts, setDrafts] = useState<Partial<Record<Mode, string>>>({});
  const text = drafts[mode] ?? "";
  const setText = (value: string) => setDrafts((previous) => ({ ...previous, [mode]: value }));
  const [run, setRun] = useState<Run | null>(null);
  const [error, setError] = useState("");
  const [settings, setSettings] = useState<Settings>({});
  const [decoding, setDecoding] = useState<Partial<Record<Mode, Settings>>>({});
  const [busy, setBusy] = useState(false);
  const [conversationEnded, setConversationEnded] = useState(false);
  const [compactedNotice, setCompactedNotice] = useState("");
  const [compactionCount, setCompactionCount] = useState(0);
  const [lastEmailInput, setLastEmailInput] = useState<{
    text: string;
    form?: FormOptions;
  } | null>(null);
  const [freshChatLength, setFreshChatLength] = useState<number | null>(null);
  const emailVariation = useRef(0);
  const controller = useRef<AbortController | null>(null);
  const log = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let live = true;
    if (endpoint) freshBrowserChat.current = false;
    const skipHistory = !endpoint && freshBrowserChat.current;
    setMeta(null);
    setError("");
    (async () => {
      if (!provider)
        throw new Error(
          endpoint
            ? "Enter a valid HTTP or HTTPS inference address in Settings."
            : "Connect your MicroCognition inference service in Settings to begin.",
        );
      const metadata = await provider.status();
      const dialogue = skipHistory ? undefined : await provider.history(id);
      if (live) {
        setMeta(metadata);
        if (dialogue) setHistory(dialogue.history);
        setSettings(metadata.defaults);
        if (dialogue) setConversationEnded(dialogue.status === "conversation_ended");
      }
    })().catch((err) => {
      if (live) setError(String(err.message));
    });
    return () => {
      live = false;
      controller.current?.abort();
    };
  }, [provider, endpoint, id, attempt]);
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [history, busy, mode, streamText, pendingUser]);
  useEffect(() => {
    if (!focused || hidden) return;
    const leaveFocus = (event: KeyboardEvent) => {
      if (event.key === "Escape") setFocused(false);
    };
    document.addEventListener("keydown", leaveFocus);
    return () => document.removeEventListener("keydown", leaveFocus);
  }, [focused, hidden]);
  function reportError(error: unknown) {
    if (error instanceof BackendUnavailable) setMeta(null);
    setError(error instanceof Error ? error.message : String(error));
  }

  async function resetConversation() {
    try {
      await provider?.clear(id);
      setHistory([]);
      setFreshChatLength(null);
      setRun(null);
      setError("");
      setConversationEnded(false);
      setCompactedNotice("");
      endedDialog.current?.close();
    } catch (e) {
      reportError(e);
    }
  }

  const chatReady = !!meta || (!endpoint && freshBrowserChat.current && mode === "chat");
  async function send(
    input = text,
    form?: FormOptions,
    options?: { regenerate?: boolean; variation?: number },
  ) {
    if (!provider || !input.trim() || !chatReady || controller.current || conversationEnded) return;
    const trimmed = input.trim();
    let effectiveSettings = settings;
    if (mode === "email" && meta) {
      const budgetKeys = [
        "max_iterations",
        "max_interpretations",
        "max_evaluations",
        "max_generations",
        "max_processing_seconds",
      ] as const;
      const resetPatch: Settings = {};
      for (const key of budgetKeys) {
        if (meta.defaults[key] !== undefined) {
          resetPatch[key] = meta.defaults[key];
        }
      }
      effectiveSettings = { ...settings, ...resetPatch };
      setSettings(effectiveSettings);
      setLastEmailInput({ text: input, form });
    }
    const ctl = new AbortController();
    controller.current = ctl;
    const isChatSend = mode === "chat" && input === text;
    if (isChatSend) {
      setPendingUser(trimmed);
      setText("");
    }
    streamedReply.current = false;
    setBusy(true);
    setStreamText("");
    setError("");
    setRun(null);
    try {
      const previous = history.at(-1);
      const result = await provider.turn(
        id,
        mode,
        trimmed,
        { ...effectiveSettings, ...decoding[mode] },
        ctl.signal,
        form,
        mode === "chat" && previous?.skill === "bootstrap"
          ? { ...options, soulRevision: previous.revision }
          : options,
      );
      setRun(result);
      if (result.status === "conversation_ended" || isHarmfulRequest(trimmed)) {
        const nextHistory =
          result.status === "conversation_ended"
            ? result.state.history
            : [
              ...history,
              { role: "user" as const, content: trimmed, mode },
              { role: "assistant" as const, content: CONVERSATION_ENDED_MESSAGE, mode },
            ];
        setHistory(nextHistory);
        if (mode === "chat") setFreshChatLength(nextHistory.length);
        if (input === text) setText("");
        setConversationEnded(true);
        endedDialog.current?.showModal();
      } else if (result.response) {
        setHistory(result.state.history);
        if (mode === "chat") {
          setFreshChatLength(streamedReply.current ? null : result.state.history.length);
          const compacted = [...(result.trace ?? [])]
            .reverse()
            .find((ev) => ev.event === "Context compacted");
          if (compacted && compacted.data && typeof compacted.data === "object") {
            const info = compacted.data as {
              compacted_messages?: number;
              tokens_before?: number;
              tokens_after?: number;
            };
            setCompactedNotice(
              `Context auto-compacted: summarized ${info.compacted_messages ?? "earlier"} messages (${info.tokens_before ?? "?"} → ${info.tokens_after ?? "?"} tokens).`,
            );
            setCompactionCount((c) => c + 1);
          } else {
            setCompactedNotice("");
          }
        }
        if (input === text) setText("");
      } else
        setError(
          `Turn ended: ${result.status.replaceAll("_", " ")}. Your input is available to retry.`,
        );
    } catch (e) {
      if (isHarmfulRequest(trimmed)) {
        const nextHistory = [
          ...history,
          { role: "user" as const, content: trimmed, mode },
          { role: "assistant" as const, content: CONVERSATION_ENDED_MESSAGE, mode },
        ];
        setHistory(nextHistory);
        if (input === text) setText("");
        setConversationEnded(true);
        endedDialog.current?.showModal();
      } else if (ctl.signal.aborted) {
        if (isChatSend) setText(trimmed);
        setError("Stopped.");
      } else {
        if (isChatSend) setText(trimmed);
        reportError(e);
      }
    } finally {
      controller.current = null;
      setBusy(false);
      setPendingUser(null);
      setStreamText("");
    }
  }
  const chatMessages = history.filter((message) => message.mode === "chat");
  const isChat = mode === "chat";
  const latestResult = (kind: Mode) =>
    history.filter((message) => message.mode === kind && message.role === "assistant").at(-1);

  return (
    <main className={`cognitive tool-page mode-${mode}${focused ? " focused" : ""}`} hidden={hidden}>
      <header className="tool-header">
        <button type="button" className="back-button" disabled={busy} onClick={() => { setFocused(false); onBack(); }}>
          <span aria-hidden="true">←</span> Back
        </button>
        <h1><ModeIcon mode={mode} size={16} pixel /> {MODE_LABELS[mode]}</h1>
        <div className="tool-header-actions">
          <span role="status">{browserProgress || (meta ? endpoint ? "Models ready" : "GPU · on device" : error ? "Backend unavailable" : endpoint ? "Connecting…" : "Opening browser workspace…")}</span>
          <button type="button" className="settings-button" aria-label="Settings" title="Settings" onClick={() => openUtility("settings")}>
            <SettingsIcon size={16} aria-hidden="true" />
          </button>
          <button type="button" className="focus-toggle" aria-label={focused ? "Exit focus" : "Focus mode"} aria-pressed={focused} onClick={() => setFocused(!focused)}>
            <span aria-hidden="true">{focused ? "↙" : "↗"}</span>
            <span className="focus-label">{focused ? "Exit focus" : "Focus mode"}</span>
          </button>
        </div>
      </header>
      <div className={isChat ? "chat-layout" : "editor-layout"}>
        {isChat && legacyChats.length > 0 && !focused && (
          <aside className="tool-options archive-list" aria-label="Saved browser chats">
            <h2>Saved browser chats</h2>
            {legacyChats.map((chat) => (
              <button key={chat.id} onClick={() => { setArchiveId(chat.id); openUtility("archive"); }}>
                {chat.title}
              </button>
            ))}
          </aside>
        )}
        <div className="tool-content has-task" hidden={isChat || mode === "dataset"}>
          <div className="tool-task" hidden={focused}>
            <TaskForm
              mode={mode === "dataset" ? "analyze" : mode}
              ready={!!meta}
              busy={busy}
              send={send}
              onOpenDataset={() => {
                // Accessible from analyze mode as well as landing page
                const btn = document.querySelector<HTMLButtonElement>(".mode-dataset");
                if (btn) btn.click();
              }}
            />
          </div>
          {(["email", "analyze"] as const).map((kind) => {
            const result = latestResult(kind);
            const title = kind === "email" ? "Email draft" : "Analysis result";
            const fallbackEmailPrompt = history
              .filter((m) => m.mode === "email" && m.role === "user")
              .at(-1)?.content;
            const emailSource =
              lastEmailInput ??
              (fallbackEmailPrompt ? { text: fallbackEmailPrompt } : null);
            return (
              <section key={kind} className="task-result" aria-label={title} hidden={mode !== kind}>
                <h2>{title}</h2>
                {busy && mode === kind && streamText ? (
                  <AssistantReply
                    key="streaming"
                    message={{ role: "assistant", content: streamText, mode: kind }}
                    busy={busy}
                    ready={!!meta}
                  />
                ) : result ? (
                  <AssistantReply
                    key={history.lastIndexOf(result)}
                    message={result}
                    busy={busy}
                    ready={!!meta}
                    onRegenerate={
                      kind === "email" && emailSource?.text
                        ? () => {
                          emailVariation.current += 1;
                          void send(emailSource.text, emailSource.form, {
                            regenerate: true,
                            variation: emailVariation.current,
                          });
                        }
                        : undefined
                    }
                  />
                ) : (
                  <p className="result-placeholder">
                    <ModeIcon mode={kind} size={24} pixel />
                    {kind === "email" ? "Your draft will appear here." : "Your analysis will appear here."}
                  </p>
                )}
                {busy && mode === kind && (
                  <div className="message-actions">
                    <span role="status">{kind === "email" ? "Drafting…" : "Analyzing…"}</span>
                    <button type="button" onClick={() => controller.current?.abort()}>Stop</button>
                  </div>
                )}
              </section>
            );
          })}
        </div>
        <div className="tool-content has-task" hidden={mode !== "dataset"}>
          <DatasetWorkspace
            id={id}
            provider={provider}
            ready={!!meta}
            settings={{ ...settings, ...decoding.dataset }}
            focused={focused}
            busy={busy}
            setBusy={setBusy}
            onError={reportError}
          />
        </div>
        {isChat && (
          <section className="chat-thread" aria-label="Chat conversation">
            {chatMessages.length > 0 && !focused && (
              <button
                className="clear-chat"
                type="button"
                disabled={busy}
                onClick={() => void resetConversation()}
              >
                Clear conversation
              </button>
            )}
            <div className="chat-scroll" ref={log} role="log" aria-label="Conversation history">
              <div className="chat-messages">
                {!chatMessages.length && !pendingUser && <h2 className="chat-empty">Start with a thought.</h2>}
                {chatMessages.map((message, index) => {
                  const historyIndex = history.indexOf(message);
                  const isFreshReply =
                    message.role === "assistant" &&
                    freshChatLength !== null &&
                    historyIndex === freshChatLength - 1;
                  return (
                    <article key={index}>
                      <strong>{message.role === "user" ? "You" : "Micro"}</strong>
                      {message.role === "assistant" ? (
                        <AssistantReply message={message} animate={isFreshReply} />
                      ) : (
                        <p>{message.content}</p>
                      )}
                    </article>
                  );
                })}
                {pendingUser && (
                  <article className="pending-user-message">
                    <strong>You</strong>
                    <p>{pendingUser}</p>
                  </article>
                )}
                {busy && (
                  streamText ? (
                    <article className="streaming-reply" aria-live="polite">
                      <strong>Micro</strong>
                      <AssistantReply message={{ role: "assistant", content: streamText, mode: "chat" }} />
                    </article>
                  ) : (
                    <div className="typing-indicator" role="status" aria-live="polite">
                      <strong>Micro</strong>
                      <span className="typing-text">
                        typing
                        <span className="typing-dots" aria-hidden="true">
                          <span>.</span>
                          <span>.</span>
                          <span>.</span>
                        </span>
                      </span>
                    </div>
                  )
                )}
              </div>
            </div>
            {compactedNotice && !conversationEnded && (
              <div className="chat-compacted-note" role="status">
                {compactedNotice}
              </div>
            )}
            {conversationEnded && (
              <div className="chat-ended-banner" role="alert">
                <span>{CONVERSATION_ENDED_MESSAGE}</span>
                <button type="button" onClick={() => void resetConversation()}>
                  Start new conversation
                </button>
              </div>
            )}
            <form className="chat-composer" onSubmit={(event) => { event.preventDefault(); void send(); }}>
              <textarea
                aria-label="Message"
                placeholder={
                  conversationEnded
                    ? "Conversation ended. Start a new conversation to continue."
                    : "Message MicroCognition…"
                }
                value={text}
                disabled={busy || conversationEnded}
                rows={2}
                onChange={(event) => setText(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    void send();
                  }
                }}
              />
              {busy ? (
                <button key="stop" type="button" onClick={(event) => { event.preventDefault(); controller.current?.abort(); }}>Stop</button>
              ) : (
                <button key="send" type="submit" disabled={!chatReady || !text.trim() || conversationEnded}>Send</button>
              )}
            </form>
          </section>
        )}
        {isChat && !hidden && !focused && (
          <MicroMascot
            busy={busy}
            ended={conversationEnded}
            compactedCount={compactionCount}
          />
        )}
      </div>
      {error && <div className="error-text" role="alert">{error}{" "}
        {!meta && endpoint && <button type="button" onClick={() => setAttempt((a) => a + 1)}>Reconnect</button>}
      </div>}
      <dialog className="utility-dialog" ref={dialog} aria-labelledby="utility-title">
        <header>
          <h2 id="utility-title">{utility === "settings" ? "Settings" : utility === "inspection" ? "Developer inspection" : archive?.title}</h2>
          <button type="button" onClick={() => dialog.current?.close()}>Close</button>
        </header>
        {utility === "settings" && (
          <>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (address !== endpoint) {
                  setHistory([]);
                  setRun(null);
                }
                onConnect(address);
                setAttempt((a) => a + 1);
              }}
            >
              <label>
                Inference backend
                <input
                  type="url"
                  placeholder="https://your-inference-service.example"
                  value={address}
                  onChange={(e) => setAddress(e.target.value)}
                />
              </label>
              <button disabled={busy}>Connect</button>
              {!endpoint && <p>Leave empty to use the models on this device.</p>}
            </form>
            {meta && (
              <fieldset disabled={busy} className="control-settings">
                {Object.entries(labels).filter(([key]) => endpoint || key !== "cpu_threads").map(([key, label]) => {
                  const generator = key.startsWith("generator_");
                  const value = generator
                    ? (decoding[mode]?.[key] ??
                      (key.endsWith("temperature")
                        ? meta.policies[mode].temperature
                        : meta.policies[mode].max_tokens))
                    : settings[key];
                  return (
                    <label key={key}>
                      {label}
                      <input
                        type="number"
                        step={key.includes("temperature") ? 0.1 : 1}
                        value={value ?? ""}
                        onChange={(e) => {
                          const v = e.target.valueAsNumber;
                          if (Number.isFinite(v))
                            generator
                              ? setDecoding((d) => ({
                                ...d,
                                [mode]: { ...d[mode], [key]: v },
                              }))
                              : setSettings((s) => ({ ...s, [key]: v }));
                        }}
                      />
                    </label>
                  );
                })}
              </fieldset>
            )}
            <button type="button" onClick={() => setUtility("inspection")}>Developer inspection</button>
          </>
        )}
        {utility === "inspection" && (
          <>
            {run && run.state.active_mode === mode ? (
              <>
                <p>
                  {run.status} · {Math.round(run.elapsed_ms)} ms ·{" "}
                  {run.state.current_objective}
                </p>
                <p>
                  {run.state.iterations} iterations · {run.counts.controller_calls}{" "}
                  controller calls · {run.counts.evaluations} evaluations ·{" "}
                  {run.counts.generations} generation attempts
                </p>
                {components.map((component) => (
                  <section key={component}>
                    <h2>{component}</h2>
                    <pre>
                      {JSON.stringify(
                        run.trace.filter((e) => e.component === component),
                        null,
                        2,
                      )}
                    </pre>
                  </section>
                ))}
                <h2>Execution timeline</h2>
                <ol>
                  {run.trace.map((e, i) => (
                    <li key={i}>
                      +{e.elapsed_ms.toFixed(1)} ms · {e.component} · {e.event}
                    </li>
                  ))}
                </ol>
              </>
            ) : (
              <p>Run a turn to inspect its decisions and measurements.</p>
            )}
          </>
        )}
        {utility === "archive" && archive?.messages.map((message) => (
          <article key={message.id}>
            <strong>{message.role === "user" ? "You" : "MicroCognition"}</strong>
            <p>{message.content}</p>
          </article>
        ))}
      </dialog>
      <dialog className="utility-dialog ended-dialog" ref={endedDialog} aria-labelledby="ended-title">
        <header>
          <h2 id="ended-title">Conversation ended</h2>
          <button type="button" onClick={() => endedDialog.current?.close()}>Close</button>
        </header>
        <p>{CONVERSATION_ENDED_MESSAGE}</p>
        <div className="ended-actions">
          <button type="button" className="primary-button" onClick={() => void resetConversation()}>
            Start new conversation
          </button>
          <button type="button" onClick={() => endedDialog.current?.close()}>
            Close
          </button>
        </div>
      </dialog>
    </main>
  );
}
