import { useState } from "react";
import type { FormOptions } from "./localProvider";
import { Segmented } from "./controls";
import {
  analysisRequest,
  emailRequest,
  type AnalysisKind,
  type EmailInput,
  type Length,
  type Mode,
} from "./workspace";

const LENGTHS = ["Short", "Medium", "Detailed"] as const;
const TONES = ["Formal", "Warm", "Direct", "Persuasive"] as const;
const KINDS = ["Summary", "Key takeaways", "Action items"] as const;

export function TaskForm({
  mode,
  ready,
  busy,
  send,
  onOpenDataset,
}: {
  mode: Mode;
  ready: boolean;
  busy: boolean;
  send: (text: string, form: FormOptions) => Promise<void>;
  onOpenDataset?: () => void;
}) {
  const [email, setEmail] = useState<EmailInput>({
    kind: "new",
    to: "",
    from: "",
    subject: "",
    context: "",
    points: "",
    tone: "Formal",
    length: "Medium",
  });
  const [source, setSource] = useState("");
  const [focus, setFocus] = useState("");
  const [analysisKind, setAnalysisKind] = useState<AnalysisKind>("Summary");
  const [analysisLength, setAnalysisLength] = useState<Length>("Medium");
  function changeEmail<K extends keyof EmailInput>(
    key: K,
    value: EmailInput[K],
  ) {
    setEmail((previous) => ({ ...previous, [key]: value }));
  }

  function setComposerMode(kind: "new" | "reply") {
    setEmail((previous) => ({
      ...previous,
      kind,
      subject:
        kind === "reply" &&
        previous.subject.trim() &&
        !/^re:/i.test(previous.subject)
          ? `Re: ${previous.subject}`
          : kind === "new"
            ? previous.subject.replace(/^Re:\s*/i, "")
            : previous.subject,
    }));
  }

  const canEmail = !!(email.points.trim() || email.context.trim());

  async function runTool(kind: "email" | "analyze") {
    const request =
      kind === "email"
        ? emailRequest(email)
        : analysisRequest(source, focus, analysisKind, analysisLength);
    await send(request.prompt, kind === "email"
      ? { mode: kind, tone: email.tone, length: email.length }
      : { mode: kind, kind: analysisKind, length: analysisLength });
  }

  if (mode === "chat") return null;
  return (
    <section className="task-form" key={mode}>
      <header className="task-heading">
        <h2>{mode === "email" ? "Email composer" : "Analyze a document"}</h2>
        {mode === "analyze" && onOpenDataset && (
          <button
            type="button"
            className="small-button"
            disabled={busy}
            onClick={onOpenDataset}
          >
            PDF-to-Dataset →
          </button>
        )}
        {mode === "email" && (
          <Segmented
            label="Email mode"
            options={["New Email", "Reply to Thread"] as const}
            value={email.kind === "new" ? "New Email" : "Reply to Thread"}
            disabled={busy}
            onChange={(value) => setComposerMode(value === "New Email" ? "new" : "reply")}
          />
        )}
      </header>
      {mode === "email" ? (
        <form
          className="input-column"
          onSubmit={(event) => {
            event.preventDefault();
            void runTool("email");
          }}
        >
          <fieldset disabled={busy}>
            <div className="field-row">
              <label htmlFor="input-to">
                To
                <input
                  id="input-to"
                  value={email.to}
                  onChange={(e) => changeEmail("to", e.target.value)}
                  placeholder="Name or team"
                />
              </label>
              <label htmlFor="input-from">
                From
                <input
                  id="input-from"
                  value={email.from}
                  onChange={(e) => changeEmail("from", e.target.value)}
                  placeholder="Your name or sign-off"
                />
              </label>
            </div>
            <label htmlFor="input-subject">
              Subject
              <input
                id="input-subject"
                value={email.subject}
                onChange={(e) => changeEmail("subject", e.target.value)}
                placeholder={
                  email.kind === "reply"
                    ? "Re: Previous thread subject"
                    : "e.g. Project update"
                }
              />
            </label>
            <div className="email-notes">
              <label htmlFor="email-context">
                {email.kind === "reply" ? "Previous email or thread" : "Background (optional)"}
                <textarea id="email-context" rows={2} value={email.context}
                  onChange={(event) => changeEmail("context", event.target.value)} />
              </label>
              <label htmlFor="input-points">
                Intent &amp; Key Points
                <textarea
                  id="input-points"
                  rows={2}
                  value={email.points}
                  onChange={(e) => changeEmail("points", e.target.value)}
                  placeholder="Outline what you need to communicate, ask, or confirm…"
                />
              </label>
            </div>
            <div className="preferences">
              <label>
                Tone
                <select aria-label="Tone" value={email.tone} onChange={(event) => changeEmail("tone", event.target.value as EmailInput["tone"])}>
                  {TONES.map((option) => <option key={option}>{option}</option>)}
                </select>
              </label>
              <label>
                Length
                <select aria-label="Length" value={email.length} onChange={(event) => changeEmail("length", event.target.value as Length)}>
                  {LENGTHS.map((option) => <option key={option}>{option}</option>)}
                </select>
              </label>
            </div>
          </fieldset>
            <button
              className="primary-button full-width"
              type="submit"
              disabled={!ready || busy || !canEmail}
            >
              {busy ? "Drafting…" : "Draft email"}
            </button>
        </form>
      ) : (
        <form
          className="input-column"
          onSubmit={(event) => {
            event.preventDefault();
            void runTool("analyze");
          }}
        >
          <fieldset disabled={busy}>
            <label htmlFor="source-text">
              Source text
              <textarea
                id="source-text"
                className="source-text"
                rows={5}
                value={source}
                onChange={(event) => setSource(event.target.value)}
                placeholder="Paste notes, an article, or text you’d like to understand…"
              />
            </label>
            <label htmlFor="analysis-focus">
              Focus <span className="optional">Optional</span>
              <input
                id="analysis-focus"
                value={focus}
                onChange={(event) => setFocus(event.target.value)}
                placeholder="e.g. Decisions, risks, or what to do next"
              />
            </label>
            <div className="analysis-options">
              <div>
                <span className="field-label">What would you like?</span>
                <Segmented
                  label="Analysis type"
                  options={KINDS}
                  value={analysisKind}
                  onChange={setAnalysisKind}
                />
              </div>
              <div className="analysis-length">
                <span className="field-label">Length</span>
                <Segmented
                  label="Analysis length"
                  options={LENGTHS}
                  value={analysisLength}
                  onChange={setAnalysisLength}
                />
              </div>
            </div>
          </fieldset>
            <button
              className="primary-button full-width"
              type="submit"
              disabled={!ready || busy || !source.trim()}
            >
              {busy ? "Analyzing…" : "Analyze"}
            </button>
        </form>
      )}
    </section>
  );
}
