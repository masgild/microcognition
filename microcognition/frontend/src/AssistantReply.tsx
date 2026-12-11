import { useEffect, useState } from "react";
import Markdown from "react-markdown";
import { CopyButton } from "./controls";
import { parseEmail } from "./workspace";
import type { HistoryItem } from "./localProvider";

export function AssistantReply({
  message,
  onRegenerate,
  busy = false,
  ready = true,
  animate = false,
}: {
  message: HistoryItem;
  onRegenerate?: () => void;
  busy?: boolean;
  ready?: boolean;
  animate?: boolean;
}) {
  const [edit, setEdit] = useState(false);
  const [draft, setDraft] = useState(() => parseEmail(message.content));
  const [analysis, setAnalysis] = useState(message.content);
  const email = message.mode === "email";
  const content =
    email && edit
      ? (draft.subject ? `Subject: ${draft.subject}\n\n` : "") + draft.body
      : message.mode === "analyze"
        ? analysis
        : message.content;
  const [typedCount, setTypedCount] = useState(() =>
    animate && message.mode === "chat" && message.content ? 1 : message.content.length,
  );
  useEffect(() => {
    if (!animate || edit || message.mode !== "chat") {
      setTypedCount(content.length);
      return;
    }
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) {
      setTypedCount(content.length);
      return;
    }
    setTypedCount(content.length > 0 ? 1 : 0);
    const step = Math.max(1, Math.ceil(content.length / 65));
    const timer = window.setInterval(() => {
      setTypedCount((prev) => {
        const next = Math.min(content.length, prev + step);
        if (next >= content.length) window.clearInterval(timer);
        return next;
      });
    }, 16);
    return () => window.clearInterval(timer);
  }, [animate, edit, message.mode, content]);
  const isTypingOut =
    animate && !edit && message.mode === "chat" && typedCount < content.length;
  const visibleContent = isTypingOut ? content.slice(0, typedCount) : content;
  return (
    <>
      <div className="reply-content">
        {edit && email ? (
          <>
            <label>
              Draft subject
              <input
                value={draft.subject}
                onChange={(e) => setDraft({ ...draft, subject: e.target.value })}
              />
            </label>
            <label>
              Draft body
              <textarea
                rows={7}
                value={draft.body}
                onChange={(e) => setDraft({ ...draft, body: e.target.value })}
              />
            </label>
          </>
        ) : edit ? (
          <label>
            Analysis output
            <textarea
              rows={7}
              value={analysis}
              onChange={(e) => setAnalysis(e.target.value)}
            />
          </label>
        ) : (
          <div className="markdown">
            <Markdown
              components={{
                a: ({ children, ...props }) => (
                  <a {...props} target="_blank" rel="noreferrer">
                    {children}
                  </a>
                ),
                img: ({ alt }) => <span>{alt || "Image"}</span>,
              }}
            >
              {visibleContent}
            </Markdown>
            {isTypingOut && <span className="typing-caret" aria-hidden="true" />}
          </div>
        )}
        {message.source && (
          <p>
            <a href={message.source} target="_blank" rel="noreferrer">
              Read the supporting source
            </a>
          </p>
        )}
        {message.mode === "analyze" && !message.source && (
          <small>Factual claims have not been independently verified.</small>
        )}
      </div>
      {message.mode !== "chat" && (
        <div className="message-actions">
          {email && edit && (
            <>
              <CopyButton text={draft.subject} label="Copy subject" />
              <CopyButton text={draft.body} label="Copy body" />
            </>
          )}
          {email && onRegenerate && (
            <button
              type="button"
              disabled={busy || !ready}
              onClick={() => {
                setEdit(false);
                onRegenerate();
              }}
            >
              Regenerate
            </button>
          )}
          {!edit && (
            <button type="button" onClick={() => setEdit(true)}>
              {email ? "Edit draft" : "Edit analysis"}
            </button>
          )}
          <CopyButton text={content} label="Copy" />
        </div>
      )}
    </>
  );
}
