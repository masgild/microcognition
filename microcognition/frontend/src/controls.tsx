import { useEffect, useState } from "react";
import {
  Check,
  ChevronDown,
  Database,
  Mail,
  MessageCircle,
  Search,
} from "lucide-react";
import type { Mode } from "./workspace";

export const MODE_LABELS: Record<Mode, string> = {
  email: "Write emails",
  chat: "Chat",
  analyze: "Analyze",
  dataset: "Create dataset",
};

export function ModeIcon({ mode, size = 18, pixel = false }: { mode: Mode; size?: number; pixel?: boolean }) {
  if (pixel) {
    return (
      <svg width={size} height={size} viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1" shapeRendering="crispEdges" aria-hidden="true">
        {mode === "email" ? (
          <>
            <rect x="1.5" y="2.5" width="9" height="7" />
            <path d="m2 3 4 3 4-3M2 9l3-3m2 0 3 3" />
          </>
        ) : mode === "chat" ? (
          <>
            <path d="M1.5 1.5h9v6h-5l-2 2v-2h-2z" />
            <path d="M3 3.5h6M3 5.5h4" />
          </>
        ) : mode === "dataset" ? (
          <>
            <rect x="2" y="1.5" width="8" height="2.5" />
            <rect x="2" y="4.75" width="8" height="2.5" />
            <rect x="2" y="8" width="8" height="2.5" />
          </>
        ) : (
          <path d="M1 10.5h10M3.5 10V7m3 3V4m3 6V1" />
        )}
      </svg>
    );
  }
  const Icon = { email: Mail, chat: MessageCircle, analyze: Search, dataset: Database }[mode];
  return <Icon size={size} strokeWidth={1.7} aria-hidden="true" />;
}

export function CopyButton({ text, label }: { text: string; label: string }) {
  const [status, setStatus] = useState<"idle" | "copied" | "error">("idle");
  useEffect(() => {
    if (status === "idle") return;
    const timer = setTimeout(() => setStatus("idle"), 1800);
    return () => clearTimeout(timer);
  }, [status]);
  return (
    <button
      type="button"
      className="small-button"
      disabled={!text.trim()}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setStatus("copied");
        } catch {
          setStatus("error");
        }
      }}
      aria-label={status === "copied" ? `${label} copied` : label}
    >
      {status === "copied" && <Check size={12} />}
      {status === "copied"
        ? "Copied"
        : status === "error"
          ? "Select text to copy"
          : label}
    </button>
  );
}

export function Segmented<T extends string>({
  label,
  options,
  value,
  onChange,
  disabled = false,
}: {
  label: string;
  options: readonly T[];
  value: T;
  onChange: (value: T) => void;
  disabled?: boolean;
}) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          type="button"
          key={option}
          aria-pressed={value === option}
          disabled={disabled}
          onClick={() => onChange(option)}
        >
          {option}
        </button>
      ))}
    </div>
  );
}

export function ContextToggle({
  open,
  onClick,
  reply,
}: {
  open: boolean;
  onClick: () => void;
  reply: boolean;
}) {
  return (
    <button
      type="button"
      className="context-toggle"
      onClick={onClick}
      aria-expanded={open}
      aria-controls="email-context"
    >
      <span>
        Previous Email / Thread Context{" "}
        <small className={reply ? "recommended" : ""}>
          {reply ? "Recommended" : "Optional"}
        </small>
      </span>
      <ChevronDown size={16} className={open ? "rotated" : ""} />
    </button>
  );
}

