export type Kind = "goal" | "habit" | "task" | "reminder";
export type Fields = {
  title: string;
  category?: string;
  description?: string;
  deadline?: string | null;
  priority?: string;
  progress?: number;
  status?: string;
  list_name?: string;
  goal_id?: string | null;
  depends_on?: string | null;
  completed?: boolean;
  frequency?: string;
  days?: number[];
  timezone?: string;
  target_time?: string | null;
  enabled?: boolean;
  channel?: string;
  include_title?: boolean;
  item_id?: string | null;
  quiet_start?: string | null;
  quiet_end?: string | null;
};
export type Item = Fields & {
  id: string;
  revision: number;
  kind: Kind;
  history?: string[];
  tasks_done?: number;
  tasks_total?: number;
};
export type Proposal = {
  id: string;
  notes: string[];
  edit: {
    operation: string;
    id?: string;
    values: Partial<Fields>;
  };
};
export type Workspace = {
  history: { role: string; content: string }[];
  items: Item[];
  presets: Record<string, { kind: "goal" | "habit"; values: Fields }[]>;
  preferences: string;
  proposals: Proposal[];
  telegram: { connected: boolean; available: boolean };
  deliveries: { id: string; day: string; status: string; message: string; channel: string }[];
};

export function backendAddress(): string {
  const pages = import.meta.env.VITE_PAGES_BROWSER === "true" || location.hostname.endsWith(".github.io");
  return sessionStorage.getItem("mc-inference-origin") ?? (import.meta.env.VITE_BACKEND_URL || (pages ? "" : location.origin));
}

export async function goalRequest<T>(path: string, body?: unknown, method?: string): Promise<T> {
  const address = backendAddress();
  const base = new URL(address || location.origin);
  if (!["http:", "https:"].includes(base.protocol)) throw new Error("Invalid backend address.");
  if (!base.pathname.endsWith("/")) base.pathname += "/";
  const storageKey = "mc-goal-key:" + base.href;
  let token = localStorage.getItem(storageKey);
  if (!token) {
    token = Array.from(crypto.getRandomValues(new Uint8Array(32)), (n) =>
      n.toString(16).padStart(2, "0"),
    ).join("");
    localStorage.setItem(storageKey, token);
  }
  const transport = address ? fetch : (await import("./browser/transport")).browserFetch;
  const response = await transport(new URL("api/goals" + path, base), {
    method: method ?? (body === undefined ? "GET" : "POST"),
    headers: {
      Authorization: "Bearer " + token,
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
    },
    cache: "no-store",
    redirect: "error",
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.headers.get("content-type")?.includes("application/json"))
    throw new Error("The goal service is unavailable. Check your backend address in Settings.");
  const data = await response.json();
  if (!response.ok)
    throw new Error(
      typeof data.detail === "string" ? data.detail : "The service could not accept this request.",
    );
  if (!address && path === "" && Array.isArray(data.items)) {
    const enabled = data.items.some((item: Item) => item.kind === "reminder" && item.enabled);
    localStorage.setItem("mc-browser-reminders", String(enabled));
    if (enabled) (await import("./browser/transport")).startReminderChecks();
  }
  return data as T;
}

export const zone = () => Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
export const weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
export const localDay = (timezone: string) =>
  new Intl.DateTimeFormat("sv-SE", {
    timeZone: timezone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).format(new Date());
