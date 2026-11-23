import type { Chat, Message } from "./types";

// Read-only archive keys used by existing installations. New chats are stored in SQLite.
export const CHAT_KEY = "mc-qwen-chats";
export const ACTIVE_KEY = "mc-qwen-active";

function messagesFrom(value: unknown): Message[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((m) => {
    if (
      !m ||
      (m.role !== "user" && m.role !== "assistant") ||
      typeof m.content !== "string"
    )
      return [];
    return [
      {
        id: typeof m.id === "string" ? m.id : crypto.randomUUID(),
        role: m.role,
        content: m.content,
        status:
          m.status === "streaming"
            ? "stopped"
            : ["complete", "stopped", "error"].includes(m.status)
              ? m.status
              : "complete",
        error: typeof m.error === "string" ? m.error : undefined,
      } satisfies Message,
    ];
  });
}

export function readChats(): {
  chats: Chat[];
  activeId: string | null;
  storageError: boolean;
} {
  try {
    let raw = localStorage.getItem(CHAT_KEY);
    if (raw === null) raw = localStorage.getItem("mc-chats");
    let value: unknown = raw === null ? [] : JSON.parse(raw);
    if (!Array.isArray(value)) value = [];
    const chats: Chat[] = (value as unknown[]).flatMap((item) => {
      if (!item || typeof item !== "object") return [];
      const c = item as Partial<Chat>;
      const messages = messagesFrom(c.messages);
      if (!messages.length) return [];
      return [
        {
          id: typeof c.id === "string" ? c.id : crypto.randomUUID(),
          title:
            typeof c.title === "string"
              ? c.title
              : messages[0].content.slice(0, 48),
          messages,
          updatedAt: typeof c.updatedAt === "number" ? c.updatedAt : Date.now(),
        },
      ];
    });
    if (raw === null) {
      const messages = messagesFrom(
        JSON.parse(localStorage.getItem("mc-conversation") || "[]"),
      );
      if (messages.length)
        chats.push({
          id: crypto.randomUUID(),
          title: messages[0].content.slice(0, 48),
          messages,
          updatedAt: Date.now(),
        });
    }
    return {
      chats,
      activeId: localStorage.getItem(ACTIVE_KEY),
      storageError: false,
    };
  } catch {
    return { chats: [], activeId: null, storageError: true };
  }
}
