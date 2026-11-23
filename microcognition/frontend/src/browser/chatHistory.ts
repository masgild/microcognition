export type ChatEntry = { role: "user" | "assistant"; content: string; mode: string; source?: string | null };
export const chatHistories = new Map<string, ChatEntry[]>();
