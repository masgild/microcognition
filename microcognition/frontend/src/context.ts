import type { Message } from "./types";

const encoder = new TextEncoder();
const byteLength = (text: string) => encoder.encode(text).length;
const neutralize = (text: string) => text.replace(/<\|/g, "< |");

// UTF-8 byte counts conservatively bound the generator's byte-level tokenizer. Reserve
// room for ChatML framing and up to 768 output tokens in the 4096-token context.
export function prepareMessages(
  history: Message[],
  systemInstruction: string,
) {
  systemInstruction = neutralize(systemInstruction);
  const usable = history.filter(
    (m) => m.content.trim() && m.status !== "error",
  );
  const last = usable.at(-1);
  if (!last || last.role !== "user") throw new Error("Enter a message first.");
  const budget = 3000 - byteLength(systemInstruction) - 64;
  if (byteLength(neutralize(last.content)) + 64 > budget) {
    throw new Error(
      "This message is too long for the browser model. Please shorten it to about 2,500 English characters (less for other languages).",
    );
  }
  const selected: { role: "user" | "assistant"; content: string }[] = [
    { role: last.role, content: neutralize(last.content) },
  ];
  let used = byteLength(neutralize(last.content)) + 64;
  // Keep complete recent turns; never send a dangling assistant turn.
  for (let i = usable.length - 2; i >= 1; i -= 2) {
    const assistant = usable[i];
    const user = usable[i - 1];
    if (assistant.role !== "assistant" || user.role !== "user") break;
    const cost =
      byteLength(neutralize(user.content)) +
      byteLength(neutralize(assistant.content)) +
      128;
    if (used + cost > budget) break;
    selected.unshift(
      { role: "user", content: neutralize(user.content) },
      { role: "assistant", content: neutralize(assistant.content) },
    );
    used += cost;
  }
  return [{ role: "system" as const, content: systemInstruction }, ...selected];
}
