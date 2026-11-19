export type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  status?: "streaming" | "complete" | "stopped" | "error";
  error?: string;
};

export type Chat = {
  id: string;
  title: string;
  messages: Message[];
  updatedAt: number;
};
