import { WEBGL_MODEL_META, type WebGlModelMeta } from "webgllm";

export const chatModel = "microcognition/Qwen3.5-0.8B-MCI2-v2";
export const chatModelBytes = 291832976;
const vocabTag = "v=vocab64k";

export function registerChatModels(assetRoot: string) {
  const catalog: Record<string, WebGlModelMeta> = WEBGL_MODEL_META;
  const repo = assetRoot.replace(/\/$/, "");
  const template = catalog["unsloth/Qwen3.5-2B-GGUF"];
  const tokenizer = {
    tokenizer: { repo, path: `tokenizer.json?${vocabTag}` },
    config: { repo, path: `tokenizer_config.json?${vocabTag}` },
    chatTemplate: { repo, path: "chat_template.jinja" },
  };
  catalog[chatModel] = {
    ...template,
    name: chatModel,
    size: "0.8b",
    supports: { ...template.supports, input: ["text"] },
    files: { kind: "gguf", model: { repo, path: `qwen.gguf?${vocabTag}`, decodedBytes: chatModelBytes } },
    tokenizer,
  };
}
