import { WEBGL_MODEL_META, type WebGlModelMeta } from "webgllm";

export const originalModel = "unsloth/Qwen3.5-0.8B-GGUF";
export const packedProfiles = {
  v1: { model: "microcognition/Qwen3.5-0.8B-MCI2-v1", bytes: 293976736 },
  v2: { model: "microcognition/Qwen3.5-0.8B-MCI2-v2", bytes: 394071760 },
} as const;
export type PackedVersion = keyof typeof packedProfiles;

export function registerPackedModel(assetRoot: string, version: PackedVersion) {
  const {model, bytes} = packedProfiles[version];
  const catalog: Record<string, WebGlModelMeta> = WEBGL_MODEL_META;
  const repo = "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17";
  const template = catalog["unsloth/Qwen3.5-2B-GGUF"];
  catalog[model] = {...template, name: model, size: "0.8b",
    supports: {...template.supports, input: ["text"]},
    files: {kind: "gguf", model: {repo: assetRoot, path: "qwen.gguf", decodedBytes: bytes}},
    tokenizer: {tokenizer: {repo, path:"tokenizer.json"}, config: {repo, path:"tokenizer_config.json"},
      chatTemplate: {repo, path:"chat_template.jinja"}}};
}
