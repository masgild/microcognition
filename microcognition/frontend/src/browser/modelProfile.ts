import { WEBGL_MODEL_META, type WebGlModelMeta } from "webgllm";

export const narrowFfn = import.meta.env.MODE === "ffn3072";
export const originalModel = "unsloth/Qwen3.5-0.8B-GGUF";
export const packedProfiles = {
  v1: { model: "microcognition/Qwen3.5-0.8B-MCI2-v1", bytes: 293976736 },
  v2: { model: "microcognition/Qwen3.5-0.8B-MCI2-v2", bytes: narrowFfn ? 375198000 : 394071824 },
} as const;
export type PackedVersion = keyof typeof packedProfiles;

export function registerChatModels(assetRoot: string, version: PackedVersion) {
  const {model, bytes} = packedProfiles[version];
  const catalog: Record<string, WebGlModelMeta> = WEBGL_MODEL_META;
  const repo = new URL("../int2-v2/", assetRoot + "/").href.replace(/\/$/, "");
  const template = catalog["unsloth/Qwen3.5-2B-GGUF"];
  const tokenizer = {tokenizer: {repo, path: "tokenizer.json"}, config: {repo, path: "tokenizer_config.json"},
    chatTemplate: {repo, path: "chat_template.jinja"}};
  catalog[model] = {...template, name: model, size: "0.8b",
    supports: {...template.supports, input: ["text"]},
    files: {kind: "gguf", model: {repo: assetRoot, path: version === "v2" && narrowFfn ? "qwen.gguf?ffn=3072-533bf473" : "qwen.gguf", decodedBytes: bytes}},
    tokenizer};
  catalog[originalModel] = {...catalog[model], name: originalModel,
    files: {kind: "gguf", model: {repo: originalModel, path: "Qwen3.5-0.8B-Q4_0.gguf", decodedBytes: 507154688}}};
}
