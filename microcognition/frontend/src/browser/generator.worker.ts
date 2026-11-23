import { setHalfHeadEnabled } from "@microcognition/int2/qwen-weights.js";
import { WebGLLMWorkerHandler } from "webgllm";
import { registerChatModels } from "./modelProfile";

const handler = new WebGLLMWorkerHandler();
self.onmessage = event => {
  if (event.data?.type === "int2-assets") {
    registerChatModels(event.data.root, event.data.version);
    setHalfHeadEnabled(event.data.halfHead === true);
  } else handler.onmessage(event);
};
