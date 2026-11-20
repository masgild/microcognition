import { WebGLLMWorkerHandler } from "webgllm";
import { registerPackedModel } from "./modelProfile";

const handler = new WebGLLMWorkerHandler();
self.onmessage = event => {
  if (event.data?.type === "int2-assets") registerPackedModel(event.data.root, event.data.version);
  else handler.onmessage(event);
};
