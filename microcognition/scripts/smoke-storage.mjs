// Run against a served production build in an isolated Chromium profile.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createRequire } from "node:module";

const { chromium } = createRequire(new URL("../frontend/package.json", import.meta.url))("playwright");
if (!process.argv[2]) throw Error("Usage: smoke-storage.mjs APP_URL");
const base = new URL("./", process.argv[2]).href;
const retired = new URL("int2-v2/qwen.gguf", base).href;
const current = new URL("smollm2-360m-instruct/SmolLM2-360M-Instruct-Q8_0.gguf", base).href;
const cacheKey = url => createHash("sha1").update(url).digest("hex") + "_" + url.split("/").pop();
const complete = cacheKey(retired);
const partial = cacheKey(retired + "?v=wasm-q4-64k");
const other = new URL("other-app/int2-v2/qwen.gguf", base).href;
const otherKey = cacheKey(other);
const retiredTokenizer = new URL("int2-v2/tokenizer.json?v=old", base).href;
const currentTokenizer = new URL("smollm2-360m-instruct/tokenizer.json", base).href;
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
try {
  const page = await browser.newPage();
  const requested = new Set();
  page.on("request", request => {
    if (new URL(request.url()).pathname.endsWith(".gguf")) requested.add(request.url());
  });
  await page.goto(new URL("favicon.svg", base).href);
  await page.evaluate(async ({ complete, retired, partial, otherKey, other, retiredTokenizer, currentTokenizer }) => {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle("cache", { create: true });
    async function write(name, content) {
      const handle = await dir.getFileHandle(name, { create: true });
      const stream = await handle.createWritable();
      await stream.write(content);
      await stream.close();
    }
    for (const [name, url] of [[complete, retired], [otherKey, other]]) {
      await write(name, "cached");
      await write("__metadata__" + name, JSON.stringify({ originalURL: url, originalSize: 6, etag: "test" }));
    }
    await write(partial, "partial");
    for (const name of ["mc-tokenizers-v1", "mc-tokenizers-v2"]) {
      const cache = await caches.open(name);
      await cache.put(retiredTokenizer, new Response("{}"));
    }
    const tokenizerCache = await caches.open("mc-tokenizers-v2");
    await tokenizerCache.put(currentTokenizer, await fetch(currentTokenizer));
  }, { complete, retired, partial, otherKey, other, retiredTokenizer, currentTokenizer });

  await page.goto(base);
  await page.getByRole("button", { name: "Chat", exact: true }).waitFor({ timeout: 120000 });
  assert.deepEqual([...requested], [current]);
  const state = await page.evaluate(async ({ retiredTokenizer, currentTokenizer }) => {
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("cache");
    const files = [];
    for await (const key of dir.keys()) files.push(key);
    return { files, oldTokenizer: !!(await caches.match(retiredTokenizer)), currentTokenizer: !!(await caches.match(currentTokenizer)) };
  }, { retiredTokenizer, currentTokenizer });
  for (const key of [complete, partial, "__metadata__" + complete]) assert.ok(!state.files.includes(key));
  for (const key of [otherKey, "__metadata__" + otherKey, cacheKey(current)]) assert.ok(state.files.includes(key));
  assert.equal(state.oldTokenizer, false);
  assert.equal(state.currentTokenizer, true);
  console.log("Verified model-cache cleanup, isolation between apps, and SmolLM2 Q8_0 loading.");
} finally {
  await browser.close();
}
