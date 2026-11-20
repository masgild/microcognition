// Exercise the built provider, including its model cache and GPU selection.
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {fileURLToPath} from "node:url";
import {readdir} from "node:fs/promises";

const [url, expected, timing] = process.argv.slice(2);
if (!url || !["WebGPU", "WebGL 2"].includes(expected)) throw Error("Usage: smoke.mjs APP_URL 'WebGPU'|'WebGL 2'");
const require = createRequire(new URL("../../frontend/package.json", import.meta.url));
const {chromium, firefox} = require("playwright");
const {build} = require("esbuild");
const oracle = await build({entryPoints:[fileURLToPath(new URL("./kernel-check.js", import.meta.url))],
  bundle:true, write:false, format:"esm", logLevel:"silent"});
const assets = await readdir(new URL("../../frontend/dist/assets/", import.meta.url));
const chunk = assets.find(n => /^models-.*\.js$/.test(n));
const gl = expected === "WebGL 2";
const browser = await (gl ? firefox : chromium).launchPersistentContext(process.env.BENCH_PROFILE || "", {
  headless: false, ...(gl ? {firefoxUserPrefs: {"dom.serviceWorkers.enabled": false, "dom.webgpu.enabled": false}} :
    {executablePath: process.env.CHROME_BIN, args: process.env.NVIDIA_VULKAN === "1" ? [
      "--enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE", "--use-angle=vulkan", "--enable-unsafe-webgpu",
      "--ignore-gpu-blocklist", "--disable-gpu-watchdog"] : []})
});
try {
  const page = await browser.newPage();
  page.on("console", m => {if (["error","warning"].includes(m.type())) console.log(m.type(), m.text().slice(0, 800));});
  page.on("pageerror", e => console.error(e));
  const target = new URL(url);
  if (!target.searchParams.has("weights")) target.searchParams.set("weights", "int2-v2");
  await page.goto(target.href);
  const error = await page.evaluate(async ({code, expected}) => {
    const url = URL.createObjectURL(new Blob([code], {type:"text/javascript"}));
    try { return await (await import(url)).verify(expected); } finally { URL.revokeObjectURL(url); }
  }, {code:oracle.outputFiles[0].text, expected});
  console.log("Maximum projection errors", JSON.stringify(error));
  const results = await page.evaluate(async chunk => {
    const module = await import(new URL("assets/" + chunk, document.baseURI));
    const api = module.infer ? module : Object.values(module).find(v => v?.infer);
    const call = req => api.infer(req, new AbortController().signal);
    const reply = await call({op:"generate",messages:[{role:"user",content:"What is 2 + 2? Answer with a number."}],
      max_tokens:16,temperature:0,seed:42,think:false,timeout_ms:120000});
    const embedding = await call({op:"embed",text:"The sky is blue."});
    const rank = await call({op:"rank",query:"What color is the sky?",passage:"The sky is blue."});
    return {reply, rank, first:embedding.slice(0, 4), embeddingNorm:Math.hypot(...embedding), dimensions:embedding.length,
      encoders:await call({op:"devices"})};
  }, chunk);
  console.log(JSON.stringify(results));
  assert.equal(results.reply.device, expected);
  assert.match(results.reply.model, /MCI2/);
  const legacy = target.searchParams.get("weights") === "int2-v1";
  assert.match(results.reply.model, legacy ? /MCI2-v1$/ : /MCI2-v2$/);
  if (!legacy) assert.match(results.reply.text, /\b4\b|\bfour\b/i);
  assert.ok(results.reply.token_count > 0);
  assert.equal(results.dimensions, 64);
  assert.ok(Math.abs(results.rank - (legacy ? 5.65646 : 9.393195)) < 0.002 && Math.abs(results.embeddingNorm - 1) < 1e-4);
  if (!legacy) [0.01645183, -0.03110627, -0.10590007, -0.14565736].forEach((x, i) => assert.ok(Math.abs(results.first[i] - x) < 1e-5));
  assert.equal(results.encoders, expected);
  if (timing === "--time") {
    const samples = await page.evaluate(async chunk => {
      const module = await import(new URL("assets/" + chunk, document.baseURI));
      const api = module.infer ? module : Object.values(module).find(v => v?.infer);
      const trials = [];
      for (let i = 0; i < 6; i++) {
        const request = {op:"generate", messages:[{role:"user", content:"List 150 common English nouns, one on each line. Start with apple."}],
          max_tokens:128, temperature:0, seed:42, think:false, timeout_ms:120000};
        const reply = await api.infer(request, new AbortController().signal);
        if (reply.token_count !== 128) throw Error("Timing prompt ended before 128 tokens");
        if (i) trials.push({ttftMs:reply.ttft_ms, tokensPerSecond:reply.tokens_per_second, wallMs:reply.generation_wall_ms});
      }
      return trials;
    }, chunk);
    console.log("Warm 128-token trials", JSON.stringify(samples));
  }
} finally { await browser.close(); }
