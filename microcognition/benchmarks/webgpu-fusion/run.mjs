import { createRequire } from "node:module";
import { mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = dirname(fileURLToPath(import.meta.url));
const require = createRequire(new URL("../../frontend/package.json", import.meta.url));
const {chromium} = require("playwright");
const {build, preview} = await import(pathToFileURL(require.resolve("vite/package.json").replace(/package\.json$/, "dist/node/index.js")));
const runtime = dirname(require.resolve("webgllm"));
const backend = process.argv[2] ?? "webgpu";
if (!["webgpu", "webgl"].includes(backend)) throw Error("Expected webgpu or webgl");
const output = resolve(process.argv[3] ?? backend + "-results.json");
const outDir = await mkdtemp(join(tmpdir(), "fusion-bundle-"));
const config = {configFile: false, root, logLevel: "error", resolve: {alias: {
  webgllm: join(runtime, "index.js"), "bench-engine": join(runtime, "engine.js"),
  "bench-kernels": join(runtime, "gpu/kernels.js")
}}, worker: {format: "es"}, build: {target: "es2022", outDir, emptyOutDir: false}};
await build(config);
const server = await preview({...config, preview: {host: "127.0.0.1", port: Number(process.env.BENCH_PORT ?? 16955), strictPort: true}});
const glReference = backend === "webgl" && process.env.GL_REFERENCE === "1";
const flags = glReference ? ["--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist", "--disable-gpu-watchdog"] : process.env.NVIDIA_VULKAN === "1" ? ["--enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE", "--use-angle=vulkan",
  "--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--disable-gpu-watchdog", "--enable-gpu"] : [];
const report = {backend, started: new Date().toISOString(), webgllm: "0.3.8", flags,
  headless: glReference, contextLength: 4096, promptCacheBytes: 0, promptCacheDiskBytes: 0, warmups: [], trials: []};
const save = () => writeFile(output, JSON.stringify(report, null, 2) + "\n");
let browser;
try {
  browser = await chromium.launchPersistentContext(process.env.BENCH_PROFILE ?? "", {
    headless: glReference, executablePath: process.env.CHROME_BIN || chromium.executablePath(), args: flags});
  const page = await browser.newPage();
  page.on("console", m => console.log(m.type(), m.text().slice(0, 500)));
  page.on("pageerror", e => console.error(e.message));
  await page.goto(server.resolvedUrls.local[0]);
  await page.waitForFunction(() => window.benchmark);
  const cdp = await browser.newCDPSession(page);
  report.browser = (await cdp.send("Browser.getVersion")).product;
  report.request = await page.evaluate(() => window.benchmark.request);
  await save();
  await page.evaluate(kind => window.benchmark.load(kind), backend);
  async function trial(mode) {
    console.log("Starting", mode);
    const row = await page.evaluate(mode => window.benchmark.trial(mode), mode);
    console.log(mode, row.renderer, row.wallMs, row.dispatches);
    return row;
  }
  const modes = backend === "webgpu" ? ["baseline", "fused"] : ["webgl"];
  for (const mode of modes) {
    report.warmups.push(await trial(mode));
    await save();
  }
  for (let pair = 1; pair <= 5; pair++) {
    for (const mode of pair % 2 ? modes : modes.slice().reverse()) {
      report.trials.push({pair, ...await trial(mode)});
      await save();
    }
  }
  if (backend === "webgpu") {
    report.validation = await trial("validate");
    report.logits = await page.evaluate(() => window.benchmark.logits());
    report.logitsPass = report.logits.length === report.request.max_tokens &&
      report.logits.every(s => s.topA === s.topB && s.klNats <= 1e-4);
    const samples = report.validation.samples;
    if (!report.logitsPass || !samples.every(s => s.pass) || !samples.some(s => s.phase === "decode" && s.native)) {
      throw Error("Numerical validation or native coverage failed");
    }
  }
  await page.evaluate(() => window.benchmark.close());
  report.complete = true;
} catch (error) {
  report.error = String(error);
  process.exitCode = 1;
} finally {
  await save();
  console.log(report.error ?? "Saved " + output);
  await browser?.close();
  await server.close();
}
