import assert from "node:assert/strict";
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { extname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const { chromium, firefox, webkit, devices } = createRequire(
  new URL("../frontend/package.json", import.meta.url),
)("playwright");
const dist = fileURLToPath(new URL("../frontend/dist/", import.meta.url));
const prefix = "/microcognition/";
const mime = {
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".wasm": "application/wasm",
  ".css": "text/css",
  ".html": "text/html",
  ".svg": "image/svg+xml",
  ".woff2": "font/woff2",
  ".ttf": "font/ttf",
};

async function serveArtifact() {
  const server = createServer(async (req, res) => {
    const path = new URL(req.url, "http://localhost").pathname;
    const file = resolve(dist, path.slice(prefix.length) || "index.html");
    if (path.startsWith(prefix) && file.startsWith(resolve(dist) + sep)) {
      try {
        const info = await stat(file);
        if (info.isFile()) {
          res.writeHead(200, {
            "Content-Type": mime[extname(file)] || "application/octet-stream",
            "Content-Length": info.size,
          });
          createReadStream(file).pipe(res);
          return;
        }
      } catch { /* Missing static asset. */ }
    }
    res.writeHead(404).end();
  });
  await new Promise(done => server.listen(0, "127.0.0.1", done));
  return server;
}

async function checkBrowserChat(page, url) {
  page.setDefaultTimeout(180000);
  const unexpected = new Set();
  let weightRequests = 0;
  page.context().on("request", request => {
    const asset = new URL(request.url());
    if (asset.pathname.endsWith(".gguf") && request.method() === "GET") weightRequests++;
    if (asset.protocol === "http:" || asset.protocol === "https:") {
      if (!asset.href.startsWith(url) || asset.pathname.includes("/api/") || request.method() === "POST") {
        unexpected.add(request.url());
      }
    }
  });
  await page.addInitScript(() => {
    localStorage.setItem("mc-qwen-chats", JSON.stringify([{
      id: "saved", title: "Earlier conversation", messages: [{ role: "user", content: "Saved chat before model setup" }],
    }]));
  });
  const button = name => page.getByRole("button", { name, exact: true });
  const openChat = async () => {
    const error = page.getByRole("alert").first();
    await button("Chat").or(error).first().waitFor();
    if (await error.isVisible()) throw Error(await error.innerText());
    await button("Chat").click();
    await page.getByText("CPU · on device", { exact: true }).waitFor({ state: "attached" });
  };
  try {
    await page.goto(url);
    await openChat();
    assert.ok(await page.evaluate(() => crossOriginIsolated), "Expected an isolated Pages workspace");
    await button("Earlier conversation").click();
    await page.getByText("Saved chat before model setup", { exact: true }).waitFor();
    await button("Close").click();

    const question = "What is the capital of France? Answer with only the city name.";
    await page.getByLabel("Message", { exact: true }).fill(question);
    await button("Send").click();
    const reply = page.locator('[role="log"] article:not(.streaming-reply) .reply-content .markdown');
    const turnError = page.locator(".error-text");
    await reply.or(turnError).first().waitFor();
    if (await turnError.isVisible()) throw Error(await turnError.innerText());
    const answer = (await reply.innerText()).trim();
    assert.match(answer, /\bParis\b/i);
    await button("Settings").click();
    await button("Developer inspection").click();
    await page.getByText(/ChatScheduler · Chat workflow completed/).waitFor();
    const trace = JSON.parse(await page.locator("section").filter({
      has: page.getByRole("heading", { name: "Generator", exact: true }),
    }).locator("pre").innerText());
    assert.ok(trace.some(event => event.data?.calls?.some(call =>
      call.model.includes("SmolLM2") && call.device.startsWith("WASM CPU") && call.token_count > 0
    )), "Expected a real SmolLM2 generation from the shared chat pipeline");
    const coldRequests = weightRequests;
    assert.ok(coldRequests > 0, "Expected a cold model download");
    await page.reload();
    await openChat();
    assert.equal(weightRequests, coldRequests, "A reload downloaded the cached GGUF again");
    await page.getByText(question, { exact: true }).waitFor();
    assert.equal(await reply.innerText(), answer);
    await button("Back").click();
    await page.getByRole("heading", { name: "MicroCognition", exact: true }).waitFor();
    assert.deepEqual([...unexpected], [], "Expected only static assets from the Pages site");
    console.log(`Passed on ${engine.name()} at ${url}. Shared pipeline generated and restored: ${answer}`);
  } catch (error) {
    console.error("Page at failure:", (await page.locator("body").innerText()).slice(0, 2500));
    throw error;
  }
}

const server = process.env.PAGES_URL ? undefined : await serveArtifact();
const url = process.env.PAGES_URL || `http://127.0.0.1:${server.address().port}${prefix}`;
const engine = process.argv.includes("--firefox") ? firefox : process.argv.includes("--webkit") ? webkit : chromium;
let context;
try {
  const mobile = process.argv.includes("--mobile");
  const device = engine === webkit ? "iPhone 13" : "Pixel 7";
  context = await engine.launchPersistentContext("", {
    ...(mobile ? devices[device] : {}),
    reducedMotion: "reduce",
    executablePath: engine === chromium ? process.env.CHROMIUM_PATH : undefined,
    args: engine === chromium ? ["--no-sandbox", "--disable-dev-shm-usage"] : [],
  });
  await checkBrowserChat(context.pages()[0] ?? await context.newPage(), url);
} finally {
  await context?.close();
  server?.close();
}
