import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const { chromium, firefox } = createRequire(
  new URL("../frontend/package.json", import.meta.url),
)("playwright");
const dist = fileURLToPath(new URL("../frontend/dist/", import.meta.url));
const prefix = "/microcognition/";
const tools = ["Write emails", "Chat", "Analyze", "Create dataset", "Help Me Set Goals"];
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
const server = createServer(async (req, res) => {
  const path = new URL(req.url, "http://localhost").pathname;
  const file = resolve(dist, path.slice(prefix.length) || "index.html");
  // Hold the model step at the test server, including browser module preloads.
  if (path.startsWith(prefix + "assets/preloadModels-") && path.endsWith(".js")) {
    res.writeHead(200, { "Content-Type": "text/javascript" });
    res.end(`export default async function preload(signal) {
      await new Promise(resolve => { window.finishWarmup = resolve; });
    }`);
    return;
  }
  if (path.startsWith(prefix) && file.startsWith(resolve(dist) + sep)) {
    try {
      const data = await readFile(file);
      res.writeHead(200, {
        "Content-Type": mime[extname(file)] || "application/octet-stream",
      });
      res.end(data);
      return;
    } catch {
      /* Missing static asset. */
    }
  }
  res.writeHead(404);
  res.end();
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
async function checkBrowserWorkspace(browser, url) {
  const local = await browser.newPage({ serviceWorkers: "block" });
  local.setDefaultTimeout(90000);
  // A fresh Pages visitor has no backend address. Exercise Python and SQLite
  // over the browser transport without downloading the generator weights in CI.
  await local.addInitScript(() => {
    localStorage.setItem("mc-qwen-chats", JSON.stringify([{
      id: "saved", title: "Earlier conversation", messages: [{ role: "user", content: "Saved chat before model setup" }],
    }]));
  });
  const button = name => local.getByRole("button", { name, exact: true });
  await local.emulateMedia({ reducedMotion: "reduce" });
  await local.goto(url);
  assert.equal(await local.locator(".home-loading-track").evaluate(el => getComputedStyle(el, "::after").animationName), "none");
  await local.waitForFunction(() => !!window.finishWarmup);
  assert.equal(await button("Chat").count(), 0);
  await local.evaluate(() => window.finishWarmup());
  await button("Chat").click();
  await local.getByText("CPU · on device", { exact: true }).waitFor();
  await button("Earlier conversation").click();
  await local.getByText("Saved chat before model setup", { exact: true }).waitFor();
  await button("Close").click();
  await button("Back").click();
  await button("Help Me Set Goals").click();
  await button("Add goal").click();
  await local.getByLabel("Title", { exact: true }).fill("Learn French");
  await button("Save goal").click();
  await local.getByRole("heading", { name: "Learn French", exact: true }).waitFor();
  await local.reload();
  await local.waitForFunction(() => !!window.finishWarmup);
  assert.equal(await button("Chat").count(), 0);
  await local.evaluate(() => window.finishWarmup());
  await button("Help Me Set Goals").click();
  await local.getByRole("heading", { name: "Learn French", exact: true }).waitFor();
  assert.equal(await local.evaluate(() => crossOriginIsolated), false);
  console.log("Saved chat access, goal creation and SQLite persistence passed after the chat warm-up gate at the Pages subpath.");
  await local.close();
}

async function checkChromium(browser, url) {
  const page = await browser.newPage();
  // Exercise the existing HTTP provider against the fixtures below.
  await page.addInitScript(() => sessionStorage.setItem("mc-inference-origin", location.origin));
  const errors = [];
  const assets = [];
  page.on("pageerror", (e) => {
    errors.push(e.message);
    console.error("Browser error:", e.message);
  });
  page.on("request", (r) => assets.push(r.url()));
  let serviceOnline = false;
  await page.route("**/api/status", (route) =>
    serviceOnline ? route.fulfill({ json: { ready: true, defaults: {}, policies: {} } }) : route.fulfill({ status: 503, body: "offline" }),
  );
  const home = async () => {
    await page.getByRole("button", { name: "Back", exact: true }).click();
    assert.equal(await page.getByRole("button").count(), tools.length);
    assert.equal(await page.getByRole("heading", { name: "MicroCognition", exact: true }).isVisible(), true);
  };
  for (const suffix of ["", "?provider=browser", "?provider=local"]) {
    serviceOnline = false;
    await page.goto(url + suffix);
    await page.getByRole("alert").waitFor();
    for (const name of tools) assert.equal(await page.getByRole("button", { name, exact: true }).count(), 0);
    serviceOnline = true;
    await page.getByRole("button", { name: "Retry" }).click();
    await page.getByRole("button", { name: "Chat", exact: true }).waitFor();
    serviceOnline = false;
    await page.getByRole("heading", { name: "MicroCognition", exact: true }).waitFor();
    assert.equal(await page.getByRole("button").count(), tools.length);
    for (const name of tools)
      assert.equal(await page.getByRole("button", { name, exact: true }).isVisible(), true);
    assert.equal(await page.getByText("Settings", { exact: true }).count(), 0);
    await page.getByRole("button", { name: "Help Me Set Goals", exact: true }).click();
    await page.getByRole("heading", { name: "Help Me Set Goals", exact: true }).waitFor();
    await home();
    await page.getByRole("button", { name: "Write emails", exact: true }).click();
    await page.getByRole("heading", { name: "Write emails", exact: true }).waitFor();
    await page.getByText("Backend unavailable", { exact: true }).waitFor();
    await page.getByRole("button", { name: "Settings", exact: true }).click();
    await page.getByRole("textbox", { name: "Inference backend" }).waitFor();
    await page.getByRole("button", { name: "Close", exact: true }).click();
    await page.getByRole("button", { name: "Draft email", exact: true }).waitFor();
    assert.equal(await page.getByRole("log").count(), 0);
    assert.equal(await page.getByRole("button", { name: "Send", exact: true }).count(), 0);
    await page.getByRole("region", { name: "Email draft" }).waitFor();
    await page.getByLabel("To", { exact: true }).fill("Claire Bennett");
    await home();
    await page.getByRole("button", { name: "Analyze", exact: true }).click();
    await page.getByRole("heading", { name: "Analyze", exact: true }).waitFor();
    await page.getByLabel("Source text", { exact: true }).fill("Project notes for Friday.");
    assert.equal(await page.getByRole("button", { name: "Send", exact: true }).count(), 0);
    await page.getByRole("button", { name: "Settings", exact: true }).click();
    await page.getByRole("button", { name: "Developer inspection", exact: true }).click();
    await page.getByRole("button", { name: "Close", exact: true }).click();
    await home();
    await page.getByRole("button", { name: "Chat", exact: true }).click();
    await page.getByRole("heading", { name: "Chat", exact: true }).waitFor();
    await page.getByLabel("Message", { exact: true }).fill("Hello!");
    await page.getByRole("button", { name: "Focus mode", exact: true }).click();
    await page.getByRole("button", { name: "Exit focus", exact: true }).click();
    await home();
    await page.getByRole("button", { name: "Create dataset", exact: true }).click();
    await page.getByRole("heading", { name: "Create dataset", exact: true }).waitFor();
    await page.getByRole("region", { name: "Dataset ledger and output", exact: true }).waitFor();
    assert.equal(await page.getByRole("button", { name: "Upload PDF", exact: true }).isDisabled(), true);
    await home();
    await page.getByRole("button", { name: "Write emails", exact: true }).click();
    assert.equal(await page.getByLabel("To", { exact: true }).inputValue(), "Claire Bennett");
    await home();
  }
  for (const [width, height] of [[1440, 900], [1280, 720], [1024, 600], [1280, 540], [768, 844], [390, 844], [320, 568], [844, 390]]) {
    await page.setViewportSize({ width, height });
    for (const name of ["Write emails", "Chat", "Analyze"]) {
      await page.getByRole("button", { name, exact: true }).click();
      await page.getByRole("heading", { name, exact: true }).waitFor();
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, `${name} at ${width}px`);
      assert.equal(await page.locator("details").count(), 0);
      assert.ok(await page.evaluate(() => document.documentElement.scrollHeight <= innerHeight), `${name} exceeds viewport height at ${width}×${height}`);
      const action = page.getByRole("button", { name: name === "Chat" ? "Send" : name === "Analyze" ? "Analyze" : "Draft email", exact: true });
      const box = await action.boundingBox();
      assert.ok(box && box.y >= 0 && box.y + box.height <= height, `${name} primary action outside viewport`);
      if (width >= 1024 && name !== "Chat") {
        const fieldsFit = await page.locator(".task-form fieldset:visible").evaluate(
          (fields) => fields.scrollHeight <= fields.clientHeight + 1,
        );
        assert.ok(fieldsFit, `${name} fields require scrolling at ${width}×${height}`);
      }
      await home();
    }
  }

  // Long documents and transcripts must scroll independently of their actions.
  const history = ["email", "analyze", "chat"].map((mode) => ({
    mode, role: "assistant", content: "A paragraph of generated text.\n\n".repeat(100),
  }));
  await page.route("**/api/status", (route) => route.fulfill({
    json: {
      ready: true, defaults: {}, policies: Object.fromEntries(history.map(({ mode }) => [mode, { temperature: 0.5, max_tokens: 256 }])),
    }
  }));
  await page.route("**/api/conversations/*", (route) => route.fulfill({ json: { history } }));
  await page.goto(url);
  await page.setViewportSize({ width: 1024, height: 540 });
  for (const name of ["Write emails", "Analyze", "Chat"]) {
    await page.getByRole("button", { name, exact: true }).click();
    await page.getByText("Models ready", { exact: true }).waitFor();
    const content = page.locator(name === "Chat" ? ".chat-scroll" : ".task-result:visible .reply-content");
    const action = page.getByRole("button", { name: name === "Chat" ? "Send" : "Edit " + (name === "Analyze" ? "analysis" : "draft"), exact: true });
    const before = await action.boundingBox();
    assert.ok(before && before.y >= 0 && before.y + before.height <= 540);
    assert.ok(await content.evaluate((pane) => {
      pane.scrollTop = 0;
      pane.scrollTop = pane.scrollHeight;
      return pane.scrollTop > 0;
    }));
    assert.deepEqual(await action.boundingBox(), before);
    if (name !== "Chat") {
      await action.click();
      const copy = await page.getByRole("button", { name: "Copy", exact: true }).boundingBox();
      assert.ok(copy && copy.y + copy.height <= 540);
    }
    assert.ok(await page.evaluate(() => document.documentElement.scrollHeight <= innerHeight));
    await home();
  }
  assert.ok(assets.some((url) => url.includes(prefix + "assets/")));
  assert.ok(!assets.some((url) => /\.gguf|\.wasm|huggingface\.co/.test(url)));
  assert.deepEqual(errors, []);
  console.log(
    "Landing page, five dedicated tools, Back navigation, preserved form inputs, focus mode, mobile layouts, backend setup and bundled assets passed at the Pages subpath.",
  );
}

let browser;
try {
  const url = `http://127.0.0.1:${server.address().port}${prefix}`;
  if (process.argv.includes("--firefox")) {
    browser = await firefox.launch({ firefoxUserPrefs: { "dom.serviceWorkers.enabled": false } });
    await checkBrowserWorkspace(browser, url);
  } else {
    browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
    await checkChromium(browser, url);
    await checkBrowserWorkspace(browser, url);
  }
} finally {
  await browser?.close();
  await new Promise((done) => server.close(done));
}
