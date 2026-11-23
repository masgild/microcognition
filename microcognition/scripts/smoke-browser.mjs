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

async function checkBrowserChat(browser, url) {
  const local = await browser.newPage({ serviceWorkers: "block" });
  local.setDefaultTimeout(90000);
  await local.addInitScript(() => {
    localStorage.setItem("mc-qwen-chats", JSON.stringify([{
      id: "saved", title: "Earlier conversation", messages: [{ role: "user", content: "Saved chat before model setup" }],
    }]));
  });
  const button = (name) => local.getByRole("button", { name, exact: true });
  await local.goto(url);
  await local.getByRole("heading", { name: "MicroCognition", exact: true }).waitFor();
  await local.waitForFunction(() => !!window.finishWarmup);
  assert.equal(await button("Chat").count(), 0);
  await local.evaluate(() => window.finishWarmup());
  await button("Chat").click();
  await local.getByLabel("Message", { exact: true }).waitFor();
  await local.getByText("CPU · on device", { exact: true }).waitFor();
  await button("Earlier conversation").click();
  await local.getByText("Saved chat before model setup", { exact: true }).waitFor();
  await button("Close").click();
  await button("Back").click();
  await local.getByRole("heading", { name: "MicroCognition", exact: true }).waitFor();
  console.log("Landing page, Chat workspace, Back navigation, saved chat access, and Pyodide/SQLite passed at the Pages subpath.");
  await local.close();
}

const url = `http://127.0.0.1:${server.address().port}${prefix}`;
const useFirefox = process.argv.includes("--firefox");
const browser = await (useFirefox ? firefox : chromium).launch({
  executablePath: useFirefox ? undefined : process.env.CHROMIUM_PATH,
  args: useFirefox ? [] : ["--no-sandbox", "--disable-dev-shm-usage"],
});
try {
  await checkBrowserChat(browser, url);
} finally {
  await browser.close();
  server.close();
}
