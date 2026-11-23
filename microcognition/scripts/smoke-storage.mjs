// Exercise a real OPFS quota in isolated browser storage through the Chat UI.
import assert from "node:assert/strict";
import {createRequire} from "node:module";
const {chromium, firefox} = createRequire(new URL("../frontend/package.json", import.meta.url))("playwright");

const [address, mode = "low"] = process.argv.slice(2);
const target = address && new URL(address);
if (target) target.searchParams.set("weights", "int2-v2");
const url = target?.href;
if (!url || !["low", "during-download", "firefox-write", "normal"].includes(mode))
  throw Error("Usage: smoke-storage.mjs APP_URL [low|during-download|firefox-write|normal]");
const modelFile = await fetch(new URL("int2-v2/qwen.gguf", url), {method: "HEAD"});
assert.ok(modelFile.ok);
const fileBytes = Number(modelFile.headers.get("content-length"));
const weightPath = fileBytes === 375198000 ? "qwen.gguf?ffn=3072-533bf473" : "qwen.gguf";
const weightKey = weightPath.replace(/[^\w.@-]+/g, "_");
const useFirefox = mode === "firefox-write";
const context = useFirefox ? await firefox.launchPersistentContext("", {
  headless:false, serviceWorkers:"block", firefoxUserPrefs: {
    "dom.webgpu.enabled":false
  }
}) : await chromium.launchPersistentContext("", {serviceWorkers:"block", headless:false, executablePath:process.env.CHROME_BIN,
  args: process.env.NVIDIA_VULKAN === "1" ? ["--enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE",
    "--use-angle=vulkan", "--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--disable-gpu-watchdog"] : []});
try {
  const page = await context.newPage();
  page.on("console", m => { if (m.type() === "warning" || m.type() === "error") console.log(m.text().slice(0, 360)); });
  page.setDefaultTimeout(180000);
  const cdp = useFirefox ? null : await context.newCDPSession(page);
  const origin = new URL(url).origin;
  const quota = 96 * 1024 ** 2;
  const limit = () => cdp.send("Storage.overrideQuotaForOrigin", {origin, quotaSize: quota});
  let weightRequests = 0;
  await context.route(url => url.pathname.endsWith("/int2-v2/qwen.gguf"), async route => {
    weightRequests++;
    if (mode === "during-download" && weightRequests === 1) await limit();
    await route.continue();
  });
  if (useFirefox) {
    // Inject the write failure inside the real model worker. All network, OPFS reads,
    // GPU inference and workspace persistence still run in Firefox.
    await context.addInitScript(key => {
      const NativeWorker = window.Worker;
      window.Worker = class extends NativeWorker {
        constructor(url, options) {
          if (!/generator\.worker-[^/]+\.js$/.test(String(url))) { super(url, options); return; }
          const inject = name => {
            const modelHandles = new WeakSet();
            const open = FileSystemFileHandle.prototype.createSyncAccessHandle;
            FileSystemFileHandle.prototype.createSyncAccessHandle = async function (...args) {
              const access = await open.apply(this, args);
              if (this.name.endsWith(name)) modelHandles.add(access);
              return access;
            };
            const write = FileSystemSyncAccessHandle.prototype.write;
            FileSystemSyncAccessHandle.prototype.write = function (data, options) {
              if (modelHandles.has(this) && options?.at >= 4 * 1024 ** 2)
                throw new DOMException("No space available for this operation", "QuotaExceededError");
              return write.call(this, data, options);
            };
          };
          const script = "import " + JSON.stringify(new URL(url, location.href).href) + ";(" + inject + ")(" + JSON.stringify(key) + ");";
          super(URL.createObjectURL(new Blob([script], {type:"text/javascript"})), options);
        }
      };
    }, weightKey);
  }
  if (mode === "low") {
    await limit();
    await page.goto(new URL("favicon.svg", url).href);
    // Reopen a site with an unfinished checkpoint for this model URL.
    await page.evaluate(async ({appUrl, path}) => {
      const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("webgl-models", {create:true});
      const repo = new URL("int2-v2", appUrl).href;
      const key = (repo + "@main/" + path).replace(/[^\w.@-]+/g, "_");
      const partial = await (await dir.getFileHandle(key, {create:true})).createWritable();
      await partial.truncate(32 * 1024 ** 2);
      await partial.close();
      const etag = await (await dir.getFileHandle(key + ".etag", {create:true})).createWritable();
      await etag.write('"old-version"');
      await etag.close();
    }, {appUrl: url, path: weightPath});
  }
  const encodersRequested = new Set();
  page.on("request", request => {
    const asset = new URL(request.url()).pathname.split("/").pop();
    if (asset.endsWith(".mci")) encodersRequested.add(asset);
  });
  await page.goto(url);
  const button = name => page.getByRole("button", {name, exact: true});
  const message = page.getByLabel("Message", {exact:true});
  const startupAlert = page.getByRole("alert").first();
  await Promise.race([button("Chat").waitFor(), startupAlert.waitFor().then(async () => {
    throw Error(await startupAlert.innerText());
  })]);
  assert.deepEqual([...encodersRequested].sort(), ["potion.mci", "tinybert.mci"]);
  if (!useFirefox) assert.ok(weightRequests >= 1);
  await button("Chat").click();
  await page.getByText("GPU · on device", {exact:true}).waitFor();
  await message.fill("What is the capital of France? Answer in one word.");
  await button("Send").click();
  const answer = page.getByRole("article").last().getByText(/Paris/i);
  const alert = page.getByRole("alert").first();
  await Promise.race([answer.waitFor(), alert.waitFor().then(async () => {throw Error(await alert.innerText());})]);
  const {usage, quota: actualQuota} = useFirefox ? await page.evaluate(() => navigator.storage.estimate()) :
    await cdp.send("Storage.getUsageAndQuota", {origin});
  if (!useFirefox && mode !== "normal") assert.equal(actualQuota, quota);
  const files = await page.evaluate(async key => {
    const folder = await (await navigator.storage.getDirectory()).getDirectoryHandle("webgl-models");
    const entries = [];
    for await (const [name, h] of folder.entries())
      if (name.includes(key)) entries.push([name, (await h.getFile()).size]);
    return entries;
  }, weightKey);
  assert.ok(files.some(([name]) => name.endsWith(weightKey)));
  if (mode === "normal") {
    assert.ok(files.some(([name, size]) => name.endsWith(weightKey) && size === fileBytes));
    assert.ok(files.some(([name]) => name.endsWith(".done")));
  } else assert.ok(files.every(([name, bytes]) => !name.endsWith(".done") && bytes < 1024), JSON.stringify(files));
  const requestsBeforeReload = weightRequests;
  await page.reload();
  await button("Chat").click();
  await answer.waitFor();
  if (mode === "normal") {
    assert.equal(weightRequests, requestsBeforeReload);
    await message.fill("What is 2 + 2? Answer with one digit.");
    await button("Send").click();
    await page.getByRole("article").nth(3).getByText("Micro", {exact:true}).waitFor();
    assert.equal(weightRequests, requestsBeforeReload);
  }
  console.log(JSON.stringify({mode, quota:actualQuota, usage, weightRequests, files}));
} finally {
  await context.close();
}
