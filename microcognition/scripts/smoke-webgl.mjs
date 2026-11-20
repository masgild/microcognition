// End-to-end hardware check against the actual Pages artifact. Model files are fetched normally.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const { chromium, firefox } = createRequire(new URL("../frontend/package.json", import.meta.url))("playwright");
const url = process.env.MICROCOGNITION_TEST_URL;
assert.ok(url, "Set MICROCOGNITION_TEST_URL to the Pages build.");
const useFirefox = process.env.MICROCOGNITION_BROWSER === "firefox";
const browser = useFirefox ? firefox : chromium;
const context = await browser.launchPersistentContext(await mkdtemp(join(tmpdir(), "mc-webgl-")), {
  serviceWorkers: "block",
  ...(useFirefox ? {headless: false, firefoxUserPrefs: {"dom.serviceWorkers.enabled": false}} : {
    executablePath: process.env.CHROMIUM_PATH,
    args: ["--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist", "--disable-gpu-watchdog", "--disable-webgpu"],
  }),
});
try {
  const page = await context.newPage();
  page.setDefaultTimeout(180_000);
  const requests = [];
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  context.on("request", r => requests.push(r.url()));
  const button = name => page.getByRole("button", {name, exact: true});
  const field = name => page.getByLabel(name, {exact: true});
  async function check(locator, timeout = 180_000) {
    await Promise.race([
      locator.first().waitFor({timeout}),
      page.getByRole("alert").first().waitFor({timeout}).then(async () => {
        throw new Error((await page.getByRole("alert").first().innerText()).slice(-1400));
      }),
    ]);
  }
  await page.goto(url);
  await button("Chat").click();
  await check(page.getByText("WebGL 2 · on device", {exact: true}));
  assert.equal(await page.evaluate(() => crossOriginIsolated), false);
  await field("Message").fill("What is the capital of France? Answer in one word.");
  await button("Send").click();
  await check(page.getByRole("article").last().getByText(/Paris/i), 600_000);
  await button("Settings").click();
  await button("Developer inspection").click();
  await check(page.locator("dialog pre").filter({hasText: /"device": "WebGL 2"/}));
  await button("Close").click();
  console.log("Chat generated Paris and reported WebGL token counts in Developer inspection.");
  await button("Back").click();
  await button("Write emails").click();
  await field("From").fill("Alex");
  await field("To").fill("Jo");
  await field("Intent & Key Points").fill("Ask Jo to review the budget on Friday.");
  await button("Draft email").click();
  await check(page.getByRole("region", {name: "Email draft"}).getByText(/Friday/i).first());
  console.log("Email draft contains the requested meeting day.");
  await button("Back").click();
  await button("Analyze").click();
  await field("Source text").fill("The Atlas team chose Tuesday for its review. Jo will bring the budget report.");
  await button("Analyze").click();
  await check(page.getByRole("region", {name: "Analysis result"}).getByText(/Tuesday/i).first());
  console.log("Analysis preserved the source date.");
  await button("Back").click();

  // Make an actual searchable PDF with the browser's PDF writer.
  const source = await context.newPage();
  await source.setContent("<h1>Solar Energy</h1><p>Solar panels convert sunlight into electricity. Solar cells use silicon to release electrons when sunlight reaches the panel. A solar inverter converts direct current into alternating current. Batteries store energy for use after sunset. Shading reduces the energy produced by a panel.</p>");
  const pdf = await source.pdf();
  await source.close();
  await button("Create dataset").click();
  await page.locator('input[type="file"]').setInputFiles({name:"solar.pdf", mimeType:"application/pdf", buffer:pdf});
  await check(page.getByRole("list", {name:"Recommended dataset types"}));
  await page.locator("#dataset-preset").selectOption("Question answering");
  await page.locator("#target-examples").fill("1");
  await page.locator("#batch-size").fill("1");
  await button("Plan & generate 5 preview examples").click();
  const records = field("Validated JSONL examples");
  await check(button("Approve preview & generate dataset"));
  assert.match(await records.inputValue(), /solar|sunlight|energy|electric/i);
  await button("Approve preview & generate dataset").click();
  await check(page.getByRole("heading", {name:/1\/1 accepted/}));
  const download = page.waitForEvent("download");
  await button("Export JSONL + Manifest").click();
  assert.match((await download).suggestedFilename(), /solar_.*\.(jsonl|json)/);
  console.log("Dataset generated, validated and exported a record from the uploaded PDF.");
  await button("Back").click();
  await button("Help Me Set Goals").click();
  await button("Explore Goals").click();
  await field("Ask Micro").fill("Help me plan my first vegetable garden. Suggest one concrete task.");
  await button("Ask Micro").click();
  await check(button("Approve"));
  const proposal = page.locator(".goal-items li").filter({has: button("Approve")}).first();
  const operation = await proposal.locator("strong").first().innerText();
  const title = await proposal.locator("dl div").filter({has:page.getByText("title", {exact:true})}).locator("dd").innerText();
  await proposal.getByRole("button", {name:"Approve"}).click();
  const tab = operation.includes("task") ? "My To-Do List" : operation.includes("habit") ? "My Habits" : "My Goals";
  await button(tab).click();
  await check(page.getByRole("heading", {name:title, exact:true}));
  await page.reload();
  await button("Help Me Set Goals").click();
  await button(tab).click();
  await check(page.getByRole("heading", {name:title, exact:true}));
  await button("Back").click();
  await button("Chat").click();
  await check(page.getByRole("article").last().getByText(/Paris/i));
  await button("Back").click();
  await button("Create dataset").click();
  await check(page.getByRole("heading", {name:/1\/1 accepted/}));
  assert.equal(requests.some(u => /\/api\/(?:goals|turn|dataset|extract-pdf|status|conversations)/.test(new URL(u).pathname)), false);
  assert.deepEqual(errors, []);
  console.log("Goal planning and approval passed. Chat and dataset restored after reload. All five ran without an HTTP inference service.");
} finally {
  await context.close();
}
