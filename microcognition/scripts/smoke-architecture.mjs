import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { chromium } = createRequire(
  new URL("../frontend/package.json", import.meta.url),
)("playwright");
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH,
  args: ["--no-sandbox"],
});
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.addInitScript(() => sessionStorage.setItem("mc-inference-origin", location.origin));
  await page.goto(process.env.MICROCOGNITION_URL || "http://127.0.0.1:8100/");
  await page.getByRole("button", { name: "Chat", exact: true }).click();
  await page.getByText("Models ready", { exact: true }).waitFor({ state: "attached" });
  await page
    .getByRole("textbox", { name: "Message", exact: true })
    .fill("Give me a hot take about live music.");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await page.locator("article").nth(1).waitFor({ timeout: 120000 });
  await page.locator("article .typing-caret").waitFor({ state: "hidden" });
  const text = await page.locator("article p").last().innerText();
  assert.ok(text.length > 5);
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  await page.getByRole("button", { name: "Developer inspection", exact: true }).click();
  for (const role of [
    "Orchestrator",
    "Interpreter",
    "Evaluator",
    "Generator",
    "Execution timeline",
  ])
    await page.getByRole("heading", { name: role, exact: true }).waitFor();
  assert.match(
    await page.locator("dialog pre").first().innerText(),
    /"source":|decision/i,
  );
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page.getByRole("button", { name: "Back", exact: true }).click();
  await page.getByRole("button", { name: "Analyze", exact: true }).click();
  await page
    .getByRole("textbox", { name: "Source text", exact: true })
    .waitFor();
  assert.equal(await page.getByRole("log").count(), 0);
  assert.equal(await page.getByText(text, { exact: true }).count(), 0);
  await page.reload();
  await page.getByRole("button", { name: "Chat", exact: true }).click();
  await page.locator("article").nth(1).waitFor();
  assert.equal(await page.locator("article p").last().innerText(), text);
  assert.ok(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await page
    .getByRole("textbox", { name: "Message", exact: true })
    .fill("Write a detailed history of musical instruments.");
  const sent = page.waitForRequest(
    (request) =>
      request.url().endsWith("/api/turn") && request.method() === "POST",
  );
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await sent;
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await page.getByText("Stopped.", { exact: true }).waitFor();
  assert.equal(await page.locator("article").count(), 2);
  await page.getByRole("button", { name: "Clear conversation" }).click();
  await page.locator("article").last().waitFor({ state: "hidden" });
  assert.deepEqual(errors, []);
  console.log(
    "Passed native CPU UI, developer trace, mode switching, refresh persistence, mobile layout, stop and clear.",
  );
} finally {
  await browser.close();
}
