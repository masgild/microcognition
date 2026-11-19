import assert from "node:assert/strict";
import { createRequire } from "node:module";

const { chromium } = createRequire(new URL("../frontend/package.json", import.meta.url))("playwright");
const base = process.env.MICROCOGNITION_URL || "http://127.0.0.1:8100/";
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
const context = await browser.newContext({ permissions: ["clipboard-read", "clipboard-write"] });
const page = await context.newPage();
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
const button = (name) => page.getByRole("button", { name, exact: true });
const field = (name) => page.getByLabel(name, { exact: true });
const ready = () => page.getByText("Models ready", { exact: true }).waitFor();
async function open(mode) {
  await button(mode).click();
  await ready();
}
async function generate(action) {
  const received = page.waitForResponse((response) =>
    response.url().endsWith("/api/turn") && response.request().method() === "POST", { timeout: 150000 });
  await button(action).click();
  const response = await received;
  assert.equal(response.status(), 200);
  const result = await response.json();
  assert.ok(result.response, JSON.stringify({status: result.status, details: result.trace.filter(e => ["Candidate returned","Candidate checks"].includes(e.event)).map(e => e.data.text ?? e.data), decisions: result.decisions}));
  console.log(result.state.active_mode, result.response);
  return result;
}
async function copied(name, expected) {
  await button(name).click();
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()), expected);
}
let id;
try {
  await page.goto(base);
  await open("Write emails");
  id = await page.evaluate(() => localStorage.getItem("mc-local-conversation"));
  assert.equal(await button("Draft email").isDisabled(), true);
  await field("To").fill("Jo");
  await field("From").fill("Alex");
  await field("Subject").fill("Budget review");
  await field("Tone").selectOption("Warm");
  await field("Length").selectOption("Short");
  await field("Intent & Key Points").fill("Ask Jo to meet on Friday to review the budget.");
  // Losing the service after the form is ready used to display a raw fetch error.
  await context.setOffline(true);
  await button("Draft email").click();
  await page.getByRole("alert").filter({hasText:"Cannot reach the inference service"}).waitFor();
  assert.equal(await button("Draft email").isDisabled(), true);
  await context.setOffline(false);
  await button("Reconnect").click();
  await ready();
  assert.equal(await field("To").inputValue(), "Jo");
  const email = await generate("Draft email");
  assert.match(email.response, /subject:/i);
  for (const word of ["Jo", "Alex", "Friday", "budget"]) assert.match(email.response, new RegExp(word, "i"));
  await button("Edit draft").click();
  await field("Draft subject").fill("Friday budget review");
  await page.getByRole("textbox", {name: "Draft body", exact: true}).fill("Hi Jo, can we review the budget on Friday? Alex");
  await copied("Copy subject", "Friday budget review");
  await copied("Copy body", "Hi Jo, can we review the budget on Friday? Alex");
  await copied("Copy", "Subject: Friday budget review\n\nHi Jo, can we review the budget on Friday? Alex");
  await button("Reply to Thread").click();
  assert.match(await field("Subject").inputValue(), /^Re:/i);
  await field("Previous email or thread").fill("Jo wrote: Could you confirm the budget review on Monday at 10?");
  await field("Intent & Key Points").fill("Confirm Monday at 10. Thank Jo.");
  const reply = await generate("Draft email");
  assert.match(reply.response, /Monday/i);
  assert.match(reply.response, /10|ten/i);
  await button("Focus mode").click();
  assert.equal(await field("To").isVisible(), false);
  await page.keyboard.press("Escape");
  await field("To").waitFor();
  await button("Back").click();
  await open("Analyze");
  assert.equal(await button("Analyze").isDisabled(), true);
  await field("Source text").fill("Jo will publish the budget report on Friday. Sam will send the agenda on Monday. The team declined the office move.");
  await page.locator("#analysis-focus").fill("Decisions and commitments");
  for (const [kind, length] of [["Summary","Medium"],["Key takeaways","Detailed"],["Action items","Short"]]) {
    await button(kind).click();
    await button(length).click();
    const result = await generate("Analyze");
    for (const term of ["Friday","Monday"]) assert.match(result.response, new RegExp(term,"i"));
    if (kind === "Action items") {
      assert.match(result.response, /Jo.*(publish|report).*Friday/i);
      assert.match(result.response, /Sam.*(send|agenda).*Monday/i);
      assert.doesNotMatch(result.response, /(?:will|to) (?:organize|plan|move|relocate).*office/i);
    }
    await button("Edit analysis").click();
    await page.getByRole("textbox", {name: "Analysis output", exact: true}).fill(kind + " edited");
    await copied("Copy", kind + " edited");
  }
  await button("Settings").click();
  await button("Developer inspection").click();
  for (const title of ["Orchestrator","Interpreter","Evaluator","Generator","Execution timeline"])
    await page.getByRole("heading",{name:title,exact:true}).waitFor();
  await button("Close").click();
  await button("Back").click();
  await open("Chat");
  await field("Message").fill("Give me a hot take.");
  await generate("Send");
  await field("Message").fill("Politics.");
  const chat = await generate("Send");
  assert.match(chat.response,/politic/i);
  await page.getByRole("article").last().getByRole("button",{name:"Copy",exact:true}).click();
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()),chat.response);
  await page.reload();
  await open("Chat");
  assert.equal(await page.getByRole("article").count(), 4);
  await button("Clear conversation").click();
  await page.getByText("Start with a thought.").waitFor();
  assert.deepEqual(errors, []);
  console.log("Passed real email drafting and replying, all three analysis tasks, multi-turn chat, offline recovery, editing, clipboard, inspection, focus and persistence.");
} finally {
  if (id) await context.request.delete(new URL("api/conversations/" + id, base).href);
  await browser.close();
}
