// Run against a served production build. Each conversation gets a fresh browser context.
import { createRequire } from "node:module";
import { writeFile } from "node:fs/promises";
import { cpus } from "node:os";

const { chromium, devices } = createRequire(new URL("../frontend/package.json", import.meta.url))("playwright");
const [url, output, limit] = process.argv.slice(2);
if (!url || !output) throw Error("Usage: benchmark-chat.mjs APP_URL RESULTS.json [CONVERSATIONS]");

const conversations = [
  [
    ["fact", "What is the capital of France? Answer with only the city name.", /^Paris[.!]?$/i],
    ["follow-up", "What river runs through that city? Answer with only the river name.", /^(?:the )?(?:river Seine|Seine(?: river)?)[.!]?$/i],
    ["recall", "Which country did I ask about first? Answer with only the country name.", /^France[.!]?$/i],
  ],
  [
    ["extraction", "The Cedar team meets on Tuesday in room 14. Which room is the meeting in? Reply with the number alone.", /^14[.!]?$/],
    ["correction", "The meeting has moved to room 27. Give the new room number alone.", /^27[.!]?$/],
    ["retained-detail", "On what day does the Cedar team meet? Reply with the day alone.", /^Tuesday[.!]?$/i],
  ],
  [
    ["arithmetic", "I have 12 pencils, give away 5 and buy 3. What is my final pencil count? Reply with a number alone.", /^10[.!]?$/],
    ["subtraction", "Then I lose 4 pencils. What is my pencil count now? Reply with a number alone.", /^6[.!]?$/],
    ["missing-info", "What color are those pencils? If I didn't specify, reply only with unknown.", /^unknown[.!]?$/i],
  ],
  [
    ["explanation", "Why does a puddle gradually disappear on a sunny day?", /evaporat|water vapou?r/i],
    ["prediction", "Would an otherwise identical puddle in the shade usually dry faster or slower?", /slower|more slowly|longer/i],
    ["grounding", "We measured the sunny puddle at 20 minutes and the shaded one at 45 minutes. Summarize our observations in one sentence.", /(?=.*sun)(?=.*shad)(?=.*\b20\b)(?=.*\b45\b)/is],
  ],
];

const count = limit === undefined ? conversations.length : Number(limit);
if (!Number.isInteger(count) || count < 1 || count > conversations.length) {
  throw Error(`CONVERSATIONS must be an integer from 1 to ${conversations.length}`);
}
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ["--disable-gpu"] });
const mobile = process.env.BENCH_MOBILE === "1";
const report = { url, profile: mobile ? "Pixel 7 emulation" : "desktop", cpu: cpus()[0].model, chromium: browser.version(), conversations: [] };
try {
  for (const turns of conversations.slice(0, count)) {
    const page = await browser.newPage({ ...(mobile ? devices["Pixel 7"] : {}), reducedMotion: "reduce" });
    // Allow the same desktop CPU to exercise the app's smaller thread budgets.
    if (process.env.BENCH_BROWSER_CORES) {
      const cdp = await page.context().newCDPSession(page);
      await cdp.send("Emulation.setHardwareConcurrencyOverride", {
        hardwareConcurrency: Number(process.env.BENCH_BROWSER_CORES),
      });
    }
    page.setDefaultTimeout(120000);
    page.on("request", request => {
      const path = new URL(request.url()).pathname;
      if (path.endsWith(".gguf")) report.weights = path.split("/").pop();
    });
    await page.goto(url);
    const button = name => page.getByRole("button", { name, exact: true });
    await button("Chat").click();
    report.bundle ??= await page.locator('script[type="module"][src]').first().getAttribute("src");
    await page.getByText("CPU · on device", { exact: true }).waitFor({ state: "attached" });
    const results = [];
    report.conversations.push(results);
    for (const [id, prompt, expected] of turns) {
      await page.getByLabel("Message", { exact: true }).fill(prompt);
      // Observe browser DOM updates on its own clock, independent of Playwright polling.
      const timing = await page.evaluate(() => {
        const log = document.querySelector('[role="log"]');
        const existing = log.querySelectorAll(".reply-content").length;
        return new Promise((resolve, reject) => {
          let firstMs;
          const timer = setTimeout(() => { observer.disconnect(); reject(Error("Turn timed out")); }, 120000);
          const observer = new MutationObserver(() => {
            const replies = log.querySelectorAll(".reply-content .markdown");
            if (replies.length <= existing || !replies[existing].textContent.trim()) return;
            firstMs ??= performance.now() - start;
            if (log.querySelector(".pending-user-message, .typing-caret")) return;
            clearTimeout(timer);
            observer.disconnect();
            resolve({ firstMs, totalMs: performance.now() - start, text: replies[existing].innerText.trim() });
          });
          observer.observe(log, { childList: true, subtree: true, characterData: true });
          const start = performance.now();
          document.querySelector(".chat-composer").requestSubmit();
        });
      });
      await button("Settings").click();
      await button("Developer inspection").click();
      const trace = JSON.parse(await page.locator("section").filter({
        has: page.getByRole("heading", { name: "Generator", exact: true }),
      }).locator("pre").innerText());
      await button("Close").click();
      const generation = trace.flatMap(event => event.data?.calls ?? []).at(-1);
      if (generation && !generation.device.startsWith("WASM CPU")) {
        throw Error(`Missing CPU model trace for ${id}`);
      }
      const row = { id, prompt, expected: expected.toString(), ...timing, pass: expected.test(timing.text),
        model: generation?.model ?? null, device: generation?.device ?? null, generatedTokens: generation?.token_count ?? 0,
        promptTokens: generation?.prompt_tokens ?? 0, decodeTokensPerSecond: generation?.tokens_per_second, cachedPromptTokens: generation?.cached_prompt_tokens };
      results.push(row);
      await writeFile(output, JSON.stringify(report, null, 2) + "\n");
      console.log(id, row.firstMs.toFixed(0), row.totalMs.toFixed(0), row.pass, row.text);
    }
    await page.close();
  }
} finally {
  await browser.close();
}
