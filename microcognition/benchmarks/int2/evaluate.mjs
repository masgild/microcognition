// Run against a served production build or a local Vite server with the browser GPU provider. Use &gpu=webgl to fix the backend.
import {createRequire} from "node:module";
import {readFile, readdir, writeFile} from "node:fs/promises";
import {cases, score} from "../cases.mjs";

const [url, output] = process.argv.slice(2);
if (!url || !output) throw Error("Usage: node evaluate.mjs APP_URL RESULTS.json");
const {firefox} = createRequire(new URL("../../frontend/package.json", import.meta.url))("playwright");
const read = async name => JSON.parse(await readFile(new URL(name, import.meta.url), "utf8"));
const prompts = await read("../baseline-requests.json");
const retrieval = await read("./retrieval.json");
const browser = await firefox.launch({headless: false, firefoxUserPrefs: {"dom.serviceWorkers.enabled": false}});
try {
  const page = await browser.newPage();
  await page.goto(url);
  const assets = await readdir(new URL("../../frontend/dist/assets/", import.meta.url));
  const provider = assets.find(name => /^models-.*\.js$/.test(name));
  if (!provider) throw Error("Build the frontend first");
  await page.evaluate(async name => {
    const module = await import(new URL("assets/" + name, document.baseURI).href);
    const api = module.infer ? module : Object.values(module).find(value => typeof value?.infer === "function");
    window.callModel = call => api.infer(call, new AbortController().signal);
  }, provider);
  const call = args => page.evaluate(request => window.callModel(request), args);
  const results = {browser:browser.version(), retrieval:[], generation:[]};
  const save = () => writeFile(output, JSON.stringify(results, null, 2) + "\n");
  for (const [query,positive,negative] of retrieval) {
    const vectors = [];
    for (const text of [query,positive,negative]) vectors.push(await call({op:"embed",text}));
    const similarity = other => other.reduce((sum,x,i) => sum+x*vectors[0][i],0);
    const rank = passage => call({op:"rank",query,passage});
    const row = {query, embed:[similarity(vectors[1]),similarity(vectors[2])],rank:[await rank(positive),await rank(negative)]};
    if (![...row.embed,...row.rank].every(Number.isFinite)) throw Error("Non-finite score");
    results.retrieval.push(row);
  }
  await save();
  for (const test of cases) {
    const {system,prompt} = prompts[test.id];
    const messages = [{role:"system",content:system},...(test.history ?? []),{role:"user",content:prompt}];
    const reply = await call({op:"generate",messages,temperature:{chat:0.35,email:0.3,analyze:0.2}[test.task],
      max_tokens: {chat:192,email:256,analyze:512}[test.task],timeout_ms:150000,seed:42,think:false});
    if (!reply.text) throw Error("Missing completion for " + test.id);
    results.model = reply.model;
    results.generation.push({id:test.id,text:reply.text, ...score(test,reply.text,reply.token_count === ({chat:192,email:256,analyze:512}[test.task]) ? "length" : "stop")});
    await save();
    console.log(test.id,results.generation.at(-1).pass);
  }
} finally { await browser.close(); }
