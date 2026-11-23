// Evaluate the CPU interpreter and reranker against labeled retrieval examples.
import {createRequire} from "node:module";
import {readFile, readdir, writeFile} from "node:fs/promises";

const [url, output] = process.argv.slice(2);
if (!url || !output) throw Error("Usage: node evaluate.mjs APP_URL RESULTS.json");
const {firefox} = createRequire(new URL("../../frontend/package.json", import.meta.url))("playwright");
const read = async name => JSON.parse(await readFile(new URL(name, import.meta.url), "utf8"));
const retrieval = await read("./retrieval.json");
const browser = await firefox.launch();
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
  const results = {browser:browser.version(), retrieval:[]};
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
} finally { await browser.close(); }
