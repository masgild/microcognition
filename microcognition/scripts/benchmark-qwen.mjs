import { createServer } from "node:http";
import { createReadStream, existsSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { cases, score } from "../benchmarks/cases.mjs";

const require = createRequire(new URL("../frontend/package.json", import.meta.url));
const {chromium} = require("playwright");
const ts = require("typescript");
const root = fileURLToPath(new URL("../../", import.meta.url));
const mode = process.env.BENCH_MODE || "runtime";
const output = resolve(process.env.BENCH_OUTPUT || `${root}/.cache/qwen-${mode}.json`);
const model = process.env.MICROCOGNITION_TEST_MODEL || resolve(root,"microcognition/frontend/public/int2-v2/qwen.gguf");
if (!existsSync(model)) throw new Error("Set MICROCOGNITION_TEST_MODEL to the existing GGUF.");
const modules = {};
const baselineRequests = JSON.parse(readFileSync(resolve(root,"microcognition/benchmarks/baseline-requests.json"),"utf8"));
for (const name of ["workspace", "context", "memoryStorage", "inference"]) {
  modules[`/${name}.js`] = ts.transpileModule(readFileSync(resolve(root,`microcognition/frontend/src/${name}.ts`),"utf8"),{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ES2022}}).outputText;
}
const server = createServer((req,res)=> {
  res.setHeader("Cross-Origin-Opener-Policy","same-origin");
  res.setHeader("Cross-Origin-Embedder-Policy","require-corp");
  const files = {"/runtime.js":require.resolve("@wllama/wllama/esm/index.js"),"/wllama.wasm":require.resolve("@wllama/wllama/esm/wasm/wllama.wasm"),"/model.gguf":model};
  const file = files[req.url];
  res.setHeader("Content-Type",req.url.endsWith(".js")?"text/javascript":req.url.endsWith(".wasm")?"application/wasm":"text/html");
  if(file) { const stream=createReadStream(file); res.on("close",()=>stream.destroy()); stream.pipe(res); }
  else if(modules[req.url]) res.end(modules[req.url]);
  else if(req.url==="/") res.end("<!doctype html><title>MicroCognition benchmark</title>");
  else {res.statusCode=404;res.end();}
});
await new Promise(done=>server.listen(0,"127.0.0.1",done));
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH,headless:true,args:["--no-sandbox","--disable-dev-shm-usage"]});
const results=[];
try {
  const page=await browser.newPage();
  await page.goto(`http://127.0.0.1:${server.address().port}`);
  await page.exposeFunction("record",result=>{
    const test=cases.find(test=>test.id===result.id);
    const row={...result,...(test?score(test,result.text,result.finishReason):{})};
    results.push(row);
    writeFileSync(output,JSON.stringify({mode,created:new Date().toISOString(),results},null,2));
    console.log(`${row.config} ${row.id} seed=${row.seed} ${row.timings?.predicted_per_second?.toFixed(1)} tok/s first=${row.firstMs.toFixed(0)}ms ${row.pass ? "PASS" : JSON.stringify(row.failures)}`);
  });
  await page.evaluate(async ({cases,mode,configs,seeds,filter,baselineRequests})=> {
    const {Wllama,CacheManager}=await import("/runtime.js");
    const {MemoryModelStorage}=await import("/memoryStorage.js");
    const {emailRequest,analysisRequest}=await import("/workspace.js");
    const {prepareMessages}=await import("/context.js");
    const {generationParams}=await import("/inference.js");
    const blob=await (await fetch("/model.gguf")).blob();
    for(const config of configs) {
      const engine=new Wllama({default:location.origin+"/wllama.wasm"},{logger:{debug(){},log(){},warn(){},error(){}},suppressNativeLog:true,allowOffline:true,cacheManager:new CacheManager([new MemoryModelStorage()])});
      await engine.loadModel([blob],{n_ctx:4096,n_gpu_layers:0,...config.load});
      for(const test of cases.filter(test=>filter?new RegExp(filter).test(test.id):mode!=="runtime"||["chat-reason","email-reply","analysis-summary"].includes(test.id))) {
        let request;
        if(test.task==="email") request=emailRequest(test.input);
        else if(test.task==="analyze") request=analysisRequest(test.source,test.focus,test.kind,test.length);
        if(config.prompts === "baseline") request=baselineRequests[test.id];
        if(config.prompts === "natural") {
          request = {system:"You are a helpful assistant.",prompt:test.prompt};
          if(test.task === "email") {
            const i=test.input;
            request.prompt=`Write a ${i.tone.toLowerCase()} email from ${i.from} to ${i.to}.\n\n${i.context?`The email you received:\n${i.context}\n\n`:""}In your email, tell ${i.to}: ${i.points}\n\nSubject: ${i.subject}\nWrite only the email, starting with Subject: and ending with ${i.from}. ${i.length === "Short" ? "Keep it under 60 words." : i.length === "Medium" ? "Use about 100 words." : "Use up to 200 words."}`;
          } else if(test.task === "analyze") {
            request.prompt=`Text:\n${test.source}\n\n${test.kind === "Action items" ? "What tasks will people do, and by when? List the person, task and deadline for each commitment. If there are no tasks, say so." : test.kind === "Summary" ? "Summarize the text, then list three key takeaways." : "List the key takeaways."} ${test.focus ? `Focus on ${test.focus}.` : ""} Use only facts from the text.`;
          }
        }
        const history=[...(test.history||[]),{role:"user",content:request?.prompt||test.prompt}].map(m=>({...m,status:"complete"}));
        const messages=prepareMessages(history,request?.system);
        for(const seed of seeds) {
          let text="",firstMs=0,timings,usage,finishReason;
          const start=performance.now();
          const sampling={max_tokens:384,temperature:0.7,top_p:0.9,penalty_repeat:1.1,...(config.profile?generationParams({task:test.task,length:test.input?.length||test.length}):{}),...config.sampling?.[test.task]};
          const complete = config.raw ? engine.createCompletion.bind(engine) : engine.createChatCompletion.bind(engine);
          const input = config.raw
            ? {prompt:messages.map(m=>`<|im_start|>${m.role}\n${m.content}<|im_end|>\n`).join("")+"<|im_start|>assistant\n"}
            : {messages};
          await complete({...input,...sampling,seed,cache_prompt:config.cache??true,stream:true,onData(chunk){
            const delta=chunk.choices?.[0]?.delta?.content ?? chunk.choices?.[0]?.text;
            if(delta){if(!firstMs)firstMs=performance.now()-start;text+=delta;}
            if(chunk.timings)timings=chunk.timings;
            if(chunk.usage)usage=chunk.usage;
            if(chunk.choices?.[0]?.finish_reason)finishReason=chunk.choices[0].finish_reason;
          }});
          await window.record({config:config.name,load:config.load,id:test.id,task:test.task,seed,sampling,messages,text,firstMs,totalMs:performance.now()-start,timings,usage,finishReason,multithread:engine.isMultithread()});
        }
      }
      await engine.exit();
    }
  },{cases,mode,baselineRequests,filter:process.env.BENCH_FILTER,seeds:JSON.parse(process.env.BENCH_SEEDS||"[42,123]"),configs:JSON.parse(process.env.BENCH_CONFIGS||JSON.stringify(mode==="runtime"?[
    {name:"baseline",prompts:"baseline",load:{n_threads:1,n_batch:128,n_ubatch:128}},
    {name:"2-threads",prompts:"baseline",load:{n_threads:2,n_batch:128,n_ubatch:128,n_parallel:1}},
    {name:"4-threads",prompts:"baseline",load:{n_threads:4,n_batch:128,n_ubatch:128,n_parallel:1}},
    {name:"8-threads",prompts:"baseline",load:{n_threads:8,n_batch:128,n_ubatch:128,n_parallel:1}},
    {name:"4-threads-batch512",prompts:"baseline",load:{n_threads:4,n_batch:512,n_ubatch:512,n_parallel:1}},
  ]:[
    {name:"baseline-prompts",prompts:"baseline",load:{n_threads:8,n_batch:128,n_ubatch:128,n_parallel:1}},
    {name:"task-tuned",profile:true,load:{n_threads:8,n_batch:128,n_ubatch:128,n_parallel:1}},
  ]))});
} finally {
  await browser.close();
  await new Promise(done=>server.close(done));
}
console.log(`Saved ${results.length} real-model results to ${output}`);
