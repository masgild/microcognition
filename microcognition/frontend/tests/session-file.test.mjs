import assert from "node:assert/strict";
import test from "node:test";
import {sessionFile} from "../int2/session-file.js";

function download(t, contents, expected, headers = {}, type = "basic") {
  const response = new Response(Uint8Array.from(contents), {headers});
  Object.defineProperty(response, "type", {value:type});
  const signal = new AbortController().signal;
  t.mock.method(globalThis, "fetch", async (_url, options) => {
    assert.equal(options.signal, signal);
    assert.equal(options.cache, "no-store");
    return response;
  });
  return sessionFile("https://example.test/model", expected, () => {}, signal);
}

test("session weights use decoded size and independent tensor slices", async t => {
  const file = await download(t, [1, 2, 3, 4], 4, {"Content-Encoding":"gzip", "Content-Length":"24"});
  const read = await file.read(1, 2);
  read.fill(0);
  assert.deepEqual(await file.read(0, 4), Uint8Array.of(1, 2, 3, 4));
  await assert.rejects(file.read(3, 2), RangeError);
});

for (const length of [1, 3]) {
  test(`session load rejects ${length} bytes for a two-byte model`, async t => {
    await assert.rejects(download(t, Array(length).fill(0), 2), /Model download/);
  });
}

test("tokenizer loads when CORS hides the encoding of a compressed response", async t => {
  const file = await download(t, [65, 66], undefined, {"Content-Length":"22"}, "cors");
  assert.equal(await file.text(), "AB");
});
