// A session-only ByteSource. The worker releases the backing array after GPU upload.
export async function sessionFile(url, decodedBytes, onProgress, signal) {
  const response = await fetch(url, {signal, cache: "no-store", referrerPolicy: "no-referrer"});
  if (response.status !== 200 || !response.body) {
    await response.body?.cancel();
    throw new Error(`Expected the complete model file from ${url} (HTTP ${response.status}).`);
  }
  const encoding = response.headers.get("Content-Encoding");
  const length = response.headers.get("Content-Length");
  // A CORS response can expose the compressed length while hiding Content-Encoding.
  const identity = response.type !== "cors" && (!encoding || encoding.toLowerCase() === "identity");
  const expected = decodedBytes ?? (identity && length !== null ? Number(length) : undefined);
  let bytes;
  if (Number.isSafeInteger(expected) && expected >= 0) {
    const reader = response.body.getReader();
    let offset = 0;
    try {
      bytes = new Uint8Array(expected);
      for (;;) {
        const {value, done} = await reader.read();
        if (done) break;
        if (offset + value.byteLength > expected) throw Error(`Model download exceeds ${expected} bytes.`);
        bytes.set(value, offset);
        offset += value.byteLength;
        onProgress(offset, expected);
      }
      if (offset !== expected) throw Error(`Model download ended at ${offset} of ${expected} bytes.`);
    } catch (error) {
      await reader.cancel().catch(() => {});
      throw error;
    } finally {
      reader.releaseLock();
    }
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
    onProgress(bytes.length, bytes.length);
  }
  return {
    sessionOnly: true,
    size: bytes.length,
    text: async () => new TextDecoder().decode(bytes),
    read: async (offset, length) => {
      if (offset < 0 || length < 0 || offset + length > bytes.length) throw RangeError("Invalid model read");
      return bytes.slice(offset, offset + length);
    }
  };
}
