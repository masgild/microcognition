// wllama always constructs a cache manager, even when loading a Blob directly.
// Keep that manager in memory for local files so OPFS is never required.
export class MemoryModelStorage {
  private files = new Map<string, Blob>();

  isSupported() {
    return true;
  }
  async read(key: string) {
    return this.files.get(key) ?? null;
  }
  async write(key: string, stream: ReadableStream) {
    this.files.set(key, await new Response(stream).blob());
  }
  async getSize(key: string) {
    return this.files.get(key)?.size ?? -1;
  }
  async list() {
    return [...this.files].map(([key, blob]) => ({ key, size: blob.size }));
  }
  async delete(key: string) {
    this.files.delete(key);
  }
}
