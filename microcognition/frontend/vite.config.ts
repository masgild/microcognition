import { cp } from "node:fs/promises";
import { basename, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const isolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  base: "./",
  worker: { format: "es" },
  build: { target: "es2022", copyPublicDir: false },
  plugins: [
    react(),
    {
      name: "copy-browser-assets",
      apply: "build",
      async writeBundle({ dir }) {
        const publicDir = fileURLToPath(new URL("./public", import.meta.url));
        const encoderDir = resolve(publicDir, "int2-v2");
        await cp(publicDir, dir ?? resolve(publicDir, "../dist"), {
          recursive: true,
          // Only the two encoder artifacts belong in this directory in the published build.
          filter: src => dirname(src) !== encoderDir || ["tinybert.mci", "potion.mci"].includes(basename(src)),
        });
      },
    },
  ],
  server: { headers: isolationHeaders },
  preview: { headers: isolationHeaders },
});
