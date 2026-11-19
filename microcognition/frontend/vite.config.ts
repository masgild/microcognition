import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  base: "./",
  worker: { format: "es" },
  build: { target: "es2022" },
  plugins: [react()],
  server: { proxy: { "/api/": "http://127.0.0.1:8100" } },
});
