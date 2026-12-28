import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ROOT, "");
  // public/models (~110 MB, from ml/export_web.py) is only for local testing; a deployed in-browser build loads
  // the models from VITE_MODEL_URL (e.g. a Hugging Face model repo), so it is not copied into dist/.
  const remoteModels = /^https?:/.test(env.VITE_MODEL_URL || "");
  // cross-origin isolation lets ONNX Runtime use several threads (background removal ~3x faster)
  const isolation = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "credentialless" };
  return {
    plugins: [react(), tailwindcss()],
    server: { headers: env.VITE_LOCAL === "1" ? isolation : {} },
    preview: { headers: env.VITE_LOCAL === "1" ? isolation : {} },
    // let ONNX Runtime find its .wasm next to itself (pre-bundling moves the JS and breaks that lookup)
    optimizeDeps: { exclude: ["onnxruntime-web"] },
    build: { copyPublicDir: !remoteModels && env.VITE_LOCAL === "1" },
  };
});
