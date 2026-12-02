import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

export default defineConfig(({ mode }) => {
  const snapshot = mode === "snapshot";
  return {
    base: snapshot ? "./" : "/",
    plugins: snapshot ? [viteSingleFile()] : [],
    build: {
      outDir: snapshot ? "../src/evalscope/static" : "../src/evalscope/static/live",
      emptyOutDir: !snapshot,
      manifest: !snapshot,
      modulePreload: false,
      rollupOptions: { input: snapshot ? "snapshot.html" : "index.html" }
    }
  };
});
