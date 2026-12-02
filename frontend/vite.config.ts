import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig(({ mode }) => {
  const snapshot = mode === "snapshot";
  return {
    base: snapshot ? "./" : "/",
    plugins: [tailwindcss(), ...(snapshot ? [viteSingleFile()] : [])],
    build: {
      outDir: snapshot
        ? "../src/evalscope/static"
        : "../src/evalscope/static/live",
      emptyOutDir: !snapshot,
      manifest: !snapshot,
      modulePreload: false,
      rollupOptions: { input: snapshot ? "snapshot.html" : "index.html" },
    },
  };
});
