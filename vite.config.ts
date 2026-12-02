import { defineConfig } from "vite";

export default defineConfig({
  // the same page at / and at /video (the cat beside the video): Cloudflare serves video.html at
  // /video, and as there other paths are not found
  appType: "mpa",
  build: { target: "es2022", rolldownOptions: { input: ["index.html", "video.html"] } },
  server: { host: "127.0.0.1", port: 5327, strictPort: true },
  preview: { host: "127.0.0.1", port: 5327, strictPort: true },
});
