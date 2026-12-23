import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

const apiProxyTarget = process.env.VITE_PROXY_TARGET || "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    host: "0.0.0.0",
    allowedHosts: ["nomanda-envoy.me"],
    proxy: {
      "/api": {
        target: apiProxyTarget,
        ws: true,
        changeOrigin: true,
      },
      "/ns3-native": {
        target: apiProxyTarget,
        changeOrigin: true,
      },
    },
  },
  build: {
    // public/ only holds the archived Axure prototype, which the application no longer loads
    copyPublicDir: false,
    chunkSizeWarningLimit: 900,
  },
  base: "./",
});
