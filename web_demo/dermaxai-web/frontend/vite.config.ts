import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Khi chạy `npm run dev`, mọi lời gọi /api chuyển sang backend FastAPI ở cổng 8000.
export default defineConfig({
  // Bản GitHub Pages build với VITE_BASE=/GA-ECBM/ và VITE_STATIC=1.
  base: process.env.VITE_BASE || "/",
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
  build: { outDir: "dist", chunkSizeWarningLimit: 900 },
});
