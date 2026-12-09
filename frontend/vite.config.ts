import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// /api/* goes to the FastAPI backend (uvicorn on :8000), so the browser needs no CORS.
// The same proxy serves `vite preview` (the built app) for demos.
const proxy = {
  '/api': { target: 'http://localhost:8000', rewrite: (p: string) => p.replace(/^\/api/, '') },
}
// public links for demos: VS Code port forwarding (devtunnels.ms) or a Cloudflare quick tunnel
const allowedHosts = ['localhost', '.devtunnels.ms', '.trycloudflare.com']

export default defineConfig({
  plugins: [react()],
  server: { proxy, allowedHosts },
  preview: { proxy, allowedHosts, port: 4173 },
})
