import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// /api/* goes to the FastAPI backend (uvicorn on :8000), so the browser needs no CORS
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': { target: 'http://localhost:8000', rewrite: (p) => p.replace(/^\/api/, '') },
    },
  },
})
