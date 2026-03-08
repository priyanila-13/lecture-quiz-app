import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    // No proxy needed — React calls Flask directly at localhost:5000
    // Flask handles all ML processing locally
    // Claude API is only called at Hierarchical RAG Level 4 (last resort),
    // controlled entirely by the Python backend
  },
})
