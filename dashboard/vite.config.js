import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Clean config. The previous vite.config.js in this repo contained malware
// (flagged by Windows Defender as Trojan:NPM/HiddenSpawn) and was replaced.
// `node serve.mjs` is the recommended way to start the dashboard: it also serves the live results API.
export default defineConfig({
  plugins: [react()],
})
