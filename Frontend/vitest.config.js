import { defineConfig, mergeConfig } from 'vitest/config'
import viteConfig from './vite.config.js'

// Component tests render into jsdom. The node:test suites in tests/*.test.mjs
// run separately under `node --test`; see the scripts in package.json.
export default mergeConfig(viteConfig, defineConfig({
  test: {
    environment: 'jsdom',
    include: ['tests/dom/**/*.test.jsx'],
    setupFiles: ['./tests/dom/setup.js'],
  },
}))
