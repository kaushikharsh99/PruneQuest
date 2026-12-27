import assert from 'node:assert/strict';
import fs from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

test('theme helper resolves modes, ToastStack is accessible, and reduced-motion CSS exists', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('../', import.meta.url)),
    server: { middlewareMode: true, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => server.close());
  const { resolveTheme } = await server.ssrLoadModule('/src/utils/theme.ts');
  const { ToastStack } = await server.ssrLoadModule('/src/components/ToastStack.tsx');

  assert.equal(resolveTheme('light', true), 'light');
  assert.equal(resolveTheme('dark', false), 'dark');
  assert.equal(resolveTheme('system', true), 'dark');
  assert.equal(resolveTheme('system', false), 'light');

  const html = renderToStaticMarkup(createElement(ToastStack, {
    toasts: [
      { id: '1', title: 'Run complete', message: 'Saved checkpoint', variant: 'success' },
      { id: '2', title: 'Export failed', message: 'Missing backend', variant: 'error' },
    ],
    onDismiss: () => {},
  }));
  assert.match(html, /role="status"/);
  assert.match(html, /role="alert"/);
  assert.match(html, /Run complete/);
  assert.match(html, /Export failed/);

  const css = fs.readFileSync(fileURLToPath(new URL('../src/index.css', import.meta.url)), 'utf-8');
  assert.match(css, /prefers-reduced-motion:\s*reduce/);
  assert.match(css, /\.dark\s*\{/);
});
