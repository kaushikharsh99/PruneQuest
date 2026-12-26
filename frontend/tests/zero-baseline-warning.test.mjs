import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

test('ZeroBaselineBanner renders accessible warning alert', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('../', import.meta.url)),
    server: { middlewareMode: true, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => server.close());
  const { ZeroBaselineBanner } = await server.ssrLoadModule('/src/components/ZeroBaselineBanner.tsx');

  const html = renderToStaticMarkup(createElement(ZeroBaselineBanner, { benchmark: 'gsm8k' }));
  assert.match(html, /role="alert"/);
  assert.match(html, /0\.0%/);
  assert.match(html, /gsm8k/);
  assert.match(html, /retention cannot be meaningfully computed/i);
});
