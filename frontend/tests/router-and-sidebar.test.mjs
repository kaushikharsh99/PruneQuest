import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

test('router parses deep links and Sidebar renders grouped navigation', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('../', import.meta.url)),
    server: { middlewareMode: true, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => server.close());
  const { parseRoute, buildRoutePath } = await server.ssrLoadModule('/src/utils/router.ts');
  const { Sidebar } = await server.ssrLoadModule('/src/components/Sidebar.tsx');

  assert.deepEqual(parseRoute('/'), { tab: 'home' });
  assert.deepEqual(parseRoute('/new'), { tab: 'new' });
  assert.deepEqual(parseRoute('/recipes'), { tab: 'recipes' });
  assert.deepEqual(parseRoute('/library'), { tab: 'library' });
  assert.deepEqual(parseRoute('/models'), { tab: 'models' });
  assert.deepEqual(parseRoute('/settings'), { tab: 'settings' });
  assert.deepEqual(parseRoute('/runs/run%201/live'), { tab: 'running', runId: 'run 1' });
  assert.deepEqual(parseRoute('/runs/run-42'), { tab: 'results', runId: 'run-42' });
  assert.equal(buildRoutePath('running', 'run 1'), '/runs/run%201/live');
  assert.equal(buildRoutePath('results', 'run-42'), '/runs/run-42');

  const html = renderToStaticMarkup(createElement(Sidebar, {
    currentTab: 'library',
    onNavigate: () => {},
    onOpenCommandPalette: () => {},
    hasActiveJob: true,
    activeRunId: 'run-1',
    latestRunId: 'run-1',
    collapsed: false,
    onToggleCollapse: () => {},
  }));
  assert.match(html, /Workspace/);
  assert.match(html, /Inspect/);
  assert.match(html, /System/);
  assert.match(html, /Models &amp; Cache/);
  assert.match(html, /Settings/);
  assert.match(html, /⌘K/);
});
