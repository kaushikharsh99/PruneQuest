import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

test('runPhases derives stepper stage and HomePage renders onboarding checklist', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('../', import.meta.url)),
    server: { middlewareMode: true, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => server.close());
  const { derivePhaseIndex, formatElapsedSeconds } = await server.ssrLoadModule('/src/utils/runPhases.ts');
  const { HomePage } = await server.ssrLoadModule('/src/pages/HomePage.tsx');

  assert.equal(derivePhaseIndex([], 'running'), 1);
  assert.equal(derivePhaseIndex([{ phase: 'screening', event_type: 'candidate_pruned' }], 'running'), 3);
  assert.equal(derivePhaseIndex([{ event_type: 'validation_completed' }], 'running'), 4);
  assert.equal(derivePhaseIndex([], 'completed'), 6);
  assert.equal(formatElapsedSeconds(125), '2m 5s');

  const html = renderToStaticMarkup(createElement(HomePage, {
    recentRuns: [],
    activeJob: { active: false, job: null },
    recipes: [],
    onNavigate: () => {},
  }));
  assert.match(html, /Quick-Start Checklist/);
  assert.match(html, /Storage &amp; Model Cache/);
});
