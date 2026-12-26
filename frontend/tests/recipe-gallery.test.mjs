import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

test('RecipeGallery renders cards with VRAM and strategy badges', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('../', import.meta.url)),
    server: { middlewareMode: true, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => server.close());
  const { RecipeGallery } = await server.ssrLoadModule('/src/components/RecipeGallery.tsx');

  const html = renderToStaticMarkup(createElement(RecipeGallery, {
    selectedRecipeId: 'r1',
    onSelect: () => {},
    recipes: [
      {
        id: 'r1',
        title: 'Qwen 2.5 0.5B — Fast Smoke Check',
        family: 'qwen2',
        model_id: 'Qwen/Qwen2.5-0.5B-Instruct',
        params_label: '0.49B',
        benchmark: 'gsm8k',
        retain: 0.95,
        preset: 'quick',
        strategy: 'auto',
        estimated_min_vram_gb: 3.0,
        recommended_device: 'auto',
        description: 'T4-friendly smoke check.',
        tags: ['starter'],
        requires_eval_extra: false,
        cli_command: 'prunequest optimize Qwen/Qwen2.5-0.5B-Instruct',
      },
      {
        id: 'r2',
        title: 'Mistral 7B — Conservative Depth Pruning',
        family: 'mistral',
        model_id: 'mistralai/Mistral-7B-v0.1',
        params_label: '7.24B',
        benchmark: 'arc_challenge',
        retain: 0.99,
        preset: 'thorough',
        strategy: 'block',
        estimated_min_vram_gb: 14.0,
        recommended_device: 'auto',
        description: 'Depth pruning recipe.',
        tags: ['7b'],
        requires_eval_extra: true,
        cli_command: 'prunequest optimize mistralai/Mistral-7B-v0.1',
      },
    ],
  }));

  assert.match(html, /Quick-Start Recipe Gallery/);
  assert.match(html, /~3\.0 GB VRAM/);
  assert.match(html, /eval extra/);
  assert.match(html, /≥95% target/);
});
