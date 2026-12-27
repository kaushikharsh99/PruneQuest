import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

test('MetricCard, device formatters, and zero-baseline helper work cleanly', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('../', import.meta.url)),
    server: { middlewareMode: true, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => server.close());

  const { MetricCard } = await server.ssrLoadModule('/src/components/MetricCard.tsx');
  const { formatDeviceLabel, formatDeviceMemory, isZeroBaselineRun } = await server.ssrLoadModule('/src/utils/formatters.ts');

  const cardHtml = renderToStaticMarkup(createElement(MetricCard, {
    label: 'Compression',
    value: '-24.5%',
    subtext: '0.50B -> 0.38B',
    variant: 'compact',
  }));
  assert.match(cardHtml, /tabular-nums/);
  assert.match(cardHtml, /-24\.5%/);

  assert.equal(
    formatDeviceLabel({ cuda_available: false, mps_available: true, backend: 'mps', device_name: 'Apple Silicon (MPS)' }),
    'Apple Silicon (MPS)'
  );
  assert.equal(
    formatDeviceLabel({ cuda_available: false, backend: 'xpu', device_name: 'Intel XPU' }),
    'Intel XPU'
  );
  assert.equal(
    formatDeviceMemory({ cuda_available: false, vram_total_gb: 0, vram_free_gb: 0, ram_free_gb: 12.0, ram_total_gb: 16.0 }),
    '12.0 / 16.0 GB RAM'
  );
  assert.equal(isZeroBaselineRun({ zero_baseline: true }), true);
  assert.equal(isZeroBaselineRun({ baseline_accuracy: 0, original_parameters: 1000 }), true);
  assert.equal(isZeroBaselineRun({ baseline_accuracy: 0.4, original_parameters: 1000 }), false);
});
