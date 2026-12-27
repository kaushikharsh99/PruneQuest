import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

test('configExport builds CLI commands and round-trips YAML configs cleanly', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('../', import.meta.url)),
    server: { middlewareMode: true, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => server.close());
  const { buildCliCommand, serializeConfigYaml, parseConfigYaml } = await server.ssrLoadModule(
    '/src/utils/configExport.ts'
  );

  const req = {
    model_id: 'Qwen/Qwen2.5-0.5B-Instruct',
    benchmark: 'gsm8k',
    retain: 0.95,
    preset: 'quick',
    strategy: 'flap',
    device: 'cuda:0',
    metric: 'math_verify',
    allow_zero_baseline: true,
  };

  const cli = buildCliCommand(req);
  assert.match(cli, /^prunequest optimize Qwen\/Qwen2\.5-0\.5B-Instruct/);
  assert.match(cli, /--benchmark gsm8k/);
  assert.match(cli, /--retain 0\.95/);
  assert.match(cli, /--allow-zero-baseline/);

  const yaml = serializeConfigYaml(req);
  const parsed = parseConfigYaml(yaml);
  assert.equal(parsed.model_id, req.model_id);
  assert.equal(parsed.benchmark, req.benchmark);
  assert.equal(parsed.retain, req.retain);
  assert.equal(parsed.preset, req.preset);
  assert.equal(parsed.strategy, req.strategy);
  assert.equal(parsed.metric, req.metric);
  assert.equal(parsed.allow_zero_baseline, true);
});
