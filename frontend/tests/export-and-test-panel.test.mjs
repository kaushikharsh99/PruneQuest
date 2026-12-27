import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

test('ExportAndTestPanel renders quantization options and prompt test tab', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('../', import.meta.url)),
    server: { middlewareMode: true, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => server.close());
  const { ExportAndTestPanel } = await server.ssrLoadModule('/src/components/ExportAndTestPanel.tsx');

  const initialOptions = {
    run_id: 'run-1',
    model_id: 'Qwen/Qwen2.5-0.5B-Instruct',
    best_checkpoint: '/runs/run-1/best_checkpoint',
    checkpoint_available: true,
    methods: [
      { id: 'gguf', label: 'GGUF (llama.cpp / Ollama)', available: true, requirement_hint: 'Ready', needs_calibration: false, supports_gguf_outtype: true },
      { id: 'bnb-4bit', label: 'bitsandbytes 4-bit', available: false, requirement_hint: 'Install bitsandbytes', default_bits: 4, needs_calibration: false, supports_gguf_outtype: false },
    ],
    gguf_outtypes: ['q8_0', 'f16'],
    existing_exports: [],
    checkpoint_snippets: { vllm_command: 'vllm serve /runs/run-1/best_checkpoint --host 127.0.0.1 --port 8000' },
  };

  const exportHtml = renderToStaticMarkup(createElement(ExportAndTestPanel, {
    runId: 'run-1',
    modelId: 'Qwen/Qwen2.5-0.5B-Instruct',
    initialTab: 'export',
    initialOptions,
  }));
  assert.match(exportHtml, /GGUF \(llama\.cpp \/ Ollama\)/);
  assert.match(exportHtml, /Ready/);
  assert.match(exportHtml, /Dep missing/);
  assert.match(exportHtml, /vllm serve/);

  const promptHtml = renderToStaticMarkup(createElement(ExportAndTestPanel, {
    runId: 'run-1',
    modelId: 'Qwen/Qwen2.5-0.5B-Instruct',
    initialTab: 'prompt',
    initialOptions,
  }));
  assert.match(promptHtml, /Unload \/ Free VRAM/);
  assert.match(promptHtml, /Presets:/);
  assert.match(promptHtml, /Compare against baseline \(Model Battle\)/);
  assert.match(promptHtml, /Multi-turn chat/);
  assert.match(promptHtml, /Chat template &amp; system prompt/);
  assert.match(promptHtml, /Run Prompt Check/);

  const apiHtml = renderToStaticMarkup(createElement(ExportAndTestPanel, {
    runId: 'run-1',
    modelId: 'Qwen/Qwen2.5-0.5B-Instruct',
    initialTab: 'api',
    initialOptions,
  }));
  assert.match(apiHtml, /OpenAI-Compatible Serving Keys/);
  assert.match(apiHtml, /Create API Key/);
  assert.match(apiHtml, /\/v1\/chat\/completions/);
});
