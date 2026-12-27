import { StartOptimizationRequest } from '../types';

function shellQuote(value: string): string {
  if (/^[a-zA-Z0-9._/:=-]+$/.test(value)) return value;
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

export function buildCliCommand(req: StartOptimizationRequest): string {
  const parts = ['prunequest', 'optimize', shellQuote(req.model_id.trim())];
  if (req.dataset?.trim()) {
    parts.push('--dataset', shellQuote(req.dataset.trim()));
  } else if (req.benchmark?.trim()) {
    parts.push('--benchmark', shellQuote(req.benchmark.trim()));
  }
  if (req.retain !== undefined) parts.push('--retain', String(req.retain));
  if (req.preset) parts.push('--preset', shellQuote(req.preset));
  if (req.strategy) parts.push('--strategy', shellQuote(req.strategy));
  if (req.device) parts.push('--device', shellQuote(req.device));
  if (req.batch_size) parts.push('--batch-size', String(req.batch_size));
  if (req.max_iterations) parts.push('--max-iterations', String(req.max_iterations));
  if (req.calibration_dataset?.trim()) {
    parts.push('--calibration-dataset', shellQuote(req.calibration_dataset.trim()));
  }
  if (req.metric?.trim()) parts.push('--metric', shellQuote(req.metric.trim()));
  if (req.split?.trim()) parts.push('--split', shellQuote(req.split.trim()));
  if (req.input_column?.trim()) parts.push('--input-column', shellQuote(req.input_column.trim()));
  if (req.target_column?.trim()) parts.push('--target-column', shellQuote(req.target_column.trim()));
  if (req.model_revision?.trim()) parts.push('--revision', shellQuote(req.model_revision.trim()));
  if (req.output_dir?.trim()) parts.push('--output', shellQuote(req.output_dir.trim()));
  if (req.allow_zero_baseline) parts.push('--allow-zero-baseline');
  return parts.join(' ');
}

export function serializeConfigYaml(req: StartOptimizationRequest): string {
  const lines: string[] = [
    'model:',
    `  model_id: ${JSON.stringify(req.model_id)}`,
  ];
  if (req.model_revision?.trim()) lines.push(`  revision: ${JSON.stringify(req.model_revision.trim())}`);
  if (req.dataset?.trim()) {
    lines.push('dataset:');
    lines.push(`  source: ${JSON.stringify(req.dataset.trim())}`);
    if (req.input_column?.trim()) lines.push(`  input_column: ${JSON.stringify(req.input_column.trim())}`);
    if (req.target_column?.trim()) lines.push(`  target_column: ${JSON.stringify(req.target_column.trim())}`);
    if (req.split?.trim()) lines.push(`  split: ${JSON.stringify(req.split.trim())}`);
  } else {
    lines.push('benchmark:');
    lines.push(`  name: ${JSON.stringify(req.benchmark || 'gsm8k')}`);
    if (req.metric?.trim()) lines.push(`  metric: ${JSON.stringify(req.metric.trim())}`);
  }
  lines.push('optimization:');
  lines.push(`  preset: ${JSON.stringify(req.preset || 'balanced')}`);
  lines.push(`  strategy: ${JSON.stringify(req.strategy || 'auto')}`);
  lines.push(`  device: ${JSON.stringify(req.device || 'auto')}`);
  lines.push(`  retention_target: ${req.retain ?? 0.99}`);
  if (req.batch_size) lines.push(`  batch_size: ${req.batch_size}`);
  if (req.max_iterations) lines.push(`  max_iterations: ${req.max_iterations}`);
  if (req.calibration_dataset?.trim()) {
    lines.push(`  calibration_dataset: ${JSON.stringify(req.calibration_dataset.trim())}`);
  }
  if (req.output_dir?.trim()) lines.push(`  output_dir: ${JSON.stringify(req.output_dir.trim())}`);
  if (req.allow_zero_baseline) lines.push('  allow_zero_baseline: true');
  return lines.join('\n') + '\n';
}

function unquoteYaml(raw: string): string {
  const s = raw.trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    try {
      return s.startsWith('"') ? JSON.parse(s) : s.slice(1, -1);
    } catch {
      return s.slice(1, -1);
    }
  }
  return s;
}

export function parseConfigYaml(yamlText: string): Partial<StartOptimizationRequest> {
  const parsed: Partial<StartOptimizationRequest> = {};
  let section = '';
  for (const rawLine of yamlText.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    if (!rawLine.startsWith(' ') && !rawLine.startsWith('\t') && trimmed.endsWith(':')) {
      section = trimmed.slice(0, -1).trim();
      continue;
    }
    const colon = trimmed.indexOf(':');
    if (colon === -1) continue;
    const key = trimmed.slice(0, colon).trim();
    const val = unquoteYaml(trimmed.slice(colon + 1));
    if (section === 'model' && key === 'model_id') parsed.model_id = val;
    else if (section === 'model' && key === 'revision') parsed.model_revision = val;
    else if (section === 'benchmark' && key === 'name') parsed.benchmark = val;
    else if (section === 'benchmark' && key === 'metric') parsed.metric = val;
    else if (section === 'dataset' && key === 'source') parsed.dataset = val;
    else if (section === 'dataset' && key === 'input_column') parsed.input_column = val;
    else if (section === 'dataset' && key === 'target_column') parsed.target_column = val;
    else if (section === 'dataset' && key === 'split') parsed.split = val;
    else if (section === 'optimization') {
      if (key === 'preset') parsed.preset = val;
      else if (key === 'strategy') parsed.strategy = val;
      else if (key === 'device') parsed.device = val;
      else if (key === 'retention_target' || key === 'retain') {
        const num = Number.parseFloat(val);
        if (Number.isFinite(num) && num > 0 && num <= 1) parsed.retain = num;
      } else if (key === 'batch_size') {
        const num = Number.parseInt(val, 10);
        if (Number.isFinite(num) && num > 0) parsed.batch_size = num;
      } else if (key === 'max_iterations') {
        const num = Number.parseInt(val, 10);
        if (Number.isFinite(num) && num > 0) parsed.max_iterations = num;
      } else if (key === 'calibration_dataset') parsed.calibration_dataset = val;
      else if (key === 'output_dir') parsed.output_dir = val;
      else if (key === 'allow_zero_baseline') parsed.allow_zero_baseline = val.toLowerCase() === 'true';
    }
  }
  return parsed;
}
