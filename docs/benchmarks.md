# Benchmarks and Evaluation

Evaluation behavior is implemented in `src/prunequest/benchmarks/`. It includes native benchmark code, a BenchmarkSpec compiler, and an optional LM Evaluation Harness adapter. Available tasks and features depend on installed extras and dataset access.

## Evaluation integrity

- Use a development/acceptance split to make pruning decisions and reserve held-out test data for final assessment.
- Record the benchmark, split, sample limit, prompt format, scorer, and relevant model/tokenizer revisions when comparing results.
- Small smoke subsets are useful for checking execution, not for strong quality claims.
- Dataset sample ordering and split behavior are defined by each benchmark/dataset implementation; do not assume the same partition sizes across tasks.
- For positive scores, block pruning reports retention as 100 × candidate / baseline for higher-is-better metrics and 100 × baseline / candidate for lower-is-better metrics. For example, a drop in perplexity from 10 to 8 gives 125% retention. The acceptance check still uses the configured limit on degradation.
- FLAP and JIPO use `evaluation.benchmark` for both baseline and candidate acceptance checks, evaluate its `dev` split, and store the benchmark and metric names in results and SQLite trial records. These strategies require a higher-is-better metric.

## Discover tasks

```bash
prunequest benchmarks --help
prunequest benchmarks list --limit 20
prunequest benchmarks search math
prunequest benchmarks info gsm8k
```

LM Evaluation Harness support is optional (`pip install -e '.[eval]'`). Consult command help for options and installed-task behavior.

## Separate LM Evaluation Harness calibration and evaluation

FLAP and JIPO can calibrate and screen on local examples while scoring candidates
on a harness task. For example, these settings use 128 calibration rows and 64
screening rows from a JSONL file with `question` and `answer` fields. The 100
acceptance examples come from ARC-Easy's validation split.

```yaml
calibration:
  dataset_name: ./calibration.jsonl
  num_samples: 128
  screening_samples: 64
  acceptance_samples: 100
evaluation:
  benchmark: lm_eval:arc_easy
  primary_metric: acc_norm
```

For a Hugging Face calibration dataset, set `calibration.dataset_name`,
`dataset_config` and `split` (default `train`). Choose a source independent of
the benchmark. The adapter checks identifiers but cannot detect copied rows
in a local file. A harness task cannot itself supply calibration prompts.

- `primary_metric` is optional. A base name such as `acc_norm` matches
  `acc_norm,none`. Use the full `metric,filter` name if several filters match.
  Missing or ambiguous explicit selections raise an error.
- Pruning requires a dedicated validation split and a higher-is-better metric.
  A test-only task cannot be used for dev acceptance. Use the adapter's `test`
  split for a separate held-out evaluation.
- Counts use the harness's effective sample count or its logged rows for the
  selected filter. Token counts use reported counts when present, otherwise
  the tokenizer re-encodes generated text. Likelihood scores are not text.

## Custom BenchmarkSpec

The compiler and schema are in `src/prunequest/benchmarks/spec.py`. Use a checked-in example as the starting point, then validate and preview the spec before evaluation:

```bash
prunequest benchmarks validate --spec path/to/benchmark.yaml
prunequest benchmarks preview --spec path/to/benchmark.yaml --limit 3
```

Supported dataset sources and scorers are determined by the spec compiler and dataset library versions. Do not infer support from a YAML example alone.

## Interpreting results

Benchmark scores are estimates over sampled data and can vary with generation settings, prompt templates, and dataset revisions. A retention threshold is an optimization constraint, not a guarantee of generalization. Report sample counts and configuration with any result you publish.
