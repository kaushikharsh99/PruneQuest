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

## Structured tool-call accuracy

Use the native `tool_call_accuracy` scorer for JSON function-call predictions.
A dataset can store the expected call as a nested JSON object/array or as a JSON
string. For example, a JSONL row (with the expected tool schema supplied only
in the reference) might be:

```json
{"question":"Call lookup with id 17. Reply with JSON only.","answer":{"calls":[{"name":"lookup","arguments":{"id":17}}],"schemas":{"lookup":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":false}}}}
```

Select the scorer explicitly in a native BenchmarkSpec, or use automatic
dataset inspection for well-formed structured call references:

```yaml
version: 1
name: lookup_tools
dataset:
  source: jsonl
  path: ./tool_calls.jsonl
  fields:
    input: question
    target: answer
task:
  type: tool_call
  prompt_template: "{{ input }}"
generation:
  max_new_tokens: 128
scoring:
  metric: tool_call_accuracy
  higher_is_better: true
optimization:
  metric: tool_call_accuracy
  retention: 0.99
```

A valid prediction is a call object `{"name":"lookup","arguments":{"id":17}}`,
an ordered array of call objects, or an envelope `{"calls":[...]}` /
`{"tool_calls":[...]}`. OpenAI-style `{"type":"function","function":{...}}`
wrappers and JSON-encoded argument strings are supported. Use `[]` where no
function call is expected. The entire answer must be valid JSON; Markdown or
prose around the JSON, duplicate object keys and partial JSON count as misses.
Tool-call JSON is bounded to 128 Ki characters, 64 levels of nesting and 128 calls;
reference JSON must also satisfy those limits.
Whitespace and object-key order do not affect equality, and equivalent finite
JSON numbers compare exactly. Strings are case-sensitive, arrays/calls are
ordered, and booleans never count as numeric values. Each sample is correct
only when all expected calls and arguments match with no extra calls.

Optional reference `schemas` maps tool names to JSON Schema Draft 2020-12
objects. These are trusted dataset annotations, not model-generated schemas.
Only local fragment references to declared schema locations (such as `$defs`)
are allowed; remote schema fetching is disabled and nested resource/dialect
declarations are rejected. The scorer validates the
reference arguments against these schemas; a matching generated call therefore
meets the schema. Incorrect generated calls are graded by typed comparison,
not passed through arbitrary reference regexes or recursive validators. The
scorer never invokes tools or executes generated text. Malformed reference
data fails validation rather than penalizing the model. Generation records
include `tool_call_score` with error codes, argument paths, expected/predicted/
matched counts. Direct use:

```python
from prunequest.benchmarks import score_tool_calls

result = score_tool_calls(
    '{"name":"lookup","arguments":{"id":"17"}}',
    '{"name":"lookup","arguments":{"id":17}}',
)
assert not result.correct
assert result.issues[0].code.value == "argument_type"
```

## Synthetic long-context retrieval

The native `long_context_retrieval` benchmark generates a deterministic
needle-in-a-haystack corpus with unique codes and distractor records. It
supports the usual calibration, screening, dev, smoke, acceptance and held-out
test split labels, with independent split namespaces. Use dev for acceptance
and test only for held-out assessment. The default grid has 256, 1,024 and
4,096 **context words** at 0%, 25%, 50%, 75% and 100% needle depth. These
word lengths are tokenizer-independent, not a claim of exact model token
length; every evaluated record reports the actual prompt token count including
the retrieval question. A prompt exceeding the model/tokenizer's reported
context budget raises an error rather than quietly truncating a needle.

Discover or run the default benchmark:

```bash
prunequest benchmarks list
prunequest benchmarks search long_context
prunequest baseline --model ./local-model --benchmark long_context_retrieval --split dev --samples 15 --device cpu
```

For a configurable grid through the Python API:

```python
from prunequest.benchmarks import LongContextRetrievalBenchmark

bench = LongContextRetrievalBenchmark(
    seed=42,
    context_lengths=(1024, 4096, 16384),  # words, not tokens
    depth_percentages=(0, 25, 50, 75, 100),
    test_samples_per_cell=2,
    max_new_tokens=32,
)
bench.load_data(calibration_size=15, screening_size=15, dev_size=30)
# result = bench.evaluate(model, tokenizer, split_name="dev", device="cpu")
# matrix = bench.recall_matrix(result.records)
```

Cells include `recall`, `correct`, `samples`, and min/max observed
`prompt_tokens`. Unsampled cells report `recall=None` (not 0% recall).
`EvaluationResult.accuracy` is exact retrieval accuracy across evaluated
samples; `metrics` exposes observed cell scores and sample counts as
`recall_words_{length}_depth_{depth}` and
`samples_words_{length}_depth_{depth}`. Generation records retain the length,
depth, actual needle position, and token count for computing a recall matrix
from saved JSONL results. Studio preview-based sanity scoring is not supported for these two scorers;
use native CLI or Python evaluation to avoid truncated prompts/targets.
The synthetic grid is an offline retrieval probe,
not a measurement of every real long-context capability. Large word grids
are bounded in memory; reduce lengths or partition sizes if the guard trips.

## Interpreting results

Benchmark scores are estimates over sampled data and can vary with generation settings, prompt templates, and dataset revisions. A retention threshold is an optimization constraint, not a guarantee of generalization. Report sample counts and configuration with any result you publish.

## Opt-in binary probability calibration (Python API)

Custom probability-aware benchmarks can populate `EvaluationResult.metrics` with
`ece` and `brier` for a specified binary event. For example, a benchmark that
actually estimates the probability of its predicted answer being correct can
compute metrics from those probabilities and aligned 0/1 correctness outcomes:

```python
from prunequest.benchmarks.calibration import binary_calibration_metrics
from prunequest.benchmarks.constraints import ConstraintSuite, MetricSpec

metrics = binary_calibration_metrics([0.8, 0.2], [1, 0], n_bins=10)
# Return EvaluationResult(..., metrics=metrics) from the benchmark.

suite = ConstraintSuite()
suite.add_guardrail("my_benchmark", MetricSpec(
    name="ece", higher_is_better=False, absolute_tolerance=0.02, max_threshold=0.10,
))
suite.add_guardrail("my_benchmark", MetricSpec(
    name="brier", higher_is_better=False, absolute_tolerance=0.01,
))
# Pass suite to SearchController(constraints=suite, ...).
```

ECE here is the sample-count-weighted absolute difference between mean
probability and observed event frequency in equal-width bins, with 1 included
in the final bin. Binary Brier is the mean squared probability error, not the
sum over multiclass probabilities. The same event, probability definition,
bin count and acceptance split must be used for baseline and candidate.
Metrics must cover every evaluated row; unequal or empty evaluation counts are rejected.
Empty, mismatched, nonfinite and out-of-range input is invalid.

Guardrails are additional to the primary retention constraint. Explicit
absolute tolerance replaces relative degradation and can allow a small
positive error from a zero-error baseline; a configured maximum still applies.
Missing/invalid calibration metrics reject the candidate (retention ratios are
undefined when either calibration score is zero). Fresh baseline
scores are required: scalar-only cached or resumed baselines cannot be used
with calibration constraints. No probabilities are inferred from generation
text, hard labels, or perplexity. Native probability extraction, CLI/Studio
configuration, persisted calibration baselines, and FLAP/JIPO support are not
included in this API.
