# Quickstart

PruneQuest provides Python and CLI tools for inspecting language models, evaluating benchmarks, and running structural pruning workflows. Model downloads and evaluation may require substantial disk, RAM, GPU memory, and network access.

## Install

From a checkout, install the package and optional development tools you need:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Optional extras are `eval` (LM Evaluation Harness) and `studio` (FastAPI/Uvicorn web interface). Install only extras used by your workflow, for example `python -m pip install -e '.[dev,eval,studio]'`.

## Inspect the environment and a model

```bash
prunequest doctor
prunequest inspect --model Qwen/Qwen2.5-0.5B-Instruct
```

Inspection can use Hugging Face configuration metadata; loading weights for evaluation or pruning requires downloading or providing the model files and accepting any model repository access terms.

## Run an optimization

Check the installed CLI's options before starting a large run:

```bash
prunequest optimize --help
prunequest optimize Qwen/Qwen2.5-0.5B-Instruct --dry-run
```

For a real run, choose a supported model and benchmark and set an evaluation budget appropriate to your hardware. Example:

```bash
prunequest optimize Qwen/Qwen2.5-0.5B-Instruct --benchmark gsm8k --retain 0.98 --preset quick
```

Optimization evaluates model candidates and may create large checkpoints and run artifacts. Inspect the CLI help and the resolved configuration/output before committing compute or disk resources. Run artifacts are local and should generally not be committed.

## Standalone recovery

Fine-tune an existing pruned Hugging Face checkpoint without running another pruning search:

```bash
python -m pip install -e '.[recovery]'
prunequest recover --checkpoint ./pruned --output ./recovered \
  --benchmark gsm8k --method lora --steps 20 --lr 0.0002 \
  --lora-r 8 --lora-alpha 16 --device auto
```

The command exports the full recovered model and tokenizer directly to `--output`,
which must be new or empty and must not overlap the source checkpoint. LoRA adapters
are merged before export. Both metadata JSON files preserve the source metadata and
record the recovery configuration, data selection, losses, actual steps, and merge status.
LoRA fails clearly if PEFT or matching projection modules are unavailable.

For teacher logit distillation, use compatible teacher/student tokenizers and output
vocabularies. The existing trainer uses LoRA when PEFT and matching modules are
available; otherwise distillation trains full model weights. The command reports and
records the effective backend. Both models must fit the selected CPU/CUDA device
with training activations and optimizer state; automatic device sharding is not supported.

```bash
prunequest recover --checkpoint ./pruned --output ./distilled \
  --dataset ./training.jsonl --method distillation --teacher original/model \
  --distill-temperature 3.0 --steps 20 --device cpu
```

Provide `--dataset`, `--benchmark`, or both. With a benchmark alone, recovery uses
`recovery_reserved`, falling back to `calibration`. LM-Eval tasks cannot supply
training rows: provide a separate dataset to use them for optional evaluation.
Custom datasets use existing automatic input/target detection (for example,
`question` and `answer`) and require unambiguous fields. Local JSON/JSONL, CSV,
Parquet and Hugging Face sources use a deterministic pool of up to 128 valid unique
training examples. Split-aware sources must have `train`; a flat file is treated as
user-supplied training data. Dev/test splits are never an automatic training fallback.

Before loading weights, recovery checks training prompts against the available
`dev`, `acceptance`, `smoke`, `test`, and `final_test` splits of each native benchmark
supplied through `--dataset` or `--benchmark`. This check runs even without
`--eval-retention`. Prompts match after case folding and whitespace normalization,
even if their IDs or answers differ. On a match, recovery stops and reports the
first conflicting benchmark, split, and number of distinct matching prompts.
For external training files, supply a native `--benchmark` to check against its
splits. You remain responsible for keeping other held-out data separate.

Add `--eval-retention --benchmark gsm8k` to score the recovered model on development
data. When the input remains in its pruning run's `best/` or `checkpoints/<name>/`
layout, the saved configuration restores the benchmark seed, partition settings,
sample limit and generation budget. A positive original baseline and a compatible
benchmark/metric are required to calculate retention. Later recovery exports retain
that original baseline protocol even when moved out of the run. Detached checkpoints
without a recorded protocol, or incomplete baseline records, still produce an
evaluation score with retention marked unavailable in the output and provenance.

### Preference recovery

With the `recovery` extra installed, use a pruned student, its original unpruned
checkpoint as a frozen reference, and a native benchmark. Both models must fit on
the same device alongside the sampled batch, gradients and optimizer state.
Use compatible tokenizers and vocabulary sizes. The caller is responsible for
supplying the original checkpoint.

```bash
prunequest recover --method dpo --checkpoint ./pruned --teacher ./original \
  --output ./recovered-dpo --benchmark gsm8k --steps 20 --num-generations 4 \
  --max-new-tokens 256 --max-length 1024 --beta 0.1 --seed 42
```

Each attempt samples a fresh group of completions from the student for one
training prompt. The native evaluator gives each completion a binary reward for
its final answer. Intermediate reasoning is ungraded. Use GSM8K or a native YAML
spec with a higher-is-better answer metric. Separate training files, perplexity,
LM-Eval and `optimize --recover` are unsupported for preference training.

**DPO** pairs the highest and lowest rewards within a prompt, taking the first
occurrence on ties. It applies the [DPO objective](https://arxiv.org/html/2305.18290v3)
to the difference in completion log probabilities relative to the frozen reference.
`--beta` scales this margin. Sampled KL is a diagnostic for DPO.

**GRPO** uses all the completions in each group with distinct rewards. It
centers rewards per prompt and divides by the group's population standard
deviation. Tied groups have zero advantages and are skipped. Following
[DeepSeekMath, section 4.1](https://arxiv.org/html/2402.03300v1), the loss uses
clipped token probability ratios and a sampled KL penalty toward the frozen
reference. Tokens are averaged within each completion before averaging completions.

```bash
prunequest recover --method grpo --checkpoint ./pruned --teacher ./original \
  --output ./recovered-grpo --benchmark gsm8k --steps 20 --num-generations 4 \
  --max-new-tokens 256 --max-length 1024 --beta 0.1 --clip-epsilon 0.2 --seed 42
```

GRPO takes one update per informative batch and samples again from the updated
student. The probability ratio compares the current student with its sampling-time
log probabilities, so it should be close to one before each update. The clipping
interval is `[1 - epsilon, 1 + epsilon]`. The separate reference supplies only
the KL penalty, weighted by `--beta`. A balanced group can produce a near-zero
loss and still give a nonzero gradient.

Sampling uses temperature 1 without top-k or nucleus filtering. The first EOS
counts toward the completion. The prompt and generation budget must fit within
`--max-length` and both model context windows. The sampling seed leaves the
benchmark's partition seed unchanged. Larger groups increase peak memory.

`--steps` bounds attempts. An all-tied group skips the update. If all attempts
tie, recovery exits without exporting a checkpoint. Check the answer format or
increase the generation budget. On success, `provenance.json` includes
`recovery.attempts`, `steps_completed` and `step_metrics` with rewards, token
counts, skipped groups, loss and sampled KL. DPO records the preference margin.
GRPO records the mean probability ratio and standard deviation of valid advantages.

## Other workflows

```bash
prunequest benchmarks list --limit 20
prunequest datasets inspect ./data/eval.jsonl
prunequest runs list
prunequest studio --help
```

The package also provides `block-based` / `block` commands, `flap` / `flap-based` commands, and `full-sweep` / `full-pass` workflows. See the command help and the sample files in `configs/` before use. Studio requires the `studio` extra. For a full API example, see [examples/python-api.py](../examples/python-api.py).

## Development setup

See [CONTRIBUTING.md](../CONTRIBUTING.md) for editable installation, linting, and test commands. The [documentation index](index.md) links to architecture, compatibility, benchmark, and pruning details.

## LM Eval benchmarks in Studio

Native benchmarks such as `gsm8k` work without the `eval` extra. If Studio
shows an LM Eval benchmark as unavailable, run `pip install "prunequest[eval] @ git+https://github.com/kaushikharsh99/PruneQuest.git"` (or `pip install -e ".[eval]"` from a checkout)
in the environment running Studio, then restart Studio.

## Use a custom dataset in Studio

In **New Optimization**, choose **Custom Dataset** and enter a local dataset path or Hugging Face dataset ID. Select **Inspect and preview dataset** to check the inferred columns and read sample prompts and expected targets. Use the optional column fields if the inferred mapping needs correction.

Select **Validate dataset** to check the current source and mapping. Studio enables **Start Optimization** when validation passes. Editing the source or either mapped column requires a new validation.
