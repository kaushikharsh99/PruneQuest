"""Offline synthetic needle-in-a-haystack retrieval benchmark.

Context lengths are tokenizer-independent whitespace-word counts. Actual
prompt token counts (including the question) are reported at evaluation time.
No external corpus, model weights, random global state, or network is needed
to construct the dataset.
"""

import hashlib
import itertools
import random
import time
from typing import Any, Optional, Sequence

from transformers import PreTrainedModel, PreTrainedTokenizer

from prunequest.benchmarks.base import (
    BaseBenchmark,
    BenchmarkSample,
    EvaluationResult,
    batched_generate_texts,
)
from prunequest.exceptions import BenchmarkError
from prunequest.reporting.metrics import clean_gpu_memory, get_gpu_vram_allocated_gb


_DEFAULT_LENGTHS = (256, 1024, 4096)
_DEFAULT_DEPTHS = (0, 25, 50, 75, 100)
_MAX_CONTEXT_WORDS = 131_072
_MAX_TOTAL_WORDS = 8_000_000
_MAX_CELLS = 256

# Ordinary unrelated text plus synthetic distractor records. No external
# documents or answer lists; the requested key never occurs in the distractors.
_FILLER = tuple(s.split() for s in (
    "The station keeper checked the timetable before opening the waiting room.",
    "A wooden shelf held several maps near the quiet reading area.",
    "Clouds moved across the hill while the afternoon market was closing.",
    "The gardener moved the pots away from the path after the rain.",
    "A visitor returned a borrowed book and waited beside the front desk.",
    "The morning ferry crossed the harbor before the bells started ringing.",
    "Several notebooks were stacked beside the old green lamp in the office.",
    "Workers repaired a narrow bridge beyond the edge of the orchard.",
    "The museum guide described the collection to a small group of visitors.",
    "The cafe closed its windows when the breeze began to cool the room.",
    "A delivery arrived at the workshop after the last bus departed.",
    "The clerk sorted the invoices into folders before locking the cabinet.",
))


def _bounded_ints(values: Sequence[int], *, name: str, minimum: int, maximum: int) -> tuple[int, ...]:
    try:
        result = tuple(values)
    except TypeError as exc:
        raise BenchmarkError(f"{name} must be a sequence of integers.") from exc
    if (
        not result
        or any(type(value) is not int or not minimum <= value <= maximum for value in result)
        or len(set(result)) != len(result)
    ):
        raise BenchmarkError(f"{name} must contain distinct integers in [{minimum}, {maximum}].")
    return result


def _digest(*parts: Any) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


class LongContextRetrievalBenchmark(BaseBenchmark):
    """Reproducible retrieval across a configurable length × depth grid.

    Each split owns its own deterministic sample namespace, so resizing one
    split cannot move an example from calibration/screening into development
    or held-out test. Smoke and acceptance intentionally alias dev subsets.
    """

    metric_name = "needle_recall"
    metric_direction = "higher"
    requires_generation = True

    def __init__(
        self,
        seed: int = 42,
        max_new_tokens: int = 32,
        batch_size: int = 1,
        *,
        context_lengths: Sequence[int] = _DEFAULT_LENGTHS,
        depth_percentages: Sequence[int] = _DEFAULT_DEPTHS,
        test_samples_per_cell: int = 2,
    ):
        super().__init__(
            name="long_context_retrieval", seed=seed, max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        self.context_lengths = _bounded_ints(
            context_lengths, name="context_lengths", minimum=16, maximum=_MAX_CONTEXT_WORDS
        )
        self.depth_percentages = _bounded_ints(
            depth_percentages, name="depth_percentages", minimum=0, maximum=100
        )
        if len(self.context_lengths) * len(self.depth_percentages) > _MAX_CELLS:
            raise BenchmarkError(f"Long-context grid cannot exceed {_MAX_CELLS} cells.")
        self._cells = tuple(itertools.product(self.context_lengths, self.depth_percentages))
        if type(test_samples_per_cell) is not int or test_samples_per_cell <= 0:
            raise BenchmarkError("test_samples_per_cell must be a positive integer.")
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise BenchmarkError("max_new_tokens must be a positive integer.")
        self.test_samples_per_cell = test_samples_per_cell
        self._loaded_samples: Optional[dict[str, list[BenchmarkSample]]] = None
        self._loaded_cache_key: Optional[tuple[int, int, int, int]] = None

    def _make_sample(self, role: str, index: int, length: int, depth: int) -> BenchmarkSample:
        identity = _digest("needle-v1", self.seed, role, index, length, depth)
        key = "K" + identity[:16]
        answer = "V" + identity[16:32]
        needle = ["Record", key, "contains", "code", answer + "."]
        filler_count = length - len(needle)
        insertion = (filler_count * depth + 50) // 100
        rng = random.Random(int(identity, 16))
        filler = []
        while len(filler) < filler_count:
            if rng.randrange(5) == 0:
                decoy = _digest(identity, "decoy", len(filler))
                filler.extend(["Record", "D" + decoy[:16], "contains", "code", "X" + decoy[16:32] + "."])
            else:
                filler.extend(rng.choice(_FILLER))
        filler = filler[:filler_count]
        words = filler[:insertion] + needle + filler[insertion:]
        context = " ".join(words)
        prompt = (
            "Read the archive below.\n\n"
            f"{context}\n\n"
            f"What code does record {key} contain? Reply with only the code, without punctuation."
        )
        return BenchmarkSample(
            id=f"{role}_{identity[:24]}",
            question=prompt,
            gold_answer=answer,
            metadata={
                "split": role, "context_words": length, "depth_percent": depth,
                "needle_start_word": insertion, "needle_words": len(needle),
            },
        )

    def _split_cells(self, role: str) -> list[tuple[int, int]]:
        cells = list(self._cells)
        random.Random(int(_digest("grid-v1", self.seed, role), 16)).shuffle(cells)
        return cells

    def _make_split(self, role: str, count: int) -> list[BenchmarkSample]:
        cells = self._split_cells(role)
        return [
            self._make_sample(role, index, *cells[index % len(cells)])
            for index in range(count)
        ]

    def load_data(
        self,
        calibration_size: Optional[int] = None,
        dev_size: Optional[int] = None,
        smoke_size: Optional[int] = None,
        screening_size: Optional[int] = None,
    ) -> dict[str, list[BenchmarkSample]]:
        explicit = any(v is not None for v in (calibration_size, screening_size, dev_size, smoke_size))
        if self._loaded_samples is not None and not explicit:
            self.data_splits = self._loaded_samples
            return self._loaded_samples
        calibration_size, screening_size, dev_size = self._resolve_partition_sizes(
            calibration_size, screening_size, dev_size, defaults=(256, 64, 512)
        )
        smoke_size = 16 if smoke_size is None else smoke_size
        if type(smoke_size) is not int or smoke_size < 0 or dev_size <= 0:
            raise BenchmarkError("Long-context evaluation requires a nonempty dev split and nonnegative smoke size.")
        cache_key = (calibration_size, screening_size, dev_size, smoke_size)
        if self._loaded_samples is not None and self._loaded_cache_key == cache_key:
            self.data_splits = self._loaded_samples
            return self._loaded_samples

        sizes = {
            "calibration": calibration_size,
            "screening": screening_size,
            "dev": dev_size,
            "test": len(self._cells) * self.test_samples_per_cell,
        }
        # Check memory budget arithmetically before allocating strings.
        word_budget = 0
        for role, count in sizes.items():
            cells = self._split_cells(role)
            cycles, remainder = divmod(count, len(cells))
            word_budget += cycles * sum(length for length, _ in cells)
            word_budget += sum(length for length, _ in cells[:remainder])
        if word_budget > _MAX_TOTAL_WORDS:
            raise BenchmarkError(
                "Synthetic long-context grid exceeds the in-memory word budget. "
                "Reduce context lengths, partition sizes, or test_samples_per_cell."
            )

        splits = {role: self._make_split(role, count) for role, count in sizes.items()}
        splits["acceptance"] = splits["dev"]
        splits["smoke"] = splits["dev"][:smoke_size]
        splits["final_test"] = splits["test"]
        splits["full"] = splits["test"]
        self._loaded_cache_key = cache_key
        self._loaded_samples = splits
        self.data_splits = splits
        return splits

    def recall_matrix(self, records: Sequence[dict[str, Any]]) -> dict[int, dict[int, dict[str, Any]]]:
        """Return recall, sample counts and observed token lengths for every cell.

        Unsampled cells report recall=None, not zero; zero means an observed
        complete miss. The matrix keys are context words and needle depth %.
        """
        cells = {cell: [] for cell in self._cells}
        for row in records:
            key = (row["context_words"], row["depth_percent"])
            if key not in cells:
                raise BenchmarkError(f"Unknown long-context recall matrix cell {key}.")
            if type(row.get("is_correct")) is not bool or type(row.get("prompt_tokens")) is not int or row["prompt_tokens"] <= 0:
                raise BenchmarkError("Recall records require boolean correctness and a positive prompt token count.")
            cells[key].append(row)
        result: dict[int, dict[int, dict[str, Any]]] = {}
        for (length, depth), rows in cells.items():
            total = len(rows)
            correct = sum(bool(row["is_correct"]) for row in rows)
            tokens = [row["prompt_tokens"] for row in rows]
            result.setdefault(length, {})[depth] = {
                "recall": correct / total if total else None,
                "correct": correct,
                "samples": total,
                "min_prompt_tokens": min(tokens) if tokens else None,
                "max_prompt_tokens": max(tokens) if tokens else None,
            }
        return result

    def _prompt_token_counts(
        self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, prompts: list[str]
    ) -> list[int]:
        limits = (
            getattr(tokenizer, "model_max_length", None),
            getattr(getattr(model, "config", None), "max_position_embeddings", None),
        )
        meaningful_limits = [limit for limit in limits if type(limit) is int and 0 < limit < 10**9]
        supported_limit = min(meaningful_limits) if meaningful_limits else None
        counts = []
        for prompt in prompts:
            # No silent truncation: it could remove a needle and distort the
            # depth/length matrix. Count the actual input with special tokens.
            count = len(tokenizer.encode(prompt, add_special_tokens=True, truncation=False))
            if supported_limit is not None and count + self.max_new_tokens > supported_limit:
                raise BenchmarkError(
                    f"Long-context prompt has {count} input tokens plus {self.max_new_tokens} generation tokens, "
                    f"exceeding the reported {supported_limit}-token context limit. "
                    "Use a smaller context grid or generation budget."
                )
            counts.append(count)
        return counts

    def evaluate(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        split_name: str = "smoke",
        max_samples: Optional[int] = None,
        device: str = "cuda:0",
        progress_callback: Optional[Any] = None,
    ) -> EvaluationResult:
        data = self.load_data()
        if split_name not in data:
            raise BenchmarkError(f"Unknown split '{split_name}'. Available splits: {', '.join(data)}")
        if max_samples is not None and (type(max_samples) is not int or max_samples < 0):
            raise BenchmarkError("max_samples must be a nonnegative integer or None.")
        samples = data[split_name]
        if max_samples is not None:
            samples = samples[:max_samples]

        clean_gpu_memory(device)
        model.eval()
        start = time.perf_counter()
        prompts = [self.format_prompt(tokenizer, sample) for sample in samples]
        counts = self._prompt_token_counts(model, tokenizer, prompts)
        generated = batched_generate_texts(
            model=model, tokenizer=tokenizer, prompts=prompts, device=device,
            batch_size=self.batch_size, max_new_tokens=self.max_new_tokens, do_sample=False,
        )
        if len(generated) != len(samples):
            raise BenchmarkError("Long-context generation returned an unexpected number of samples.")

        records = []
        correct = total_tokens = 0
        for index, (sample, prediction, input_tokens) in enumerate(zip(samples, generated, counts), start=1):
            text, n_tokens, elapsed_per_sample = prediction
            is_correct, parsed, gold = self.verify_answer(text, sample.gold_answer)
            correct += int(is_correct)
            total_tokens += n_tokens
            records.append({
                "sample_id": sample.id, "prompt": sample.question, "gold_answer": gold,
                "generated_text": parsed, "is_correct": is_correct,
                "num_tokens": n_tokens, "gen_time_sec": elapsed_per_sample,
                "prompt_tokens": input_tokens, **sample.metadata,
            })
            if progress_callback is not None:
                progress_callback({"completed": index, "total": len(samples), "correct": correct})

        metrics = {}
        for length, row in self.recall_matrix(records).items():
            for depth, cell in row.items():
                if cell["samples"]:
                    metrics[f"recall_words_{length}_depth_{depth}"] = cell["recall"]
                    metrics[f"samples_words_{length}_depth_{depth}"] = float(cell["samples"])

        elapsed = time.perf_counter() - start
        total = len(samples)
        return EvaluationResult(
            total=total, correct=correct, accuracy=correct / total if total else 0.0,
            records=records, total_tokens=total_tokens, total_time_sec=elapsed,
            tokens_per_sec=total_tokens / elapsed if elapsed else 0.0,
            peak_vram_gb=get_gpu_vram_allocated_gb(device), metrics=metrics,
        )
