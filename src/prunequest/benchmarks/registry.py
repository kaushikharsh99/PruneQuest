"""
Benchmark registry and loader. Supports native benchmarks, custom BenchmarkSpec files,
and dynamic LM Evaluation Harness tasks.
"""

import os
from typing import Dict, Type, Any, List
from prunequest.benchmarks.base import BaseBenchmark
from prunequest.benchmarks.gsm8k import GSM8KBenchmark
from prunequest.benchmarks.long_context import LongContextRetrievalBenchmark
from prunequest.benchmarks.spec import BenchmarkSpec, NativeBenchmark
from prunequest.benchmarks.lm_eval import LMEvalBenchmarkAdapter, LM_EVAL_AVAILABLE
from prunequest.exceptions import BenchmarkError


class BenchmarkRegistry:
    """
    Unified registry for evaluation benchmarks.
    """

    _native_registry: Dict[str, Type[BaseBenchmark]] = {
        "gsm8k": GSM8KBenchmark,
        "long_context_retrieval": LongContextRetrievalBenchmark,
    }

    @classmethod
    def register(cls, name: str, benchmark_cls: Type[BaseBenchmark]):
        cls._native_registry[name.lower()] = benchmark_cls

    @classmethod
    def get_benchmark(
        cls,
        name: str,
        seed: int = 42,
        max_new_tokens: int = 512,
        num_fewshot: int = 0,
        batch_size: int = 1,
        primary_metric: str | None = None,
    ) -> BaseBenchmark:
        clean_name = name.strip()
        lower_name = clean_name.lower()
        prefix, separator, task = clean_name.partition(":")
        explicit_harness = bool(separator) and prefix.lower() in ("lm_eval", "lm-eval")
        task_name = task.strip() if explicit_harness else clean_name
        if explicit_harness and not task_name:
            raise BenchmarkError(f"Missing LM-Eval task name in '{name}'.")

        if not explicit_harness:
            if primary_metric is not None and (lower_name in cls._native_registry or os.path.isfile(clean_name)):
                raise BenchmarkError("primary_metric is only supported for LM-Eval benchmarks.")
            # 1. Custom YAML specifications and local-path errors.
            yaml_suffix = lower_name.endswith((".yaml", ".yml"))
            if yaml_suffix and os.path.isfile(clean_name):
                spec = BenchmarkSpec.from_yaml(clean_name)
                return NativeBenchmark(spec, seed=seed, batch_size=batch_size)
            if yaml_suffix or os.path.exists(clean_name):
                raise BenchmarkError(f"Expected a YAML benchmark spec file, got '{name}'.")

            # 2. Native registered benchmark (e.g., gsm8k).
            if lower_name in cls._native_registry:
                b_cls = cls._native_registry[lower_name]
                return b_cls(seed=seed, max_new_tokens=max_new_tokens, batch_size=batch_size)

        # 3. Dynamic LM Evaluation Harness task
        if LM_EVAL_AVAILABLE:
            try:
                adapter = LMEvalBenchmarkAdapter(
                    task_name=task_name,
                    primary_metric=primary_metric,
                    num_fewshot=num_fewshot,
                    batch_size=batch_size,
                    seed=seed,
                )
                return adapter
            except Exception as e:
                raise BenchmarkError(f"Failed to initialize LM-Eval task '{name}': {e}") from e

        supported = ", ".join(cls._native_registry.keys())
        raise BenchmarkError(
            f"Unsupported benchmark '{name}'. Native benchmarks: {supported}. "
            "Ensure lm-evaluation-harness is installed for additional tasks."
        )

    @classmethod
    def list_benchmarks(cls, *, include_unavailable: bool = False) -> Dict[str, Dict[str, Any]]:
        """List usable tasks, or include optional tasks for discovery in Studio."""
        results = {}
        # Native benchmarks
        for k, v in cls._native_registry.items():
            results[k] = {
                "source": "native",
                "metric_name": getattr(v, "metric_name", "accuracy"),
                "metric_direction": getattr(v, "metric_direction", "higher"),
                "requires_generation": getattr(v, "requires_generation", True),
            }

        # LM-Eval popular tasks
        if LM_EVAL_AVAILABLE or include_unavailable:
            for task in ["arc_challenge", "arc_easy", "hellaswag", "mmlu", "truthfulqa_mc2", "winogrande"]:
                # Bare names resolve to native adapters first in get_benchmark().
                if task in results:
                    continue
                metadata = {
                    "source": "lm_evaluation_harness",
                    "metric_name": "acc,none",
                    "metric_direction": "higher",
                    "requires_generation": False,
                }
                if include_unavailable:
                    metadata["available"] = LM_EVAL_AVAILABLE
                results[task] = metadata

        return results

    @classmethod
    def search_benchmarks(cls, query: str) -> List[str]:
        q = query.lower()
        native_matches = [k for k in cls._native_registry if q in k]
        harness_matches = []
        if LM_EVAL_AVAILABLE:
            harness_matches = LMEvalBenchmarkAdapter.list_available_tasks(search_term=q)
        return sorted(list(set(native_matches + harness_matches)))
