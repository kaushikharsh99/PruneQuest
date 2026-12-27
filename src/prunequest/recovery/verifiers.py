"""Binary final-answer rewards for native recovery benchmarks."""

from collections.abc import Callable

from prunequest.benchmarks.base import BaseBenchmark
from prunequest.benchmarks.gsm8k import GSM8KBenchmark
from prunequest.benchmarks.spec import NativeBenchmark
from prunequest.datasets.models import TaskType
from prunequest.datasets.scorers import ScorerRegistry
from prunequest.exceptions import BenchmarkError


def build_verifier(benchmark: BaseBenchmark) -> Callable[[str, str], float]:
    """Validate the scorer once, then grade (completion, gold) with the evaluator."""
    if isinstance(benchmark, GSM8KBenchmark):
        return lambda prediction, gold: float(benchmark.verify_answer(prediction, gold)[0])

    if isinstance(benchmark, NativeBenchmark):
        task = TaskType(benchmark.spec.task.type)
        metric, higher, _ = ScorerRegistry.resolve_scorer(task, benchmark.spec.scoring.metric)
        info = ScorerRegistry.get_scorer_info(metric)
        if (
            task != TaskType.PERPLEXITY
            and info is not None and info.is_bounded_0_1
            and higher and benchmark.metric_direction == "higher"
        ):
            return lambda prediction, gold: float(benchmark.score_answer(prediction, gold))

    raise BenchmarkError(
        "Recovery requires a native final-answer verifier with a bounded, higher-is-better score."
    )
