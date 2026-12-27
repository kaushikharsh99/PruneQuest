"""Reward parity with the native evaluators, without datasets or model weights."""

import pytest

from prunequest.benchmarks.gsm8k import GSM8KBenchmark
from prunequest.benchmarks.spec import BenchmarkSpec, NativeBenchmark
from prunequest.exceptions import BenchmarkError
from prunequest.recovery.verifiers import build_verifier


def native(metric, task="generation", **options):
    return NativeBenchmark(BenchmarkSpec(
        name="synthetic",
        dataset={"path": "unused"},
        task={"type": task},
        scoring={"metric": metric, **options},
    ))


@pytest.mark.parametrize("prediction,expected", [
    (r"After adding, \boxed{42}", 1.0),
    ("42 is a possibility. #### 43", 0.0),
    ("#### 43\n#### 42", 1.0),
    ("", 0.0),
])
def test_gsm8k_reward_uses_declared_answer(prediction, expected):
    benchmark = GSM8KBenchmark()
    gold = "reasoning\n#### 42"
    reward = build_verifier(benchmark)(prediction, gold)
    assert reward == expected == float(benchmark.verify_answer(prediction, gold)[0])


@pytest.mark.parametrize("metric,prediction,gold,expected", [
    ("exact_match", " Cat\n", "Cat", 1.0),
    ("exact_match", "cat", "Cat", 0.0),
    ("exact_match", "The answer is Cat", "Cat", 0.0),
    ("normalized_match", " cat ", "Cat", 1.0),
    ("numeric_exact_match", "1,234.00", "1234", 1.0),
    ("multiple_choice", "A or B, final answer: B", "B", 1.0),
    ("multiple_choice", "Either A or B", "B", 0.0),
    ("multiple_choice", "Answer: A. Final answer: C", "A", 0.0),
    ("multiple_choice", "", "A", 0.0),
])
def test_native_reward_matches_evaluation(metric, prediction, gold, expected):
    benchmark = native(metric)
    reward = build_verifier(benchmark)(prediction, gold)
    assert isinstance(reward, float)
    assert reward == expected == float(benchmark._score(prediction, gold))


def test_regex_uses_configured_capture_group():
    verify = build_verifier(native("regex", regex_pattern=r"result=(\w+)"))
    assert verify("result=cat", "cat") == 1.0
    assert verify("cat", "cat") == 0.0


@pytest.mark.parametrize("benchmark", [
    native("perplexity"),
    native("exact_match", task="perplexity"),
    native("exact_match", higher_is_better=False),
    object(),
])
def test_unsupported_verifiers_fail_before_sampling(benchmark):
    with pytest.raises(BenchmarkError, match="verifier"):
        build_verifier(benchmark)


def test_math_dependency_checked_at_setup(monkeypatch):
    monkeypatch.setattr("prunequest.datasets.scorers.MATH_VERIFY_AVAILABLE", False)
    with pytest.raises(BenchmarkError, match="math-verify"):
        build_verifier(native("math_verify", task="math_equivalence"))
