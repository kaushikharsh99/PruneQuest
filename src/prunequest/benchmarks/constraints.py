"""
Metric specifications and multi-benchmark retention constraints.
"""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Dict, Any, Optional, Tuple
from prunequest.benchmarks.base import EvaluationResult
from prunequest.datasets.scorers import ScorerRegistry

_CALIBRATION_METRICS = {"ece", "brier"}


@dataclass
class MetricSpec:
    """
    Directional metric specification.
    Handles higher-is-better (accuracy, exact match) and lower-is-better (perplexity, loss).
    """

    name: str = "accuracy"
    higher_is_better: bool = True
    retention: float = 0.99
    allowed_degradation: Optional[float] = None
    min_threshold: Optional[float] = None
    max_threshold: Optional[float] = None
    # If provided, replaces the relative degradation limit for lower-is-better scores.
    absolute_tolerance: Optional[float] = None

    def __post_init__(self):
        if self.absolute_tolerance is not None:
            if self.higher_is_better or self.allowed_degradation is not None:
                raise ValueError("absolute_tolerance requires a lower-is-better metric without allowed_degradation")
            if not math.isfinite(self.absolute_tolerance) or self.absolute_tolerance < 0:
                raise ValueError("absolute_tolerance must be finite and nonnegative")

    def _validate_calibration(self) -> None:
        if self.higher_is_better:
            raise ValueError("calibration metrics require lower-is-better direction")
        if self.max_threshold is not None and (
            not math.isfinite(self.max_threshold) or not 0 <= self.max_threshold <= 1
        ):
            raise ValueError("calibration max_threshold must be finite and in [0, 1]")
        degradation = self.allowed_degradation if self.allowed_degradation is not None else 1.0 - self.retention
        if not math.isfinite(degradation) or degradation < 0:
            raise ValueError("calibration degradation must be finite and nonnegative")

    def check(
        self,
        candidate_val: float,
        baseline_val: float,
    ) -> Tuple[bool, str]:
        """
        Evaluate if candidate metric value satisfies retention constraints against baseline.
        """
        if not math.isfinite(candidate_val) or not math.isfinite(baseline_val):
            return False, (
                f"{self.name} produced non-finite score (candidate={candidate_val}, baseline={baseline_val})"
            )
        if self.higher_is_better:
            # For higher-is-better (e.g. accuracy: candidate >= baseline * retention)
            if self.min_threshold is not None and candidate_val < self.min_threshold:
                return False, f"{self.name} {candidate_val:.4f} < min threshold {self.min_threshold:.4f}"

            required = baseline_val * self.retention
            # LM Eval appends a filter name (e.g. "acc,none") to the metric.
            metric = self.name.split(",", 1)[0].lower()
            scorer = ScorerRegistry.get_scorer_info(metric)
            bounded = scorer.is_bounded_0_1 if scorer else metric in {"accuracy", "acc", "acc_norm"}
            score = f"{candidate_val:.2%}" if bounded else f"{candidate_val:.4f}"
            target = f"{required:.2%}" if bounded else f"{required:.4f}"
            if candidate_val < required:
                ret_pct = ScorerRegistry.compute_retention_pct(baseline_val, candidate_val)
                return False, (
                    f"{self.name} {score} < required {target} "
                    f"({ret_pct:.2f}% retained, minimum {self.retention*100:.1f}%)"
                )
            return True, f"{self.name} passed retention ({score} >= {target})"
        else:
            # For lower-is-better (e.g. perplexity: candidate <= baseline * (1 + allowed_degradation))
            if self.max_threshold is not None and candidate_val > self.max_threshold:
                return False, f"{self.name} {candidate_val:.4f} > max threshold {self.max_threshold:.4f}"

            deg = self.allowed_degradation if self.allowed_degradation is not None else (1.0 - self.retention)
            if self.absolute_tolerance is not None:
                max_allowed = baseline_val + self.absolute_tolerance
                if candidate_val > max_allowed:
                    return False, f"{self.name} {candidate_val:.4f} > max allowed {max_allowed:.4f} (absolute tolerance {self.absolute_tolerance:.4f})"
                return True, f"{self.name} passed absolute tolerance ({candidate_val:.4f} <= {max_allowed:.4f})"
            max_allowed = baseline_val * (1.0 + deg)
            if candidate_val > max_allowed:
                return False, (
                    f"{self.name} {candidate_val:.4f} > max allowed {max_allowed:.4f} "
                    f"(allowed degradation +{deg*100:.1f}%)"
                )
            return True, f"{self.name} passed degradation check ({candidate_val:.4f} <= {max_allowed:.4f})"


class ConstraintSuite:
    """
    Multi-benchmark constraint evaluation engine.
    Candidate models must satisfy ALL individual benchmark retention constraints.
    """

    def __init__(self, constraints: Optional[Dict[str, MetricSpec]] = None):
        self.constraints: Dict[str, MetricSpec] = constraints or {}
        self.guardrails: Dict[str, Dict[str, MetricSpec]] = {}

    def add_constraint(self, benchmark_name: str, metric_spec: MetricSpec):
        self.constraints[benchmark_name] = metric_spec

    def add_guardrail(self, benchmark_name: str, metric_spec: MetricSpec):
        """Add a named secondary metric without replacing primary retention."""
        if metric_spec.name not in _CALIBRATION_METRICS:
            raise ValueError("calibration guardrails require ece or brier metrics")
        metric_spec._validate_calibration()
        self.guardrails.setdefault(benchmark_name, {})[metric_spec.name] = metric_spec

    @staticmethod
    def _calibration_value(result: Optional[EvaluationResult], name: str) -> Optional[float]:
        metrics = getattr(result, "metrics", None) if result is not None else None
        if not metrics or name not in metrics:
            return None
        value = metrics[name]
        if isinstance(value, bool):
            return None
        return float(value) if isinstance(value, Real) and math.isfinite(value) and 0 <= value <= 1 else None

    def _calibration_requirements(self) -> set[tuple[str, str]]:
        required = {(bench, name) for bench, specs in self.guardrails.items() for name in specs}
        required.update((bench, spec.name) for bench, spec in self.constraints.items()
                        if spec.name in _CALIBRATION_METRICS)
        return required

    @property
    def requires_calibration(self) -> bool:
        return bool(self._calibration_requirements())

    def missing_calibration_baselines(self, baselines: Dict[str, EvaluationResult]) -> list[str]:
        """Return missing/invalid scores; cached scalar baselines cannot stand in for calibration."""
        return [f"{bench}.{name}" for bench, name in sorted(self._calibration_requirements())
                if self._calibration_value(baselines.get(bench), name) is None]

    @staticmethod
    def _check_metric(spec: MetricSpec, candidate: EvaluationResult, baseline: EvaluationResult) -> Dict[str, Any]:
        # Scalar accuracy is the historical primary-score alias, including perplexity.
        cand_metrics = getattr(candidate, "metrics", None) or {}
        base_metrics = getattr(baseline, "metrics", None) or {}
        named = spec.name in cand_metrics or spec.name in base_metrics
        if spec.name in _CALIBRATION_METRICS:
            cand = ConstraintSuite._calibration_value(candidate, spec.name)
            base = ConstraintSuite._calibration_value(baseline, spec.name)
        elif named:
            cand = cand_metrics.get(spec.name)
            base = base_metrics.get(spec.name)
            cand = float(cand) if isinstance(cand, Real) and not isinstance(cand, bool) else None
            base = float(base) if isinstance(base, Real) and not isinstance(base, bool) else None
        else:
            cand, base = candidate.accuracy, baseline.accuracy
        if spec.name in _CALIBRATION_METRICS:
            if candidate.total <= 0 or candidate.total != baseline.total:
                return {"passed": False, "reason": f"{spec.name} requires matching nonempty evaluation counts",
                        "candidate_score": cand, "baseline_score": base, "retention_pct": None}
            try:
                spec._validate_calibration()
            except ValueError as exc:
                return {"passed": False, "reason": str(exc), "candidate_score": cand,
                        "baseline_score": base, "retention_pct": None}
        if cand is None or base is None:
            return {"passed": False, "reason": f"Missing or invalid metric '{spec.name}'",
                    "candidate_score": cand, "baseline_score": base, "retention_pct": None}
        passed, reason = spec.check(cand, base)
        retention = (ScorerRegistry.compute_retention_pct(base, cand, spec.higher_is_better)
                     if math.isfinite(cand) and math.isfinite(base) and
                     (spec.name not in _CALIBRATION_METRICS or (cand > 0 and base > 0)) else None)
        return {"passed": passed, "reason": reason, "candidate_score": cand,
                "baseline_score": base, "retention_pct": retention}

    def check_all(
        self,
        candidate_results: Dict[str, EvaluationResult],
        baseline_results: Dict[str, EvaluationResult],
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Verify candidate against baseline across all configured benchmarks.
        Returns: (all_passed, detailed_report).
        """
        all_passed = True
        details = {}

        for bench_name in dict.fromkeys([*self.constraints, *self.guardrails]):
            if bench_name not in candidate_results or bench_name not in baseline_results:
                details[bench_name] = {
                    "passed": False,
                    "reason": f"Missing evaluation results for benchmark '{bench_name}'",
                }
                all_passed = False
                continue

            cand_res = candidate_results[bench_name]
            base_res = baseline_results[bench_name]
            spec = self.constraints.get(bench_name)
            detail = (self._check_metric(spec, cand_res, base_res) if spec is not None
                      else {"passed": True, "reason": "No primary constraint"})
            guardrail_details = {}
            for name, guardrail in self.guardrails.get(bench_name, {}).items():
                guardrail_details[name] = self._check_metric(guardrail, cand_res, base_res)
            if guardrail_details:
                detail["guardrails"] = guardrail_details
                failures = [result["reason"] for result in guardrail_details.values() if not result["passed"]]
                if failures:
                    detail["passed"] = False
                    detail["reason"] = "; ".join([detail["reason"], *failures])
            details[bench_name] = detail
            if not detail["passed"]:
                all_passed = False

        return all_passed, details
