"""Calibration metrics for explicitly supplied probabilities of a binary event."""

import math
from bisect import bisect_right
import sys
from numbers import Integral, Real
from typing import Iterable, Dict


def binary_calibration_metrics(
    probabilities: Iterable[float], outcomes: Iterable[int], *, n_bins: int = 10
) -> Dict[str, float]:
    """Return ECE and binary Brier score for aligned probabilities and 0/1 outcomes.

    ECE uses equal-width bins [i/B, (i+1)/B), including p=1 in the
    final bin, weighted by sample count. Brier is mean (p-y)**2.
    Probabilities refer to the same event as the outcomes (e.g. correctness
    of a predicted answer); hard predictions and token likelihoods are
    not automatically probabilities of that event.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, Integral) or not 0 < n_bins <= sys.maxsize:
        raise ValueError("n_bins must be a positive integer")
    bins: Dict[int, list[tuple[float, int]]] = {}
    squared_errors = []
    for probability, outcome in zip(probabilities, outcomes, strict=True):
        if not isinstance(probability, Real) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("probabilities must be finite real numbers in [0, 1]")
        if not isinstance(outcome, Real) or outcome not in (0, 1):
            raise ValueError("outcomes must be binary (0 or 1)")
        p, y = float(probability), int(outcome)
        index = bisect_right(range(1, int(n_bins)), p, key=lambda edge: edge / n_bins)
        bins.setdefault(index, []).append((p, y))
        squared_errors.append((p - y) ** 2)

    count = len(squared_errors)
    if not count:
        raise ValueError("calibration requires at least one observation")
    ece = math.fsum(abs(math.fsum(p - y for p, y in rows)) for rows in bins.values()) / count
    return {"ece": ece, "brier": math.fsum(squared_errors) / count}
