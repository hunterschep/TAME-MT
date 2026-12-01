"""Bootstrap intervals and paired significance tests."""

from __future__ import annotations

from collections.abc import Callable

from tame_mt.types import FloatArray


def resample_totals(statistics: FloatArray, samples: int, seed: int) -> FloatArray:
    """Sum `samples` bootstrap resamples of the rows in `statistics`."""
    raise NotImplementedError


def interval(values: FloatArray, confidence: float) -> tuple[float, float]:
    """Return the percentile interval of `values`."""
    raise NotImplementedError


def randomization_p_value(
    first: FloatArray,
    second: FloatArray,
    score: Callable[[FloatArray], float],
    samples: int,
    seed: int,
) -> float:
    """Return the two-sided p-value of a paired approximate randomization test."""
    raise NotImplementedError
