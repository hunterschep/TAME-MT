"""Bootstrap intervals and paired significance tests."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tame_mt.types import FloatArray

# Bound the entries held per resampling chunk so large inputs stay within a few megabytes.
_CHUNK_ELEMENTS = 1 << 19


def _require_rows(values: FloatArray, name: str) -> None:
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"{name} must be 2-D with one or more rows")


def resample_totals(statistics: FloatArray, samples: int, seed: int) -> FloatArray:
    """Sum `samples` bootstrap resamples of the rows in `statistics`."""
    values = np.asarray(statistics, dtype=np.float64)
    _require_rows(values, "statistics")
    if samples < 0:
        raise ValueError("samples must be at least 0")
    rows, width = values.shape
    totals = np.empty((samples, width), dtype=np.float64)
    rng = np.random.default_rng(seed)
    chunk = max(1, min(samples, _CHUNK_ELEMENTS // rows))
    for start in range(0, samples, chunk):
        stop = min(start + chunk, samples)
        draws = rng.integers(0, rows, size=(stop - start, rows))
        # Sum each column on its own. The gather makes a fresh contiguous array, so
        # the result is independent of how many other columns share the call.
        for column in range(width):
            totals[start:stop, column] = values[draws, column].sum(axis=1)
    return totals


def interval(values: FloatArray, confidence: float) -> tuple[float, float]:
    """Return the percentile interval of `values`."""
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        raise ValueError("values must not be empty")
    tail = (1.0 - confidence) / 2.0
    bounds = np.percentile(data, [100.0 * tail, 100.0 * (1.0 - tail)], method="linear")
    return float(bounds[0]), float(bounds[1])


def randomization_p_value(
    first: FloatArray,
    second: FloatArray,
    score: Callable[[FloatArray], float],
    samples: int,
    seed: int,
) -> float:
    """Return the two-sided p-value of a paired approximate randomization test."""
    first_values = np.asarray(first, dtype=np.float64)
    second_values = np.asarray(second, dtype=np.float64)
    if first_values.shape != second_values.shape:
        raise ValueError("first and second must have the same shape")
    _require_rows(first_values, "first and second")
    if samples < 1:
        raise ValueError("samples must be at least 1")
    rows, width = first_values.shape
    first_total = first_values.sum(axis=0)
    second_total = second_values.sum(axis=0)
    observed = abs(float(score(first_total)) - float(score(second_total)))
    # Scores span several orders of magnitude, so scale the tolerance with the
    # observed difference. Only rounding noise should separate equal results.
    tolerance = 1e-9 * max(1.0, observed)
    delta = first_values - second_values
    rng = np.random.default_rng(seed)
    count = 0
    chunk = max(1, min(samples, _CHUNK_ELEMENTS // rows))
    for start in range(0, samples, chunk):
        stop = min(start + chunk, samples)
        swaps = rng.integers(0, 2, size=(stop - start, rows), dtype=np.uint8)
        swap_sum = np.empty((stop - start, width), dtype=np.float64)
        for column in range(width):
            swap_sum[:, column] = (swaps * delta[:, column]).sum(axis=1)
        swapped_first = first_total - swap_sum
        swapped_second = second_total + swap_sum
        for index in range(stop - start):
            difference = abs(
                float(score(swapped_first[index])) - float(score(swapped_second[index]))
            )
            if difference >= observed - tolerance:
                count += 1
    return (count + 1) / (samples + 1)
