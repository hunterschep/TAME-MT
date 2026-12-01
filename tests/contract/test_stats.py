import tracemalloc

import numpy as np
import pytest
from tame_mt.stats import interval, randomization_p_value, resample_totals


def mean(totals: np.ndarray) -> float:
    return float(totals[0] / totals[1])


def with_counts(values: object) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.column_stack([values, np.ones_like(values)])


def test_resamples_keep_the_row_count_and_are_reproducible() -> None:
    statistics = with_counts(np.arange(50))
    original = statistics.copy()
    totals = resample_totals(statistics, 200, 7)
    assert totals.shape == (200, 2)
    assert totals.dtype == np.float64
    assert np.all(totals[:, 1] == 50)
    assert np.array_equal(totals, resample_totals(statistics, 200, 7))
    assert not np.array_equal(totals, resample_totals(statistics, 200, 8))
    assert len(np.unique(totals[:, 0])) > 100
    assert np.array_equal(statistics, original)


@pytest.mark.parametrize("rows", [1, 2, 37, 5_000])
def test_draws_depend_only_on_rows_samples_and_seed(rows: int) -> None:
    rng = np.random.default_rng(1)
    first = rng.integers(0, 100, (rows, 3)).astype(np.float64)
    second = rng.integers(0, 100, (rows, 12)).astype(np.float64)
    together = resample_totals(np.hstack([first, second]), 60, 3)
    apart = [resample_totals(first, 60, 3), resample_totals(second, 60, 3)]
    assert np.array_equal(together, np.hstack(apart))


def test_resamples_have_the_bootstrap_mean_and_spread() -> None:
    values = np.random.default_rng(5).normal(10, 3, 400)
    means = resample_totals(with_counts(values), 8_000, 11)[:, 0] / 400
    assert means.mean() == pytest.approx(values.mean(), abs=0.02)
    assert means.std() == pytest.approx(values.std() / 20, rel=0.05)


def test_large_inputs_use_little_memory() -> None:
    statistics = np.ones((100_000, 10))
    tracemalloc.start()
    totals = resample_totals(statistics, 300, 1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.all(totals == 100_000)
    assert peak < 64_000_000


def test_resample_rejects_bad_shapes() -> None:
    assert resample_totals(np.ones((3, 2)), 0, 1).shape == (0, 2)
    for bad in (np.ones((0, 2)), np.ones(3)):
        with pytest.raises(ValueError, match="row"):
            resample_totals(bad, 10, 1)


def test_interval_uses_linear_percentiles() -> None:
    low, high = interval(np.arange(101, dtype=np.float64)[::-1], 0.9)
    assert (type(low), type(high)) == (float, float)
    assert (low, high) == (pytest.approx(5), pytest.approx(95))
    assert interval(np.array([2.5]), 0.95) == (2.5, 2.5)
    with pytest.raises(ValueError, match="value"):
        interval(np.array([]), 0.95)


def test_p_value_is_one_without_a_difference() -> None:
    same = with_counts([1, 2, 3, 4])
    assert randomization_p_value(same, same.copy(), mean, 100, 1) == 1.0


def test_p_value_matches_full_enumeration() -> None:
    first, second = with_counts([3, 5, 2, 8, 6, 7, 4, 9]), with_counts([1, 4, 3, 5, 6, 2, 3, 5])
    difference = first[:, 0] - second[:, 0]
    signs = np.array(np.meshgrid(*[[1, -1]] * 8)).reshape(8, -1)
    expected = np.mean(np.abs(difference @ signs) >= abs(difference.sum()) - 1e-9)
    actual = randomization_p_value(first, second, mean, 20_000, 3)
    assert actual == pytest.approx(expected, abs=0.006)
    assert actual == randomization_p_value(second, first, mean, 20_000, 3)
    assert actual == randomization_p_value(first, second, mean, 20_000, 3)


def test_p_value_is_never_zero_and_counts_float_ties() -> None:
    first, second = with_counts(np.full(200, 9.0)), with_counts(np.zeros(200))
    assert randomization_p_value(first, second, mean, 99, 1) == 1 / 100
    # With one segment, every swap has the same absolute difference.
    single = randomization_p_value(with_counts([0.1 + 0.2]), with_counts([0.1]), mean, 50, 1)
    assert single == 1.0


def test_p_value_uses_totals_not_per_segment_scores() -> None:
    first = np.array([[1.0, 1.0], [90.0, 100.0]])
    second = np.array([[0.0, 1.0], [91.0, 100.0]])
    # The corpus ratios are equal even though the mean segment ratios are not.
    assert randomization_p_value(first, second, mean, 50, 1) == 1.0


def test_p_value_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="shape"):
        randomization_p_value(np.ones((2, 2)), np.ones((3, 2)), mean, 10, 1)
    with pytest.raises(ValueError, match="row"):
        randomization_p_value(np.ones((0, 2)), np.ones((0, 2)), mean, 10, 1)
    with pytest.raises(ValueError, match="sample"):
        randomization_p_value(np.ones((2, 2)), np.ones((2, 2)), mean, 0, 1)
