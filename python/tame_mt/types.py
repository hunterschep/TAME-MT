"""Shared settings and results. `docs/method.md` defines what each value means."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from math import isfinite
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from tame_mt.errors import ConfigError

FloatArray = NDArray[np.float64]

BINS = ("exact", "near", "medium", "far")
METRICS = ("bleu", "chrf", "chrf++")
MAX_ORDER = 6
MAX_SAMPLES = 100_000


@dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    """Every setting that can change a reported value."""

    # Exposure settings. An index or cache can only be reused with the same values.
    ngram_orders: tuple[int, ...] = (3, 4, 5)
    lowercase: bool = False
    strip_diacritics: bool = False
    normalize_punctuation: bool = False

    # Reporting settings. These can change when an index or cache is reused.
    far_threshold: float = 0.3
    near_threshold: float = 0.7
    leak_thresholds: tuple[float, ...] = (0.7, 0.85, 0.95)
    clean_threshold: float = 0.85
    metrics: tuple[str, ...] = ("bleu", "chrf")
    bleu_tokenize: str = "13a"
    samples: int = 1000
    seed: int = 12345
    confidence: float = 0.95
    min_segments: int = 30

    def __post_init__(self) -> None:
        orders = self.ngram_orders
        if (
            not orders
            or list(orders) != sorted(set(orders))
            or not all(_is_int(order, 1, MAX_ORDER) for order in orders)
        ):
            raise ConfigError(
                f"ngram_orders must be unique, increasing integers from 1 to {MAX_ORDER}"
            )
        for name in ("lowercase", "strip_diacritics", "normalize_punctuation"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"{name} must be True or False")
        if not (
            _is_share(self.far_threshold)
            and _is_share(self.near_threshold)
            and self.far_threshold <= self.near_threshold
        ):
            raise ConfigError("thresholds must satisfy 0 < far_threshold <= near_threshold <= 1")
        leaks = self.leak_thresholds
        if not all(map(_is_share, leaks)) or list(leaks) != sorted(set(leaks)):
            raise ConfigError("leak_thresholds must be unique, increasing, above 0 and at most 1")
        if not _is_share(self.clean_threshold):
            raise ConfigError("clean_threshold must be above 0 and at most 1")
        if len(set(self.metrics)) != len(self.metrics) or not set(self.metrics) <= set(METRICS):
            raise ConfigError(f"metrics must be unique values from: {', '.join(METRICS)}")
        if not _is_int(self.samples, 0, MAX_SAMPLES):
            raise ConfigError(f"samples must be an integer from 0 to {MAX_SAMPLES}")
        if not _is_int(self.seed, 0):
            raise ConfigError("seed must be an integer of at least 0")
        if not _is_share(self.confidence) or self.confidence == 1:
            raise ConfigError("confidence must be between 0 and 1")
        if not _is_int(self.min_segments, 1):
            raise ConfigError("min_segments must be a positive integer")

    def exposure_settings(self) -> dict[str, object]:
        """Return the settings that an index or cache must match."""
        names = [item.name for item in fields(self)][:4]
        return {name: getattr(self, name) for name in names}


def _is_int(value: object, low: int, high: int | None = None) -> bool:
    return type(value) is int and value >= low and (high is None or value <= high)


def _is_share(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value) and 0 < value <= 1  # type: ignore[arg-type, operator]


@dataclass(frozen=True, slots=True)
class Match:
    """The best training match for one side of a segment, or for the pair."""

    score: float
    row: int | None
    reference: int
    exact: bool


@dataclass(frozen=True, slots=True)
class Segment:
    """Exposure for one test segment. None means undefined, not zero."""

    source: Match | None
    target: Match | None
    pair: Match | None


@dataclass(frozen=True, slots=True)
class DataInfo:
    """Corpus sizes and content hashes. Hashes cover the original lines."""

    train_rows: int
    test_segments: int
    train_source_hash: str
    train_target_hash: str | None
    test_source_hash: str
    reference_hashes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Audit:
    """Exposure results that can be scored many times."""

    config: Config
    unicode_version: str
    data: DataInfo
    segments: tuple[Segment, ...]
    # Translation-memory output, or None when there is no training target.
    tm: tuple[str, ...] | None


class Metric(Protocol):
    """A corpus metric that can be computed from summed per-segment statistics."""

    @property
    def name(self) -> str: ...

    @property
    def signature(self) -> str: ...

    def score(self, totals: FloatArray) -> float:
        """Score one vector of summed statistics."""
        ...


@dataclass(frozen=True, slots=True)
class Estimate:
    """A value and its bootstrap interval. The bounds are None when not computed."""

    value: float
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True, slots=True)
class Group:
    """Results for one set of segments. Scores are missing when they are not available."""

    name: str
    count: int
    mean_source: float | None
    scores: dict[str, Estimate] = field(default_factory=dict)
    # System score minus TM score. Empty for the TM baseline itself.
    tm_gain: dict[str, Estimate] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SystemResult:
    """Results for one system or for the TM baseline."""

    name: str
    corpus: Group
    bins: tuple[Group, ...]
    # Segments below the clean threshold. None when pair exposure is not available.
    clean: Group | None
    # Near-bin score minus far-bin score. Missing when either bin is empty.
    exposure_gap: dict[str, Estimate] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Comparison:
    """A paired comparison: `system` minus `baseline` on the whole corpus."""

    system: str
    baseline: str
    metric: str
    difference: Estimate
    p_value: float


@dataclass(frozen=True, slots=True)
class Summary:
    """Exposure across all defined segments. Shares range from 0 to 1."""

    defined: int
    undefined: int
    mean: float | None
    median: float | None
    p95: float | None
    exact: float | None
    # Share of defined segments at or above each threshold, keyed by `repr(threshold)`.
    at_least: dict[str, float]


@dataclass(frozen=True, slots=True)
class Report:
    """A complete, deterministic report."""

    tame_version: str
    signature: str
    config: Config
    unicode_version: str
    metric_signatures: dict[str, str]
    data: DataInfo
    source: Summary
    target: Summary | None
    pair: Summary | None
    tm: SystemResult | None
    systems: tuple[SystemResult, ...]
    comparisons: tuple[Comparison, ...]
    warnings: tuple[str, ...]
