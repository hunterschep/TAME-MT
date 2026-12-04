"""Build indexes, audit exposure, and score systems."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import version
from os import PathLike

import numpy as np

from tame_mt import _native
from tame_mt.errors import ConfigError, InputError
from tame_mt.metrics import MeanMetric, SacreMetric
from tame_mt.stats import interval, randomization_p_value, resample_totals
from tame_mt.types import (
    BINS,
    Audit,
    Comparison,
    Config,
    DataInfo,
    Estimate,
    FloatArray,
    Group,
    Match,
    Metric,
    Report,
    Segment,
    Summary,
    SystemResult,
)

__version__ = version("tame-mt")

Path = str | PathLike[str]
TM = "TM"
_GROUPS = ("corpus", *BINS, "clean")


def read_lines(path: Path) -> list[str]:
    """Read a UTF-8 text file, or a gzip file if its name ends in `.gz`."""
    return _native.read_lines(path)


def _native_settings(config: Config) -> tuple[list[int], bool, bool, bool]:
    return (
        list(config.ngram_orders),
        config.lowercase,
        config.strip_diacritics,
        config.normalize_punctuation,
    )


def build_index_file(
    source: Path, target: Path | None, out: Path, config: Config, *, threads: int | None = None
) -> int:
    """Index training files, save the result and return its row count. Uses less memory
    than `Index.build` followed by `save`."""
    return _native.build_file(source, target, out, _native_settings(config), threads)


class Index:
    """A searchable training corpus."""

    def __init__(self, native: _native.Index) -> None:
        self._native = native

    @classmethod
    def build(
        cls,
        source: Sequence[str],
        target: Sequence[str] | None = None,
        config: Config | None = None,
        *,
        threads: int | None = None,
    ) -> Index:
        """Index training lines. Pair and TM results need `target`."""
        lines = None if target is None else list(target)
        settings = _native_settings(config or Config())
        return cls(_native.Index.build(list(source), lines, settings, threads))

    @classmethod
    def open(cls, path: Path) -> Index:
        """Open a saved index. Only use files you trust, or call `verify` first."""
        return cls(_native.Index.open(path))

    def save(self, path: Path) -> None:
        """Save the index. The file contains the original training text."""
        self._native.save(path)

    def verify(self) -> None:
        """Check every byte of an index file. Raise `FormatError` if anything is wrong."""
        self._native.verify()

    @property
    def rows(self) -> int:
        return self._native.rows

    @property
    def has_target(self) -> bool:
        return self._native.has_target

    @property
    def config(self) -> Config:
        """Return the settings used to build this index, with default reporting settings."""
        orders, lowercase, strip_diacritics, normalize_punctuation = self._native.settings
        return Config(
            ngram_orders=tuple(orders),
            lowercase=lowercase,
            strip_diacritics=strip_diacritics,
            normalize_punctuation=normalize_punctuation,
        )


def check_settings(config: Config, saved: Config, label: str) -> None:
    """Raise `ConfigError` if `config` would need different exposure results."""
    wanted, actual = config.exposure_settings(), saved.exposure_settings()
    changed = [name for name in wanted if wanted[name] != actual[name]]
    if changed:
        details = ", ".join(f"{name}={actual[name]}" for name in changed)
        raise ConfigError(f"the {label} was made with different settings: {details}")


def audit(
    index: Index,
    source: Sequence[str],
    references: Sequence[Sequence[str]] = (),
    config: Config | None = None,
    *,
    threads: int | None = None,
) -> Audit:
    """Measure how close each test segment is to the training data.

    `references` holds one list of lines per reference translation.
    """
    config = config or index.config
    check_settings(config, index.config, "index")
    if not index.rows:
        raise InputError("the training data is empty")
    if not source:
        raise InputError("the test source is empty")
    for number, lines in enumerate(references, 1):
        if len(lines) != len(source):
            raise InputError(
                f"reference {number} has {len(lines)} lines but the test source has {len(source)}"
            )

    native = index._native
    by_segment = [list(lines) for lines in zip(*references, strict=True)]
    found = native.search(list(source), by_segment or [[] for _ in source], threads)
    segments = tuple(
        Segment(*(None if item is None else Match(*item) for item in result)) for result in found
    )
    tm = None
    if index.has_target:
        rows = [item.source.row if item.source else None for item in segments]
        targets = iter(native.target_lines([row for row in rows if row is not None]))
        tm = tuple("" if row is None else next(targets) for row in rows)
    source_hash, target_hash = native.hashes()
    data = DataInfo(
        train_rows=index.rows,
        test_segments=len(segments),
        train_source_hash=source_hash,
        train_target_hash=target_hash,
        test_source_hash=_native.hash_lines(list(source)),
        reference_hashes=tuple(_native.hash_lines(list(lines)) for lines in references),
    )
    return Audit(config, _native.UNICODE_VERSION, data, segments, tm)


def score(
    audit: Audit,
    references: Sequence[Sequence[str]] = (),
    systems: Mapping[str, Sequence[str]] | None = None,
    *,
    scores: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    config: Config | None = None,
) -> Report:
    """Build a report from an audit and any number of systems.

    `references` must be the ones used for the audit. `scores` adds metrics from other
    tools as `{metric: {system: one score per segment}}`. Use the system name "TM" for
    scores of the TM output. Later systems are compared with the first one.
    """
    config = config or audit.config
    systems = systems or {}
    scores = scores or {}
    check_settings(config, audit.config, "audit")
    _check_inputs(audit, references, systems, scores)

    outputs = dict(systems)
    if audit.tm is not None and references:
        outputs[TM] = audit.tm
    groups = _groups(audit, config)
    scored: dict[str, dict[str, _Scored]] = {name: {} for name in outputs}
    metrics: list[Metric] = []
    if outputs:
        for name in config.metrics:
            metric = SacreMetric(name, references, config.bleu_tokenize)
            metrics.append(metric)
            for system, lines in outputs.items():
                scored[system][name] = _Scored(metric, metric.statistics(lines), groups, config)
    for name, by_system in scores.items():
        mean = MeanMetric(name)
        metrics.append(mean)
        for system, values in by_system.items():
            scored[system][name] = _Scored(mean, mean.statistics(values), groups, config)

    tm = scored.pop(TM, None)
    signatures = {metric.name: metric.signature for metric in metrics}
    # Pair exposure is available with training targets and references, even when
    # every value is undefined, as with only blank references.
    has_pair = audit.data.train_target_hash is not None and bool(audit.data.reference_hashes)
    results = tuple(
        _result(audit, name, items, tm or {}, groups, has_pair) for name, items in scored.items()
    )
    return Report(
        tame_version=__version__,
        signature=_signature(audit, config, signatures),
        config=config,
        unicode_version=audit.unicode_version,
        metric_signatures=signatures,
        data=audit.data,
        source=_summary([item.source for item in audit.segments], config),
        target=_summary([item.target for item in audit.segments], config) if has_pair else None,
        pair=_summary([item.pair for item in audit.segments], config) if has_pair else None,
        tm=None if tm is None else _result(audit, TM, tm, {}, groups, has_pair),
        systems=results,
        comparisons=_compare(scored, config),
        warnings=_warnings(audit, groups, config, has_pair),
    )


def _check_inputs(
    audit: Audit,
    references: Sequence[Sequence[str]],
    systems: Mapping[str, Sequence[str]],
    scores: Mapping[str, Mapping[str, Sequence[float]]],
) -> None:
    if systems and not references:
        raise InputError("scoring a system needs at least one reference")
    hashes = tuple(_native.hash_lines(list(lines)) for lines in references)
    if hashes != audit.data.reference_hashes and (references or systems):
        raise InputError("the references differ from the ones used for the audit")
    if any(name.strip() == TM for name in systems):
        raise InputError(f"{TM!r} is reserved for the translation-memory baseline")
    size = audit.data.test_segments
    for name, lines in systems.items():
        if not name.strip():
            raise InputError("system names must not be blank")
        if len(lines) != size:
            raise InputError(f"{name} has {len(lines)} lines but the test set has {size}")
    known = {*systems, TM} if audit.tm is not None and references else set(systems)
    for metric, by_system in scores.items():
        if not metric.strip() or metric in ("bleu", "chrf", "chrf++"):
            raise InputError(f"{metric!r} cannot be used as the name of an imported metric")
        for name, values in by_system.items():
            if name not in known:
                raise InputError(f"{metric} scores were given for unknown system {name!r}")
            if len(values) != size:
                raise InputError(
                    f"{metric} has {len(values)} scores for {name} but the test set has {size}"
                )


def _groups(audit: Audit, config: Config) -> dict[str, list[int]]:
    """Return the segment numbers in the corpus, each bin, and the clean subset."""
    groups: dict[str, list[int]] = {name: [] for name in _GROUPS}
    for number, segment in enumerate(audit.segments):
        groups["corpus"].append(number)
        if segment.source is not None:
            groups[_bin(segment.source, config)].append(number)
        if segment.pair is None or segment.pair.score < config.clean_threshold:
            groups["clean"].append(number)
    return groups


def _bin(source: Match, config: Config) -> str:
    if source.exact:
        return "exact"
    if source.score >= config.near_threshold:
        return "near"
    return "medium" if source.score >= config.far_threshold else "far"


@dataclass(frozen=True, slots=True)
class _Value:
    """A score and its bootstrap samples."""

    value: float
    samples: FloatArray
    confidence: float

    def minus(self, other: _Value) -> _Value:
        return replace(self, value=self.value - other.value, samples=self.samples - other.samples)

    def estimate(self) -> Estimate:
        if not self.samples.size:
            return Estimate(self.value)
        return Estimate(self.value, *interval(self.samples, self.confidence))


class _Scored:
    """One system scored with one metric, for every nonempty group."""

    def __init__(
        self,
        metric: Metric,
        statistics: FloatArray,
        groups: Mapping[str, Sequence[int]],
        config: Config,
    ) -> None:
        self.metric = metric
        self.statistics = statistics
        self.values: dict[str, _Value] = {}
        for offset, (name, members) in enumerate(groups.items()):
            if members:
                rows = statistics[list(members)]
                # Systems share draws within a group. Groups use different seeds, so the
                # near and far bins are resampled independently.
                totals = resample_totals(rows, config.samples, config.seed + offset)
                samples = np.array([metric.score(total) for total in totals], dtype=np.float64)
                value = metric.score(rows.sum(axis=0))
                self.values[name] = _Value(value, samples, config.confidence)


def _result(
    audit: Audit,
    name: str,
    scored: Mapping[str, _Scored],
    tm: Mapping[str, _Scored],
    groups: Mapping[str, Sequence[int]],
    has_pair: bool,
) -> SystemResult:
    def group(label: str) -> Group:
        members = groups[label]
        sources = [item.score for i in members if (item := audit.segments[i].source)]
        values = {key: item.values[label] for key, item in scored.items() if members}
        return Group(
            name=label,
            count=len(members),
            mean_source=float(np.mean(sources)) if sources else None,
            scores={key: value.estimate() for key, value in values.items()},
            tm_gain={
                key: value.minus(tm[key].values[label]).estimate()
                for key, value in values.items()
                if key in tm
            },
        )

    gap = {
        key: item.values["near"].minus(item.values["far"]).estimate()
        for key, item in scored.items()
        if groups["near"] and groups["far"]
    }
    return SystemResult(
        name=name,
        corpus=group("corpus"),
        bins=tuple(group(label) for label in BINS),
        clean=group("clean") if has_pair else None,
        exposure_gap=gap,
    )


def _compare(scored: Mapping[str, Mapping[str, _Scored]], config: Config) -> tuple[Comparison, ...]:
    if not config.samples or len(scored) < 2:
        return ()
    (baseline, first), *others = scored.items()
    return tuple(
        Comparison(
            system=system,
            baseline=baseline,
            metric=key,
            difference=item.values["corpus"].minus(first[key].values["corpus"]).estimate(),
            p_value=randomization_p_value(
                item.statistics,
                first[key].statistics,
                item.metric.score,
                config.samples,
                config.seed,
            ),
        )
        for system, items in others
        for key, item in items.items()
        if key in first
    )


def _summary(matches: Sequence[Match | None], config: Config) -> Summary:
    defined = [item for item in matches if item is not None]
    undefined = len(matches) - len(defined)
    if not defined:
        return Summary(0, undefined, None, None, None, None, {})
    values = np.array([item.score for item in defined], dtype=np.float64)
    return Summary(
        defined=len(defined),
        undefined=undefined,
        mean=float(values.mean()),
        median=float(np.quantile(values, 0.5)),
        p95=float(np.quantile(values, 0.95)),
        exact=sum(item.exact for item in defined) / len(defined),
        at_least={repr(t): float((values >= t).mean()) for t in config.leak_thresholds},
    )


def _warnings(
    audit: Audit, groups: Mapping[str, Sequence[int]], config: Config, has_pair: bool
) -> tuple[str, ...]:
    size = audit.data.test_segments
    messages = []
    exact = sum(1 for item in audit.segments if item.pair and item.pair.exact)
    if exact:
        messages.append(f"{exact} of {size} test segments are exact copies of training pairs.")
    leaked = size - len(groups["clean"])
    if leaked:
        messages.append(
            f"{leaked} of {size} test segments have pair exposure of at least "
            f"{config.clean_threshold}. Report the clean subset with the corpus score."
        )
    blank = sum(1 for item in audit.segments if item.source is None)
    if blank:
        messages.append(
            f"{blank} test sources are blank. "
            "They have no source or pair exposure and are in no bin."
        )
    for name in (*BINS, "clean"):
        count = len(groups[name])
        if 0 < count < config.min_segments and (name != "clean" or has_pair):
            messages.append(f"Only {count} segments are in the {name} group, so it is unstable.")
    if not groups["near"] or not groups["far"]:
        messages.append("ExposureGap is not available because the near or far bin is empty.")
    return tuple(messages)


def _signature(audit: Audit, config: Config, metrics: Mapping[str, str]) -> str:
    options = {
        "punct": config.normalize_punctuation,
        "lower": config.lowercase,
        "diacritics": config.strip_diacritics,
    }
    parts = {
        "tame-mt": __version__,
        "unicode": audit.unicode_version,
        "norm": "+".join(["nfkc", *(name for name, enabled in options.items() if enabled)]),
        "sim": f"char-jaccard-{_join(config.ngram_orders)}",
        "bins": _join((config.far_threshold, config.near_threshold)),
        "leak": _join(config.leak_thresholds),
        "clean": repr(config.clean_threshold),
        "min": str(config.min_segments),
        "boot": _join((config.samples, config.seed, config.confidence)),
        **{f"metric-{name}": signature for name, signature in metrics.items()},
    }
    return "; ".join(f"{name}={value}" for name, value in parts.items())


def _join(values: Sequence[float]) -> str:
    return ",".join(map(repr, values))
