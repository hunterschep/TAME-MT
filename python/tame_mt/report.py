"""Report output."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Sequence
from dataclasses import fields, is_dataclass
from math import isfinite

from tame_mt.types import Config, Estimate, Report, Summary

SCHEMA_VERSION = 2

_METRIC_NAMES = {"bleu": "BLEU", "chrf": "chrF2", "chrf++": "chrF2++"}
_CONTROL = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})


def _plain(value: object) -> object:
    """Convert dataclasses and tuples to the containers JSON accepts."""
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def to_dict(report: Report) -> dict[str, object]:
    """Return the JSON form described by `schemas/report.schema.json`."""
    return {
        "schema_version": SCHEMA_VERSION,
        "tame_version": report.tame_version,
        "signature": report.signature,
        "unicode_version": report.unicode_version,
        "config": _plain(report.config),
        "metric_signatures": _plain(report.metric_signatures),
        "data": _plain(report.data),
        "exposure": {
            "source": _plain(report.source),
            "target": _plain(report.target),
            "pair": _plain(report.pair),
        },
        "tm": _plain(report.tm),
        "systems": _plain(report.systems),
        "comparisons": _plain(report.comparisons),
        "warnings": _plain(report.warnings),
    }


def to_json(report: Report) -> str:
    """Return strict JSON that ends with a newline."""
    return json.dumps(to_dict(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _text(value: str) -> str:
    """Keep arbitrary names from breaking the line layout."""
    return "".join(" " if unicodedata.category(char) in _CONTROL else char for char in value)


def _metric_name(name: str) -> str:
    return _text(_METRIC_NAMES.get(name, name))


def _metric_decimals(name: str) -> int:
    return 2 if name in _METRIC_NAMES else 4


def _number(value: float | None, decimals: int, signed: bool) -> str:
    if value is None or not isfinite(value):
        return "n/a"
    text = f"{value:.{decimals}f}"
    return text if text.startswith("-") or not signed else "+" + text


def _share(value: float | None) -> str:
    if value is None or not isfinite(value):
        return "n/a"
    return f"{100 * value:.2f}%"


def _estimate(estimate: Estimate, decimals: int, signed: bool) -> str:
    text = _number(estimate.value, decimals, signed)
    if estimate.low is None or estimate.high is None:
        return text
    low = _number(estimate.low, decimals, signed)
    high = _number(estimate.high, decimals, signed)
    return f"{text} [{low}, {high}]"


def _heading(title: str) -> list[str]:
    return [title, "-" * len(title)]


def _table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], align: Sequence[str]
) -> list[str]:
    widths = [len(text) for text in headers]
    for row in rows:
        for index, text in enumerate(row):
            widths[index] = max(widths[index], len(text))

    def line(row: Sequence[str]) -> str:
        cells = [
            text.rjust(width) if how == "right" else text.ljust(width)
            for text, width, how in zip(row, widths, align, strict=True)
        ]
        return "  ".join(cells).rstrip()

    return [line(headers), *(line(row) for row in rows)]


def _threshold_label(side: str, key: str) -> str:
    return f"PairLeak@{key}" if side == "pair" else f">={key}"


def _threshold_lines(sides: Sequence[tuple[str, Summary]], config: Config) -> list[str]:
    # Configured thresholds come first, then any others the summaries hold.
    configured = [repr(threshold) for threshold in config.leak_thresholds]
    found = [key for _, summary in sides for key in summary.at_least]
    keys = [
        key
        for key in dict.fromkeys(configured + found)
        if any(key in summary.at_least for _, summary in sides)
    ]
    if not keys:
        return []
    widths = [max(len(_threshold_label(name, key)) for name, _ in sides) for key in keys]
    name_width = max(len(name) for name, _ in sides)
    lines: list[str] = []
    for name, summary in sides:
        cells = [
            _threshold_label(name, key).ljust(widths[index])
            + " "
            + _share(summary.at_least.get(key))
            for index, key in enumerate(keys)
        ]
        lines.append(name.ljust(name_width) + "  " + "  ".join(cells))
    return lines


def _exposure_section(report: Report) -> list[str] | None:
    sides: list[tuple[str, Summary]] = [("source", report.source)]
    if report.target is not None:
        sides.append(("target", report.target))
    if report.pair is not None:
        sides.append(("pair", report.pair))
    has_data = any(
        summary.defined > 0 or summary.undefined > 0 or summary.mean is not None or summary.at_least
        for _, summary in sides
    )
    if not has_data:
        return None
    show_undefined = any(summary.undefined > 0 for _, summary in sides)
    headers = ["side", "defined"]
    if show_undefined:
        headers.append("undefined")
    headers.extend(["mean", "median", "p95", "exact"])
    rows: list[list[str]] = []
    for name, summary in sides:
        row = [name, str(summary.defined)]
        if show_undefined:
            row.append(str(summary.undefined))
        row.extend(
            [
                _number(summary.mean, 3, False),
                _number(summary.median, 3, False),
                _number(summary.p95, 3, False),
                _share(summary.exact),
            ]
        )
        rows.append(row)
    lines = [
        *_heading("Exposure"),
        *_table(headers, rows, ["left", *["right"] * (len(headers) - 1)]),
    ]
    thresholds = _threshold_lines(sides, report.config)
    if thresholds:
        lines += ["", *_heading("Share at each threshold"), *thresholds]
    return lines


def _quality_section(report: Report) -> list[str] | None:
    systems = [*report.systems]
    if report.tm is not None:
        systems.append(report.tm)
    rows: list[list[str]] = []
    for system in systems:
        name = _text(system.name)
        for metric, estimate in system.corpus.scores.items():
            gain = system.corpus.tm_gain.get(metric)
            decimals = _metric_decimals(metric)
            score = _estimate(estimate, decimals, False)
            gain_text = "n/a" if gain is None else _estimate(gain, decimals, True)
            rows.append([name, _metric_name(metric), score, gain_text])
    if not rows:
        return None
    headers = ["system", "metric", "score", "TM gain"]
    return [*_heading("Quality"), *_table(headers, rows, ["left", "left", "right", "right"])]


def _bins_section(report: Report) -> list[str] | None:
    blocks: list[list[str]] = []
    marked = False
    for system in report.systems:
        groups = [*system.bins]
        if system.clean is not None:
            groups.append(system.clean)
        metrics: list[str] = []
        for group in groups:
            metrics.extend(metric for metric in group.scores if metric not in metrics)
        rows: list[list[str]] = []
        for group in groups:
            small = 0 < group.count < report.config.min_segments
            marked = marked or small
            row = [_text(group.name), f"n={group.count}"]
            for metric in metrics:
                estimate = group.scores.get(metric)
                decimals = _metric_decimals(metric)
                row.append("n/a" if estimate is None else _estimate(estimate, decimals, False))
            row.append("*" if small else "")
            rows.append(row)
        gap = [
            f"ExposureGap  {_metric_name(metric)}  "
            f"{_estimate(estimate, _metric_decimals(metric), True)}"
            for metric, estimate in system.exposure_gap.items()
        ]
        if not rows and not gap:
            continue
        block = [_text(system.name)]
        if rows:
            headers = ["group", "segments", *[_metric_name(metric) for metric in metrics], ""]
            align = ["left", "right", *["right"] * (len(metrics) + 1)]
            block += _table(headers, rows, align)
        block += gap
        blocks.append(block)
    if not blocks:
        return None
    lines = [*_heading("Bins and clean subset")]
    for index, block in enumerate(blocks):
        if index:
            lines.append("")
        lines += block
    if marked:
        lines += [
            "",
            f"* marks a nonempty group with fewer than {report.config.min_segments} segments.",
        ]
    return lines


def _p_value(value: float) -> str:
    if not isfinite(value):
        return "n/a"
    return "p<0.0001" if value < 0.00005 else f"p={value:.4f}"


def _comparison_section(report: Report) -> list[str] | None:
    if not report.comparisons:
        return None
    rows = [
        [
            f"{_text(item.system)} - {_text(item.baseline)}",
            _metric_name(item.metric),
            _estimate(item.difference, _metric_decimals(item.metric), True),
            _p_value(item.p_value),
        ]
        for item in report.comparisons
    ]
    headers = ["comparison", "metric", "difference", "p"]
    return [*_heading("Comparisons"), *_table(headers, rows, ["left", "left", "right", "right"])]


def render(report: Report) -> str:
    """Return the text report."""
    title = f"TAME-MT {_text(report.tame_version)}"
    counts = (
        f"Training rows: {report.data.train_rows}  Test segments: {report.data.test_segments}  "
        f"References: {len(report.data.reference_hashes)}"
    )
    parts: list[list[str]] = [[title, "=" * len(title), counts]]
    for section in (
        _exposure_section(report),
        _quality_section(report),
        _bins_section(report),
        _comparison_section(report),
    ):
        if section:
            parts.append(section)
    if report.warnings:
        parts.append([*_heading("Warnings"), *(_text(item) for item in report.warnings)])
    parts.append([*_heading("Signature"), _text(report.signature)])
    return "\n\n".join("\n".join(line.rstrip() for line in part) for part in parts) + "\n"
