"""Corpus metrics with per-segment statistics."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from math import isfinite
from typing import Any, cast

import numpy as np
import sacrebleu
from sacrebleu.metrics.bleu import BLEU
from sacrebleu.metrics.chrf import CHRF

from tame_mt.errors import ConfigError, InputError, TameError
from tame_mt.types import METRICS, FloatArray

# A plain ASCII decimal number with optional ASCII spaces or tabs around it.
_SCORE = re.compile(r"[ \t]*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[ \t]*")

_Extract = Callable[[Sequence[str], Sequence[Sequence[str]] | None], Any]
_Compute = Callable[[FloatArray], Any]


def _unsupported() -> TameError:
    return TameError(
        f"SacreBLEU {sacrebleu.__version__} is unsupported: its private statistics hooks changed"
    )


def _check_references(references: Sequence[Sequence[str]]) -> int:
    if len(references) == 0:
        raise InputError("at least one reference is required")
    lengths = [len(reference) for reference in references]
    if any(length == 0 for length in lengths):
        raise InputError("reference streams must not be empty")
    if len(set(lengths)) != 1:
        raise InputError(f"reference streams have different lengths: {lengths}")
    return lengths[0]


def _build(name: str, references: Sequence[Sequence[str]], bleu_tokenize: str) -> BLEU | CHRF:
    if name != "bleu":
        return CHRF(word_order=2 if name == "chrf++" else 0, references=references)
    choices = ", ".join(BLEU.TOKENIZERS)
    if bleu_tokenize not in BLEU.TOKENIZERS:
        raise ConfigError(f"unknown BLEU tokenizer {bleu_tokenize!r}; valid choices are: {choices}")
    try:
        return BLEU(tokenize=bleu_tokenize, references=references)
    except (ImportError, RuntimeError) as exc:
        raise ConfigError(f"BLEU tokenizer {bleu_tokenize!r} is unavailable: {exc}") from exc


def _columns(metric: BLEU | CHRF) -> int:
    """Return the number of statistics each segment contributes."""
    if isinstance(metric, BLEU):
        return 2 + 2 * metric.max_ngram_order
    return 3 * metric.order


class SacreMetric:
    """A SacreBLEU metric for one set of references."""

    name: str
    signature: str

    def __init__(self, name: str, references: Sequence[Sequence[str]], bleu_tokenize: str) -> None:
        if name not in METRICS:
            raise ConfigError(f"unknown metric {name!r}; valid choices are: {', '.join(METRICS)}")
        self._segments = _check_references(references)
        metric = _build(name, references, bleu_tokenize)
        extract = getattr(metric, "_extract_corpus_statistics", None)
        compute = getattr(metric, "_compute_score_from_stats", None)
        if not callable(extract) or not callable(compute):
            raise _unsupported()
        self._extract = cast(_Extract, extract)
        self._compute = cast(_Compute, compute)
        self._columns = _columns(metric)
        probe = self._probe()
        self.name = name
        self.signature = f"{probe.name}|{metric.get_signature()}"

    def _probe(self) -> Any:
        """Check the private hooks on a blank segment and return their score object."""
        try:
            raw = self._extract([""], None)
            rows = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise _unsupported() from exc
        if rows.shape != (1, self._columns):
            raise _unsupported()
        try:
            result = self._compute(rows.sum(axis=0))
        except (TypeError, ValueError) as exc:
            raise _unsupported() from exc
        if not isinstance(getattr(result, "name", None), str):
            raise _unsupported()
        if not isinstance(getattr(result, "score", None), float):
            raise _unsupported()
        return result

    def statistics(self, hypotheses: Sequence[str]) -> FloatArray:
        """Return one row of statistics per segment."""
        if len(hypotheses) != self._segments:
            raise InputError(
                f"got {len(hypotheses)} hypotheses for {self._segments} reference segments"
            )
        raw = self._extract(hypotheses, None)
        return np.asarray(raw, dtype=np.float64)

    def score(self, totals: FloatArray) -> float:
        return float(self._compute(totals).score)


class MeanMetric:
    """The mean of per-segment scores from another tool, such as COMET."""

    name: str
    signature: str

    def __init__(self, name: str) -> None:
        self.name = name
        self.signature = "mean"

    def statistics(self, scores: Sequence[float]) -> FloatArray:
        values = np.asarray(scores, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise InputError(f"{self.name} scores must be finite")
        rows = np.empty((values.size, 2), dtype=np.float64)
        rows[:, 0] = values
        rows[:, 1] = 1.0
        return rows

    def score(self, totals: FloatArray) -> float:
        return float(totals[0] / totals[1])


def parse_scores(lines: Sequence[str], label: str) -> list[float]:
    """Parse one finite number per line. `label` names the file in error messages."""
    values = []
    for number, line in enumerate(lines, 1):
        if _SCORE.fullmatch(line) is None:
            raise InputError(f"{label} line {number}: expected a decimal number, got {line!r}")
        value = float(line)
        if not isfinite(value):
            raise InputError(f"{label} line {number}: expected a finite number, got {line!r}")
        values.append(value)
    return values
