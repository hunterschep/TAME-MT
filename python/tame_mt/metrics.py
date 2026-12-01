"""Corpus metrics with per-segment statistics."""

from __future__ import annotations

from collections.abc import Sequence

from tame_mt.types import FloatArray


class SacreMetric:
    """A SacreBLEU metric for one set of references."""

    name: str
    signature: str

    def __init__(self, name: str, references: Sequence[Sequence[str]], bleu_tokenize: str) -> None:
        raise NotImplementedError

    def statistics(self, hypotheses: Sequence[str]) -> FloatArray:
        """Return one row of statistics per segment."""
        raise NotImplementedError

    def score(self, totals: FloatArray) -> float:
        raise NotImplementedError


class MeanMetric:
    """The mean of per-segment scores from another tool, such as COMET."""

    name: str
    signature: str

    def __init__(self, name: str) -> None:
        raise NotImplementedError

    def statistics(self, scores: Sequence[float]) -> FloatArray:
        raise NotImplementedError

    def score(self, totals: FloatArray) -> float:
        raise NotImplementedError


def parse_scores(lines: Sequence[str], label: str) -> list[float]:
    """Parse one finite number per line. `label` names the file in error messages."""
    raise NotImplementedError
