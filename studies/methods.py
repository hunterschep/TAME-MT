"""The six scoring methods. Each returns one score per test segment."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from data import normalize
from tame_mt import Index, audit

GRADED = ("TAME pair", "TAME source", "Word 4-gram", "Char 5-gram")
METHODS = ("TAME pair", "TAME source", "Exact pair", "Exact source", "Word 4-gram", "Char 5-gram")


def _tame(
    train_src: Sequence[str], train_tgt: Sequence[str], src: Sequence[str], ref: Sequence[str]
):
    found = audit(Index.build(train_src, train_tgt), src, [ref]).segments
    pair = [s.pair.score if s.pair else 0.0 for s in found]
    source = [s.source.score if s.source else 0.0 for s in found]
    return np.array(pair), np.array(source)


def _grams(units: str | list[str], k: int) -> set[str]:
    join = "".join if isinstance(units, str) else " ".join
    return {join(units[i : i + k]) for i in range(len(units) - k + 1)}


def _overlap(train: list[str], test: list[str], order: int, words: bool) -> np.ndarray:
    """Share of each test line's n-grams found anywhere in `train`.

    Short test lines use their longest available order. Those shorter orders are
    searched as substrings of the joined training text, padded with spaces for words.
    """

    def split(line: str) -> str | list[str]:
        return line.split() if words else line

    units = [split(line) for line in test]
    orders = [min(order, len(u)) for u in units]
    wanted: set[str] = set()
    for u, k in zip(units, orders, strict=True):
        if k == order:
            wanted |= _grams(u, k)
    found: set[str] = set()
    for line in train:
        found |= _grams(split(line), order) & wanted
    joined = "\n".join(f" {line} " if words else line for line in train)
    scores = []
    for u, k in zip(units, orders, strict=True):
        grams = _grams(u, k) if k else set()
        if k == order:
            hits = len(grams & found)
        else:
            hits = sum((f" {g} " if words else g) in joined for g in grams)
        scores.append(hits / len(grams) if grams else 0.0)
    return np.array(scores)


def score_all(
    train_src: list[str], train_tgt: list[str], test_src: list[str], test_ref: list[str]
) -> dict[str, np.ndarray]:
    pair, source = _tame(train_src, train_tgt, test_src, test_ref)
    norm_src, norm_tgt = [normalize(x) for x in train_src], [normalize(x) for x in train_tgt]
    src, ref = [normalize(x) for x in test_src], [normalize(x) for x in test_ref]
    pairs, sources = set(zip(norm_src, norm_tgt, strict=True)), set(norm_src)
    exact_pair = np.array([float((s, r) in pairs) for s, r in zip(src, ref, strict=True)])
    exact_source = np.array([float(s in sources) for s in src])
    word = np.minimum(_overlap(norm_src, src, 4, True), _overlap(norm_tgt, ref, 4, True))
    char = np.minimum(_overlap(norm_src, src, 5, False), _overlap(norm_tgt, ref, 5, False))
    return {
        "TAME pair": pair,
        "TAME source": source,
        "Exact pair": exact_pair,
        "Exact source": exact_source,
        "Word 4-gram": word,
        "Char 5-gram": char,
    }
