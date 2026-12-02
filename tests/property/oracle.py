"""A slow, direct implementation of `docs/method.md` for property tests."""

import re
import unicodedata

from tame_mt.types import Match, Segment, Summary

WHITESPACE = frozenset("\t\n\v\f\r \x85\xa0                　")
_SPACES = re.compile("[" + re.escape("".join(WHITESPACE)) + "]+")
_PUNCT = str.maketrans("‘’‚‛“”„‟‐‑‒–—―", "''''" + '"' * 4 + "-" * 6)


def normalize(text, config):
    text = unicodedata.normalize("NFKC", text)
    if config.normalize_punctuation:
        text = text.translate(_PUNCT)
    if config.lowercase:
        for _ in range(2):
            text = unicodedata.normalize("NFKC", text.casefold())
    if config.strip_diacritics:
        decomposed = unicodedata.normalize("NFD", text)
        text = unicodedata.normalize(
            "NFKC", "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
        )
    # Collapse each run of Unicode White_Space and trim the ends.
    return _SPACES.sub(" ", text).strip(" ")


def gram_set(text, orders):
    if not text:
        return frozenset()
    if len(text) < orders[0]:
        return frozenset((text,))
    return frozenset(
        text[start : start + order] for order in orders for start in range(len(text) - order + 1)
    )


def similarity(left, right, orders):
    left_grams, right_grams = gram_set(left, orders), gram_set(right, orders)
    if not left_grams or not right_grams:
        return 0.0
    shared = len(left_grams & right_grams)
    return shared / (len(left_grams) + len(right_grams) - shared)


def _best(candidates):
    score, exact, row, reference = max(candidates, key=lambda c: (c[0], c[1], -c[2], -c[3]))
    if score == 0.0:
        return Match(0.0, None, 0, False)
    return Match(score, row, reference, exact)


def exposure(train_sources, train_targets, test_sources, references, config):
    orders = config.ngram_orders
    sources = [normalize(line, config) for line in train_sources]
    targets = None if train_targets is None else [normalize(line, config) for line in train_targets]
    segments = []
    for number, line in enumerate(test_sources):
        text = normalize(line, config)
        refs = [normalize(reference[number], config) for reference in references]
        source = None
        if text:
            source = _best(
                [
                    (similarity(text, row, orders), row == text, j, 0)
                    for j, row in enumerate(sources)
                ]
            )
        target = None
        if targets is not None and any(refs):
            target = _best(
                [
                    (similarity(ref, row, orders), row == ref, j, k)
                    for k, ref in enumerate(refs)
                    if ref
                    for j, row in enumerate(targets)
                ]
            )
        pair = None
        if source is not None and target is not None:
            pair = _best(
                [
                    (
                        min(similarity(text, s, orders), similarity(ref, t, orders)),
                        s == text and t == ref,
                        j,
                        k,
                    )
                    for k, ref in enumerate(refs)
                    if ref
                    for j, (s, t) in enumerate(zip(sources, targets, strict=True))
                ]
            )
        segments.append(Segment(source, target, pair))
    tm = None
    if train_targets is not None:
        tm = tuple(
            "" if s.source is None or s.source.row is None else train_targets[s.source.row]
            for s in segments
        )
    return tuple(segments), tm


def summarize(matches, config):
    defined = [match for match in matches if match is not None]
    if not defined:
        return Summary(0, len(matches), None, None, None, None, {})
    values = [match.score for match in defined]
    ordered = sorted(values)

    def at(share):
        position = (len(ordered) - 1) * share
        low = int(position)
        if position == low:
            return ordered[low]
        return ordered[low] + (ordered[low + 1] - ordered[low]) * (position - low)

    return Summary(
        len(defined),
        len(matches) - len(defined),
        sum(values) / len(values),
        at(0.5),
        at(0.95),
        sum(match.exact for match in defined) / len(defined),
        {repr(t): sum(v >= t for v in values) / len(values) for t in config.leak_thresholds},
    )


def bin_of(match, config):
    if match is None:
        return None
    if match.exact:
        return "exact"
    if match.score >= config.near_threshold:
        return "near"
    return "medium" if match.score >= config.far_threshold else "far"


def clean_members(segments, config):
    limit = config.clean_threshold
    return [n for n, s in enumerate(segments) if s.pair is None or s.pair.score < limit]
