"""Property tests comparing TAME-MT with a direct implementation of the method."""

import itertools
import uuid
from collections import namedtuple
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st
from property.oracle import bin_of, clean_members, exposure, summarize
from sacrebleu.metrics.bleu import BLEU
from sacrebleu.metrics.chrf import CHRF
from tame_mt import Index, audit, score
from tame_mt.artifact import read_cache, write_segments
from tame_mt.types import Config

ORDERS = tuple(tuple(c) for n in range(1, 7) for c in itertools.combinations(range(1, 7), n))
FRAGMENTS = (
    "a", "b", "ab", "ß", "İ", "ẞ", "ſ", "K", "Ω", "ﬁ", "½", "①", "é", "́", "̧",
    "測", "試", "α", "Σ", "ς", "д", "Ж", "न", "म", "م", "ש", "‘", "“", "‐", "–", "…",
    ".", ",", " ", "\t", " ", " ", "　", "\u0085", " ", "\u001c",
)  # fmt: skip
TEXT = st.one_of(
    st.text(alphabet="abcd", max_size=10),
    st.lists(st.sampled_from(FRAGMENTS), max_size=5).map("".join),
)
CONFIGS = st.builds(
    Config,
    ngram_orders=st.sampled_from(ORDERS),
    lowercase=st.booleans(),
    strip_diacritics=st.booleans(),
    normalize_punctuation=st.booleans(),
    far_threshold=st.sampled_from((0.2, 0.3)),
    near_threshold=st.sampled_from((0.4, 0.7)),
)


Corpus = namedtuple("Corpus", "train_source train_target test_source references")


@st.composite
def corpora(draw, targets: bool | None = None, min_refs: int = 0):
    rows = draw(st.lists(st.tuples(TEXT, TEXT), min_size=1, max_size=4))
    size = draw(st.integers(min_value=1, max_value=5))
    copied = draw(st.lists(st.booleans(), min_size=size, max_size=size))
    chosen = draw(st.lists(st.integers(0, len(rows) - 1), min_size=size, max_size=size))
    sources = [rows[n][0] if c else draw(TEXT) for c, n in zip(copied, chosen, strict=True)]
    first = [rows[n][1] if c else draw(TEXT) for c, n in zip(copied, chosen, strict=True)]
    count = draw(st.integers(min_value=min_refs, max_value=min_refs + 2))
    references = [
        first if number == 0 else draw(st.lists(TEXT, min_size=size, max_size=size))
        for number in range(count)
    ]
    if targets is None:
        targets = draw(st.booleans())
    target_lines = [target for _, target in rows] if targets else None
    return Corpus([source for source, _ in rows], target_lines, sources, references)


@st.composite
def variations(draw):
    example = draw(corpora(min_refs=1))
    extra = draw(st.lists(st.tuples(TEXT, TEXT), min_size=1, max_size=3))
    order = draw(st.permutations(range(len(example.train_source))))
    return example, extra, order


def check_segments(first, second, monotone: bool = False) -> None:
    for old, new in zip(first.segments, second.segments, strict=True):
        for name in ("source", "target", "pair"):
            left, right = getattr(old, name), getattr(new, name)
            assert (left is None) == (right is None)
            if left is not None and monotone:
                assert right.score >= left.score
            elif left is not None:
                # Ties can choose another row or reference, but values stay.
                assert (left.score, left.exact) == (right.score, right.exact)


def check_scores(group, members, system, references, metrics) -> None:
    assert group.count == len(members)
    if not members:
        assert not group.scores
        return
    hypotheses = [system[number] for number in members]
    refs = [[reference[number] for number in members] for reference in references]
    for metric in metrics:
        scorer = BLEU(tokenize="13a") if metric == "bleu" else CHRF()
        expected = scorer.corpus_score(hypotheses, refs).score
        assert group.scores[metric].value == pytest.approx(expected, abs=1e-9)


@given(corpora(), CONFIGS)
def test_exposure_matches_oracle(example, config) -> None:
    index = Index.build(example.train_source, example.train_target, config)
    found = audit(index, example.test_source, example.references, config)
    expected, tm = exposure(example.train_source, example.train_target,
                            example.test_source, example.references, config)  # fmt: skip
    assert (found.segments, found.tm) == (expected, tm)
    for item in found.segments:
        assert (item.pair is None) == (item.source is None or item.target is None)
        if item.pair is not None:
            assert item.pair.score <= min(item.source.score, item.target.score)
            if item.pair.exact:
                assert item.source.exact
                assert item.target.exact
                assert item.pair.score == 1.0


@given(variation=variations(), config=CONFIGS)
def test_training_invariances_artifacts_and_threads(variation, config, tmp_path) -> None:
    example, extra, order = variation
    index = Index.build(example.train_source, example.train_target, config)
    before = audit(index, example.test_source, example.references, config, threads=1)
    four = audit(index, example.test_source, example.references, config, threads=4)
    built = Index.build(example.train_source, example.train_target, config, threads=4)
    assert audit(built, example.test_source, example.references, config, threads=4) == four
    assert before == four
    reporting = replace(config, samples=20)
    assert score(before, example.references, config=reporting) == score(
        four, example.references, config=reporting
    )
    targets = None if example.train_target is None else example.train_target + [t for _, t in extra]
    grown = Index.build(example.train_source + [s for s, _ in extra], targets, config)
    check_segments(before, audit(grown, example.test_source, example.references, config), True)
    reordered_targets = (
        None if example.train_target is None else [example.train_target[i] for i in order]
    )
    reordered = Index.build([example.train_source[i] for i in order], reordered_targets, config)
    check_segments(before, audit(reordered, example.test_source, example.references, config))
    repeated = audit(
        index, example.test_source, [*example.references, example.references[0]], config
    )
    assert (repeated.segments, repeated.tm) == (before.segments, before.tm)
    folder = tmp_path / uuid.uuid4().hex
    folder.mkdir()
    index.save(folder / "train.tameidx")
    reopened = Index.open(folder / "train.tameidx")
    assert audit(reopened, example.test_source, example.references, config) == before
    write_segments(folder / "audit.tamecache", before, "1.0.0", include_tm=True)
    assert read_cache(folder / "audit.tamecache") == before


@given(corpora(targets=True, min_refs=1), CONFIGS)
def test_report_follows_the_method(example, config) -> None:
    config = replace(config, samples=25)
    index = Index.build(example.train_source, example.train_target, config)
    found = audit(index, example.test_source, example.references, config)
    segments, _ = exposure(example.train_source, example.train_target,
                           example.test_source, example.references, config)  # fmt: skip
    assert found.segments == segments
    assert found.tm is not None
    report = score(found, example.references, systems={"copy": found.tm}, config=config)
    assert report.target is not None
    assert report.pair is not None
    for actual, matches in [
        (report.source, [item.source for item in segments]),
        (report.target, [item.target for item in segments]),
        (report.pair, [item.pair for item in segments]),
    ]:
        expected = summarize(matches, config)
        assert (actual.defined, actual.undefined) == (expected.defined, expected.undefined)
        if expected.mean is None:
            assert actual == expected
        else:
            assert (actual.mean, actual.median, actual.p95, actual.exact) == pytest.approx(
                (expected.mean, expected.median, expected.p95, expected.exact), abs=1e-12
            )
            assert actual.at_least == pytest.approx(expected.at_least, abs=1e-12)
    labels = [bin_of(item.source, config) for item in segments]
    result = report.systems[0]
    check_scores(result.corpus, list(range(len(segments))), found.tm,
                 example.references, config.metrics)  # fmt: skip
    assert sum(group.count for group in result.bins) == report.source.defined
    for group in result.bins:
        members = [number for number, label in enumerate(labels) if label == group.name]
        check_scores(group, members, found.tm, example.references, config.metrics)
        if members:
            mean = sum(segments[number].source.score for number in members) / len(members)
            assert group.mean_source == pytest.approx(mean, abs=1e-12)
        else:
            assert group.mean_source is None
    clean = clean_members(segments, config)
    if result.clean is None:
        assert all(item.pair is None for item in segments)
    else:
        assert result.clean.count == len(clean)
        check_scores(result.clean, clean, found.tm, example.references, config.metrics)
    groups = [result.corpus, *result.bins, *([result.clean] if result.clean else [])]
    assert result.corpus.tm_gain
    for group in groups:
        for estimate in group.tm_gain.values():
            assert estimate.value == 0.0
            assert estimate.low == 0.0
            assert estimate.high == 0.0
