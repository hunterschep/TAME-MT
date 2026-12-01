"""Small, valid objects for tests."""

from tame_mt.types import (
    BINS,
    Audit,
    Comparison,
    Config,
    DataInfo,
    Estimate,
    Group,
    Match,
    Report,
    Segment,
    Summary,
    SystemResult,
)


def data(*, target: bool = True) -> DataInfo:
    return DataInfo(
        train_rows=10,
        test_segments=3,
        train_source_hash="a" * 64,
        train_target_hash="b" * 64 if target else None,
        test_source_hash="c" * 64,
        reference_hashes=("d" * 64, "e" * 64) if target else (),
    )


def audit(*, target: bool = True) -> Audit:
    zero = Match(0.0, None, 0, False)
    exact = Match(1.0, 4, 0, True)
    segments = (
        Segment(exact, Match(1.0, 7, 1, False), Match(0.1 + 0.2, 4, 1, False)),
        Segment(zero, Match(0.5, 0, 0, False), zero),
        Segment(None, Match(0.25, 9, 0, False), None),
    )
    if not target:
        segments = tuple(Segment(item.source, None, None) for item in segments)
    return Audit(
        config=Config(lowercase=True, leak_thresholds=(0.5, 0.851)),
        unicode_version="18.0.0",
        data=data(target=target),
        segments=segments,
        tm=("SECRET one \x85", "", 'SECRET "測試" \\') if target else None,
    )


def group(name: str, count: int = 40, *, gain: bool = True) -> Group:
    scores = {
        "bleu": Estimate(31.25, 29.5, 33.0),
        "chrf": Estimate(54.5, 52.0, 57.125),
        "chrf++": Estimate(50.0),
        "comet": Estimate(0.8125, 0.79, 0.83),
    }
    if not count:
        return Group(name, 0, None)
    return Group(name, count, 0.456, scores, {"bleu": Estimate(7.5, 5.0, 10.0)} if gain else {})


def system(name: str, *, gain: bool = True) -> SystemResult:
    counts = {"exact": 0, "near": 12, "medium": 40, "far": 45}
    return SystemResult(
        name=name,
        corpus=group("corpus", 97, gain=gain),
        bins=tuple(group(item, counts[item], gain=gain) for item in BINS),
        clean=group("clean", 90, gain=gain),
        exposure_gap={"bleu": Estimate(20.75, 10.0, 31.0)},
    )


def report(*, minimal: bool = False) -> Report:
    summary = Summary(97, 3, 0.45, 0.5, 0.9, 0.04, {"0.7": 0.2, "0.85": 0.1234, "0.95": 0.05})
    empty = Summary(0, 3, None, None, None, None, {})
    return Report(
        tame_version="1.0.0",
        signature="tame-mt|test-signature",
        config=Config(),
        unicode_version="18.0.0",
        metric_signatures={} if minimal else {"bleu": "BLEU|nrefs:1", "chrf": "chrF2|nrefs:1"},
        data=data(target=not minimal),
        source=empty if minimal else summary,
        target=None if minimal else summary,
        pair=None if minimal else summary,
        tm=None if minimal else system("TM", gain=False),
        systems=() if minimal else (system("baseline"), system("modèle 測試")),
        comparisons=()
        if minimal
        else (Comparison("modèle 測試", "baseline", "bleu", Estimate(-1.5, -2.5, 0.25), 0.0312),),
        warnings=() if minimal else ("Only 12 segments are in the near bin.",),
    )
