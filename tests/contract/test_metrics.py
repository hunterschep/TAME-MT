import random
from typing import Any

import numpy as np
import pytest
from sacrebleu.metrics.base import Metric as SacreBase
from sacrebleu.metrics.bleu import BLEU
from sacrebleu.metrics.chrf import CHRF
from tame_mt.errors import ConfigError, InputError, TameError
from tame_mt.metrics import MeanMetric, SacreMetric, parse_scores
from tame_mt.types import METRICS

WORDS = [
    "the",
    "a",
    "cat",
    "dog",
    "sat",
    "on",
    "mat,",
    "hello",
    "world!",
    "12.5",
    "%",
    "été",
    "測試",
    "नमस्ते",
    "--",
    '"quoted"',
    "don't",
]


def corpus(seed: int, size: int = 60) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choices(WORDS, k=rng.randint(0, 12))) for _ in range(size)]


def public(name: str, tokenize: str = "13a") -> Any:
    if name == "bleu":
        return BLEU(tokenize=tokenize)
    return CHRF(word_order=2 if name == "chrf++" else 0)


@pytest.mark.parametrize("name", METRICS)
@pytest.mark.parametrize("references", [1, 3])
def test_matches_public_sacrebleu_for_any_group(name: str, references: int) -> None:
    refs = [corpus(seed) for seed in range(references)]
    metric = SacreMetric(name, refs, "13a")
    for seed in (10, 11):
        hyps = [
            a if i % 3 else b for i, (a, b) in enumerate(zip(corpus(seed), refs[0], strict=True))
        ]
        rows = metric.statistics(hyps)
        assert rows.shape[0] == len(hyps)
        assert rows.dtype == np.float64
        for group in ([*range(60)], [5], [*range(0, 60, 7)], [59, 3, 8]):
            subset = [[ref[i] for i in group] for ref in refs]
            expected = public(name)
            result = expected.corpus_score([hyps[i] for i in group], subset)
            assert metric.score(rows[group].sum(axis=0)) == pytest.approx(result.score, abs=1e-9)
            assert metric.signature == f"{result.name}|{expected.get_signature()}"
    assert metric.name == name


def test_chrf_names_are_not_mixed_up() -> None:
    refs = [corpus(1)]
    plain, plus = (SacreMetric(name, refs, "13a") for name in ("chrf", "chrf++"))
    assert plain.signature.startswith("chrF2|")
    assert plus.signature.startswith("chrF2++|")


def test_tokenizer_changes_only_bleu() -> None:
    refs = [corpus(1)]
    bleu = SacreMetric("bleu", refs, "char")
    expected = public("bleu", "char").corpus_score(corpus(2), refs).score
    assert bleu.score(bleu.statistics(corpus(2)).sum(axis=0)) == pytest.approx(expected, abs=1e-9)
    for name in ("chrf", "chrf++"):
        pair = [SacreMetric(name, refs, tokenizer).signature for tokenizer in ("char", "13a")]
        assert pair[0] == pair[1]


def test_rejects_bad_settings_and_inputs() -> None:
    refs = [["one", "two"]]
    with pytest.raises(ConfigError, match="nonsense"):
        SacreMetric("bleu", refs, "nonsense")
    with pytest.raises(ConfigError, match="ter"):
        SacreMetric("ter", refs, "13a")
    for bad in ([], [[]], [["one", "two"], ["one"]]):
        with pytest.raises(InputError, match="reference"):
            SacreMetric("bleu", bad, "13a")
    for name in METRICS:
        with pytest.raises(InputError, match=r"3.*2|2.*3"):
            SacreMetric(name, refs, "13a").statistics(["a", "b", "c"])


def test_blank_lines_are_scored() -> None:
    refs = [["", "a b c d e", "x"]]
    for name in METRICS:
        metric = SacreMetric(name, refs, "13a")
        hyps = ["", "a b c d e", ""]
        expected = public(name).corpus_score(hyps, refs).score
        totals = metric.statistics(hyps).sum(axis=0)
        assert metric.score(totals) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("hook", ["_extract_corpus_statistics", "_compute_score_from_stats"])
def test_fails_clearly_if_sacrebleu_changes(hook: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for owner in (SacreBase, BLEU, CHRF):
        if hook in vars(owner):
            monkeypatch.delattr(owner, hook)
    # Abstract methods cannot be missing, so let the classes be created without them.
    for owner in (BLEU, CHRF):
        monkeypatch.setattr(owner, "__abstractmethods__", frozenset())
    with pytest.raises(TameError, match="SacreBLEU"):
        SacreMetric("bleu", [["a b c d"]], "13a")


def test_mean_metric() -> None:
    metric = MeanMetric("comet")
    rows = metric.statistics([0.5, -1, 2])
    assert (metric.name, metric.signature) == ("comet", "mean")
    assert rows.tolist() == [[0.5, 1.0], [-1.0, 1.0], [2.0, 1.0]]
    assert metric.score(rows.sum(axis=0)) == pytest.approx(0.5)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(InputError, match="finite"):
            metric.statistics([1.0, bad])


def test_parse_scores() -> None:
    assert parse_scores(["1", " -0.5 ", "1e-3"], "x") == [1.0, -0.5, 0.001]
    for bad in ("", "nan", "-inf", "1,5", "1_000", "abc", "1 2", "٣"):
        with pytest.raises(InputError, match=r"comet\.txt.*line 2"):
            parse_scores(["1", bad], "comet.txt")
