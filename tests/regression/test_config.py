"""Regression tests for settings that were previously accepted."""

from __future__ import annotations

from pathlib import Path

import pytest
from tame_mt import Config
from tame_mt.cli import main
from tame_mt.errors import ConfigError

MAX_SAMPLES = 100_000


def test_samples_may_not_exceed_the_limit() -> None:
    assert Config(samples=MAX_SAMPLES).samples == MAX_SAMPLES
    with pytest.raises(ConfigError, match="samples"):
        Config(samples=MAX_SAMPLES + 1)


def test_a_huge_bootstrap_count_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train_source = tmp_path / "train.src"
    train_target = tmp_path / "train.tgt"
    test_source = tmp_path / "test.src"
    reference = tmp_path / "test.ref"
    hypothesis = tmp_path / "hyp.out"
    train_source.write_text("alpha beta gamma\n", encoding="utf-8")
    train_target.write_text("uno dos tres\n", encoding="utf-8")
    test_source.write_text("alpha beta gamma\n", encoding="utf-8")
    reference.write_text("uno dos tres\n", encoding="utf-8")
    hypothesis.write_text("uno dos tres\n", encoding="utf-8")
    status = main(
        [
            "score",
            "--train-src",
            str(train_source),
            "--train-tgt",
            str(train_target),
            "--test-src",
            str(test_source),
            "--ref",
            str(reference),
            "--hyp",
            str(hypothesis),
            "--bootstrap",
            str(MAX_SAMPLES + 1),
            "--quiet",
        ]
    )
    captured = capsys.readouterr()
    assert (status, captured.out) == (2, "")
    assert "samples" in captured.err
