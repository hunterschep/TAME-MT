"""Regression tests that outputs may not replace their inputs."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from tame_mt.cli import main


def score_command(corpus: dict[str, Path], *extra: object) -> list[str]:
    return [
        "score",
        "--train-src",
        str(corpus["train.src"]),
        "--train-tgt",
        str(corpus["train.tgt"]),
        "--test-src",
        str(corpus["test.src"]),
        "--ref",
        str(corpus["test.ref"]),
        "--hyp",
        str(corpus["hyp.out"]),
        "--bootstrap",
        "0",
        *(str(item) for item in extra),
    ]


def refuses(argv: Sequence[str], capsys: pytest.CaptureFixture[str]) -> None:
    status = main(list(argv))
    captured = capsys.readouterr()
    assert (status, captured.out) == (2, "")


def test_output_may_not_replace_an_input_through_another_spelling(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    train = corpus["train.src"]
    before = train.read_bytes()
    alias = train.parent / "nested" / ".." / train.name
    refuses(score_command(corpus, "--json-out", alias), capsys)
    assert train.read_bytes() == before
    assert not (train.parent / "nested").exists()


def test_output_may_not_replace_an_input_through_a_symbolic_link(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    train = corpus["train.src"]
    link = train.parent / "report.json"
    try:
        link.symlink_to(train)
    except OSError:
        pytest.skip("symbolic links are not available here")
    before = train.read_bytes()
    refuses(score_command(corpus, "--json-out", link), capsys)
    assert train.read_bytes() == before


def test_output_may_not_replace_an_input_through_a_hard_link(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    train = corpus["train.src"]
    link = train.parent / "report.json"
    try:
        os.link(train, link)
    except OSError:
        pytest.skip("hard links are not available here")
    before = train.read_bytes()
    refuses(score_command(corpus, "--json-out", link), capsys)
    assert train.read_bytes() == before


def test_output_may_not_replace_a_differently_cased_input(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    train = corpus["train.src"]
    alias = train.with_name(train.name.upper())
    if not alias.exists() or not os.path.samefile(train, alias):
        pytest.skip("the filesystem is case-sensitive")
    before = train.read_bytes()
    refuses(score_command(corpus, "--json-out", alias), capsys)
    assert train.read_bytes() == before


@pytest.mark.skipif(
    sys.platform not in ("darwin", "win32"), reason="case folding only applies there"
)
def test_new_outputs_may_not_differ_only_by_case(
    corpus: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "results"
    folder.mkdir()
    (folder / "CaseProbe").write_text("", encoding="utf-8")
    if not (folder / "caseprobe").exists():
        pytest.skip("the folder is case-sensitive")
    lower, upper = folder / "report.json", folder / "REPORT.JSON"
    refuses(score_command(corpus, "--json-out", lower, "--segments-out", upper), capsys)
    assert not lower.exists()
    assert not upper.exists()


def test_index_build_may_not_replace_an_input(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    train = corpus["train.src"]
    link = train.with_name("train.link")
    try:
        os.link(train, link)
    except OSError:
        pytest.skip("hard links are not available here")
    before = train.read_bytes()
    refuses(["index", "build", "--train-src", str(train), "--out", str(link)], capsys)
    assert train.read_bytes() == before
