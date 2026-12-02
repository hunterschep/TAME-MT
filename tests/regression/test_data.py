"""Regression tests for corpus reading and segment caches."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

import pytest
from tame_mt import Index, audit, read_lines
from tame_mt.artifact import read_cache, write_segments
from tame_mt.cli import main
from tame_mt.errors import FormatError


def run(argv: Sequence[object], capsys: pytest.CaptureFixture[str]) -> None:
    status = main([str(item) for item in argv])
    captured = capsys.readouterr()
    assert status == 0, captured.err


def test_recaching_records_the_settings_of_the_run(
    corpus: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = tmp_path / "first.cache"
    second = tmp_path / "second.cache"
    segments = tmp_path / "second.jsonl"
    report = tmp_path / "report.json"
    run(
        [
            "audit",
            "--train-src",
            corpus["train.src"],
            "--train-tgt",
            corpus["train.tgt"],
            "--test-src",
            corpus["test.src"],
            "--ref",
            corpus["test.ref"],
            "--bins",
            "0.5,0.9",
            "--bootstrap",
            "0",
            "--cache-out",
            first,
            "--quiet",
        ],
        capsys,
    )
    run(
        [
            "score",
            "--cache",
            first,
            "--ref",
            corpus["test.ref"],
            "--hyp",
            corpus["hyp.out"],
            "--bins",
            "0.1,0.2",
            "--bootstrap",
            "0",
            "--cache-out",
            second,
            "--segments-out",
            segments,
            "--json-out",
            report,
            "--quiet",
        ],
        capsys,
    )
    assert json.loads(report.read_text(encoding="utf-8"))["config"]["far_threshold"] == 0.1
    stored = read_cache(second).config
    assert (stored.far_threshold, stored.near_threshold) == (0.1, 0.2)
    header = json.loads(segments.read_text(encoding="utf-8").splitlines()[0])
    assert (header["config"]["far_threshold"], header["config"]["near_threshold"]) == (0.1, 0.2)


@pytest.mark.parametrize("where", ["tm", "unicode_version"])
def test_cache_reader_rejects_lone_surrogates(
    corpus: dict[str, Path], tmp_path: Path, where: str
) -> None:
    index = Index.build(read_lines(corpus["train.src"]), read_lines(corpus["train.tgt"]))
    found = audit(index, read_lines(corpus["test.src"]), [read_lines(corpus["test.ref"])])
    path = tmp_path / "run.cache"
    write_segments(path, found, "1.0.0", include_tm=True)

    rows = [json.loads(line) for line in path.read_bytes().split(b"\n")[:-1]]
    rows[0 if where == "unicode_version" else 1][where] = "\ud800"
    body = b"".join((json.dumps(row, ensure_ascii=True) + "\n").encode() for row in rows[:-1])
    path.write_bytes(body + json.dumps({"sha256": sha256(body).hexdigest()}).encode() + b"\n")

    written = [json.loads(line) for line in path.read_bytes().split(b"\n")[:-1]]
    assert written[0 if where == "unicode_version" else 1][where] == "\ud800"
    with pytest.raises(FormatError, match="UTF-8"):
        read_cache(path)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX can open a directory before reading")
def test_gzip_path_file_system_error_is_an_os_error(tmp_path: Path) -> None:
    folder = tmp_path / "corpus.gz"
    folder.mkdir()
    with pytest.raises(OSError, match="Is a directory"):
        read_lines(folder)
