"""Regression tests for commands whose output pipe is already closed."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from tame_mt import Index, read_lines

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "python"
SCRIPT = "import sys; from tame_mt.cli import main; sys.exit(main(sys.argv[1:]))"
COMMANDS = ("version", "help", "none", "doctor", "info", "verify", "build")


def invoke_with_closed_stdout(argv: list[object]) -> subprocess.CompletedProcess[bytes]:
    reader, writer = os.pipe()
    os.close(reader)
    try:
        return subprocess.run(
            [sys.executable, "-c", SCRIPT, *map(str, argv)],
            stdout=writer,
            stderr=subprocess.PIPE,
            env=os.environ | {"PYTHONPATH": str(PYTHON)},
        )
    finally:
        os.close(writer)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes only")
@pytest.mark.parametrize("command", COMMANDS)
def test_commands_exit_zero_on_a_closed_pipe(tmp_path: Path, command: str) -> None:
    source = tmp_path / "train.src"
    target = tmp_path / "train.tgt"
    source.write_text("alpha beta\n", encoding="utf-8")
    target.write_text("uno dos\n", encoding="utf-8")
    index = tmp_path / "train.tameidx"
    Index.build(read_lines(source), read_lines(target)).save(index)
    output = tmp_path / "built.tameidx"
    argv = {
        "version": ["--version"],
        "help": ["--help"],
        "none": [],
        "doctor": ["doctor"],
        "info": ["index", "info", index],
        "verify": ["index", "verify", index],
        "build": ["index", "build", "--train-src", source, "--train-tgt", target, "--out", output],
    }[command]
    result = invoke_with_closed_stdout(argv)
    assert result.returncode == 0
    assert b"BrokenPipeError" not in result.stderr
    assert b"Exception ignored" not in result.stderr
    if command == "build":
        assert output.exists()
    else:
        assert result.stderr == b""
