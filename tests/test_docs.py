"""Checks that keep the reference docs and examples accurate."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import tame_mt
from tame_mt.cli import _build_parser

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OPTION = re.compile(r"(?<![\w-])--[a-z][a-z-]*")
FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def _parsers(parser: argparse.ArgumentParser) -> Iterator[argparse.ArgumentParser]:
    yield parser
    for action in parser._actions:
        children = getattr(action, "choices", None)
        if isinstance(children, dict):
            for child in children.values():
                yield from _parsers(child)


def _fences(path: Path) -> Iterator[tuple[list[str], str, int]]:
    text = path.read_text(encoding="utf-8")
    for match in FENCE.finditer(text):
        line = text.count("\n", 0, match.start()) + 1
        yield match.group(1).split(), match.group(2), line


def test_cli_options_are_documented_exactly() -> None:
    # The private parser object is the source of truth for the option list.
    known = {
        option
        for parser in _parsers(_build_parser())
        for action in parser._actions
        for option in action.option_strings
        if option.startswith("--")
    }
    mentioned = set(OPTION.findall((DOCS / "cli.md").read_text(encoding="utf-8")))
    assert known - mentioned == set()
    assert mentioned - known == set()


def test_public_api_is_documented() -> None:
    text = (DOCS / "api.md").read_text(encoding="utf-8")
    missing = [
        name
        for name in tame_mt.__all__
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is None
    ]
    assert missing == []


@pytest.mark.parametrize("path", [ROOT / "README.md", DOCS / "api.md"])
def test_python_blocks_compile(path: Path) -> None:
    for info, code, line in _fences(path):
        if info[:1] == ["python"]:
            compile(code, f"{path.name}:{line}", "exec")


def test_runnable_blocks_run(tmp_path: Path) -> None:
    blocks = [
        (path, code)
        for path in (ROOT / "README.md", DOCS / "api.md")
        for info, code, _ in _fences(path)
        if info[:1] == ["python"] and "runnable" in info[1:]
    ]
    assert blocks
    environment = os.environ | {"PYTHONPATH": str(ROOT / "python")}
    for number, (path, code) in enumerate(blocks):
        script = tmp_path / f"example_{number}.py"
        script.write_text(code, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{path}: {result.stderr}"


def test_relative_links_resolve() -> None:
    missing = []
    for path in [ROOT / "README.md", *sorted(DOCS.glob("*.md"))]:
        for target in LINK.findall(path.read_text(encoding="utf-8")):
            if target.startswith("#") or SCHEME.match(target):
                continue
            relative = target.split("#", 1)[0]
            if not (path.parent / relative).exists():
                missing.append(f"{path.relative_to(ROOT)}: {target}")
    assert not missing, "missing targets: " + ", ".join(missing)


def test_reference_docs_stay_under_the_word_limit() -> None:
    words = sum(
        len((DOCS / name).read_text(encoding="utf-8").split()) for name in ("cli.md", "api.md")
    )
    assert words < 1500
