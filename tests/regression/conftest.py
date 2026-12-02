"""Shared setup for regression tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOY = ROOT / "examples" / "toy"
INPUTS = ("train.src", "train.tgt", "test.src", "test.ref", "hyp.out")


@pytest.fixture
def corpus(tmp_path: Path) -> dict[str, Path]:
    """Copy the toy corpus so a test can try to overwrite it."""
    folder = tmp_path / "corpus"
    folder.mkdir()
    paths = {}
    for name in INPUTS:
        path = folder / name
        shutil.copyfile(TOY / name, path)
        paths[name] = path
    return paths
