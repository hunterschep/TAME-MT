"""Segment files: reusable caches and shareable diagnostics without text."""

from __future__ import annotations

from pathlib import Path

from tame_mt.types import Audit

CACHE_VERSION = 1


def write_segments(path: str | Path, audit: Audit, tame_version: str, *, include_tm: bool) -> None:
    """Write an audit as JSON Lines. `include_tm` stores training-target text."""
    raise NotImplementedError


def read_cache(path: str | Path) -> Audit:
    """Read and validate a file that can be scored."""
    raise NotImplementedError
