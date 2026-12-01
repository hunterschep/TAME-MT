"""Report output."""

from __future__ import annotations

from tame_mt.types import Report

SCHEMA_VERSION = 2


def to_dict(report: Report) -> dict[str, object]:
    """Return the JSON form described by `schemas/report.schema.json`."""
    raise NotImplementedError


def to_json(report: Report) -> str:
    """Return strict JSON that ends with a newline."""
    raise NotImplementedError


def render(report: Report) -> str:
    """Return the text report."""
    raise NotImplementedError
