"""Training-aware evaluation for machine translation."""

from tame_mt.api import Index, __version__, audit, read_lines, score
from tame_mt.errors import TameError
from tame_mt.report import render, to_json
from tame_mt.types import Config

__all__ = [
    "Config",
    "Index",
    "TameError",
    "__version__",
    "audit",
    "read_lines",
    "render",
    "score",
    "to_json",
]
