"""Errors with messages meant for users. File system failures use OSError instead."""


class TameError(Exception):
    """Base class for TAME-MT errors."""


class ConfigError(TameError, ValueError):
    """A setting is invalid or does not match the data being reused."""


class InputError(TameError, ValueError):
    """Corpus text or scores are invalid or misaligned."""


class FormatError(TameError, ValueError):
    """An index or cache file is invalid, corrupt, or from an unsupported version."""
