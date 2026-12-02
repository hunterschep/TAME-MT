"""The `tame-mt` command line."""

from __future__ import annotations

import argparse
import contextlib
import os
import platform
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy
import sacrebleu

from tame_mt.api import Index, __version__, audit, check_settings, read_lines, score
from tame_mt.artifact import read_cache, write_segments
from tame_mt.errors import TameError
from tame_mt.metrics import parse_scores
from tame_mt.report import render, to_json
from tame_mt.types import Config

_PROGRAM = "tame-mt"


def main(argv: Sequence[str] | None = None) -> int:
    try:
        status = _run(argv)
    except SystemExit as error:
        # argparse exits after --help, --version, or a usage error.
        status = error.code if isinstance(error.code, int) else 0
    except BrokenPipeError:
        _silence_stdout()
        return 0
    except KeyboardInterrupt:
        return 130
    except (TameError, OSError) as error:
        message = _os_message(error) if isinstance(error, OSError) else str(error)
        print(f"{_PROGRAM}: error: {message}", file=sys.stderr)
        return 2
    try:
        # Buffered help and version output can fail only here, so flush before exiting.
        sys.stdout.flush()
    except BrokenPipeError:
        _silence_stdout()
        return 0
    return status


def _run(argv: Sequence[str] | None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    handler: Callable[[argparse.Namespace], int] = args.handler
    return handler(args)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=_PROGRAM, allow_abbrev=False)
    parser.description = "Evaluate MT output alongside its overlap with the training data."
    parser.add_argument("--version", action="version", version=f"{_PROGRAM} {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    score_cmd = commands.add_parser(
        "score", allow_abbrev=False, help="Score systems and report exposure."
    )
    _add_common(score_cmd, cache=True)
    group = score_cmd.add_argument_group("systems")
    group.add_argument(
        "--hyp", metavar="[NAME=]FILE", action="append", help="System output. Repeat for more."
    )
    group.add_argument(
        "--scores",
        metavar="METRIC:SYSTEM=FILE",
        action="append",
        help="One score per segment from another metric. SYSTEM can be TM.",
    )
    score_cmd.set_defaults(handler=_run_analysis)

    audit_cmd = commands.add_parser(
        "audit", allow_abbrev=False, help="Report exposure without scoring systems."
    )
    _add_common(audit_cmd, cache=False)
    audit_cmd.set_defaults(handler=_run_analysis)

    index_cmd = commands.add_parser(
        "index", allow_abbrev=False, help="Build, inspect, or verify a saved index."
    )
    actions = index_cmd.add_subparsers(dest="index_command", required=True, metavar="COMMAND")
    build = actions.add_parser("build", allow_abbrev=False, help="Build an index.")
    build.add_argument("--train-src", metavar="FILE", required=True, help="Training source.")
    build.add_argument("--train-tgt", metavar="FILE", help="Training target.")
    build.add_argument("--out", metavar="FILE", required=True, help="Index file to write.")
    _add_index_settings(build)
    build.set_defaults(handler=_run_index_build)
    for action, handler, text in (
        ("info", _run_index_info, "Show rows and settings."),
        ("verify", _run_index_verify, "Check every byte for damage."),
    ):
        sub = actions.add_parser(action, allow_abbrev=False, help=text)
        sub.add_argument("path", metavar="FILE", help="Index file.")
        sub.set_defaults(handler=handler)

    doctor = commands.add_parser("doctor", allow_abbrev=False, help="Check the installation.")
    doctor.set_defaults(handler=_run_doctor)
    return parser


def _add_index_settings(group: argparse._ActionsContainer) -> None:
    group.add_argument(
        "--ngram-orders", metavar="LIST", help="Character n-gram orders, 1 to 6. Default: 3,4,5."
    )
    group.add_argument(
        "--normalize", metavar="LIST", help="Any of lower,diacritics,punct. Default: none."
    )
    group.add_argument("--threads", metavar="N", type=int, help="Default: automatic.")


def _add_common(parser: argparse.ArgumentParser, *, cache: bool) -> None:
    data = parser.add_argument_group("training data")
    data.add_argument("--train-src", metavar="FILE", help="Training source.")
    data.add_argument("--train-tgt", metavar="FILE", help="Training target.")
    data.add_argument("--index", metavar="FILE", help="Saved index.")
    if cache:
        data.add_argument("--cache", metavar="FILE", help="Saved cache.")
    test = parser.add_argument_group("test data")
    test.add_argument("--test-src", metavar="FILE", help="Test source.")
    test.add_argument("--ref", metavar="FILE", action="append", help="Reference. Repeat for more.")
    opts = parser.add_argument_group("settings")
    opts.add_argument("--metrics", metavar="LIST", help="bleu,chrf,chrf++. Default: bleu,chrf.")
    _add_index_settings(opts)
    opts.add_argument("--bins", metavar="FAR,NEAR", help="Source exposure bins. Default: 0.3,0.7.")
    opts.add_argument("--leak-thresholds", metavar="LIST", help="Default: 0.7,0.85,0.95.")
    opts.add_argument(
        "--clean-threshold",
        metavar="NUMBER",
        type=float,
        help="Pair exposure that removes a segment from the clean subset. Default: 0.85.",
    )
    opts.add_argument("--bleu-tokenize", metavar="NAME", help="SacreBLEU tokenizer. Default: 13a.")
    opts.add_argument(
        "--bootstrap", metavar="N", type=int, help="Samples, or 0 for none. Default: 1000."
    )
    out = parser.add_argument_group("output")
    out.add_argument("--json-out", metavar="FILE", help="JSON report.")
    out.add_argument(
        "--cache-out", metavar="FILE", help="Cache for score --cache. Has training text."
    )
    out.add_argument("--segments-out", metavar="FILE", help="Per-segment results without text.")
    out.add_argument("--tm-out", metavar="FILE", help="TM output, one line per segment.")
    out.add_argument("--quiet", action="store_true", help="No text report.")


def _run_analysis(args: argparse.Namespace) -> int:
    scoring = args.command == "score"
    references: list[str] = args.ref or []
    systems = _parse_hypotheses(args.hyp or []) if scoring else []
    imported = _parse_score_options(args.scores or []) if scoring else []
    cache: str | None = args.cache if scoring else None
    _check_options(args, cache, bool(systems), bool(references))
    changes = _config_changes(args)
    inputs = [
        ("--train-src", args.train_src),
        ("--train-tgt", args.train_tgt),
        ("--index", args.index),
        ("--cache", cache),
        ("--test-src", args.test_src),
        *(("--ref", path) for path in references),
        *(("--hyp", path) for _, path in systems),
        *(("--scores", path) for _, _, path in imported),
    ]
    outputs = [
        ("--json-out", args.json_out),
        ("--cache-out", args.cache_out),
        ("--segments-out", args.segments_out),
        ("--tm-out", args.tm_out),
    ]
    _check_paths(inputs, outputs)

    # Read the small files first, so a bad path fails before a long index build.
    reference_lines = [read_lines(path) for path in references]
    system_lines = {name: read_lines(path) for name, path in systems}
    scores: dict[str, dict[str, list[float]]] = {}
    for metric, system, path in imported:
        scores.setdefault(metric, {})[system] = parse_scores(read_lines(path), path)

    if cache is not None:
        found = read_cache(cache)
        config = replace(found.config, **changes)
        check_settings(config, found.config, "cache")
        # The files written below must record the settings this run reports with.
        found = replace(found, config=config)
    else:
        source = read_lines(args.test_src)
        if args.index is not None:
            index = Index.open(args.index)
            config = replace(index.config, **changes)
            check_settings(config, index.config, "index")
        else:
            config = Config(**changes)
            index = _build_index(args, config)
        if (scoring or args.tm_out) and not index.has_target:
            raise TameError("the index has no training targets, which score and --tm-out need")
        found = audit(index, source, reference_lines, config, threads=args.threads)
    if (scoring or args.tm_out) and found.tm is None:
        raise TameError("the cache has no training targets, which score and --tm-out need")

    report = score(found, reference_lines, system_lines, scores=scores, config=config)
    if args.cache_out is not None:
        write_segments(args.cache_out, found, __version__, include_tm=True)
    if args.segments_out is not None:
        write_segments(args.segments_out, found, __version__, include_tm=False)
    if args.tm_out is not None:
        _write_text(Path(args.tm_out), "".join(f"{line}\n" for line in found.tm or ()))
    if args.json_out is not None:
        _write_text(Path(args.json_out), to_json(report))
    if not args.quiet:
        sys.stdout.write(render(report))
        sys.stdout.flush()
    return 0


def _check_options(
    args: argparse.Namespace, cache: str | None, has_systems: bool, has_references: bool
) -> None:
    """Check rules that involve several options, before reading any file."""
    scoring = args.command == "score"
    if scoring and not has_systems:
        raise TameError("score needs at least one --hyp")
    if scoring and not has_references:
        raise TameError("score needs at least one --ref")
    if args.train_tgt is not None and args.train_src is None:
        raise TameError("--train-tgt needs --train-src")
    if sum(value is not None for value in (args.train_src, args.index, cache)) != 1:
        options = "--train-src, --index or --cache" if scoring else "--train-src or --index"
        raise TameError(f"exactly one of {options} is required")
    if cache is not None and args.test_src is not None:
        raise TameError("--cache cannot be used with --test-src")
    if cache is None and args.test_src is None:
        raise TameError("--test-src is required" + (" unless --cache is used" if scoring else ""))
    if args.train_src is not None and args.train_tgt is None and (scoring or args.tm_out):
        raise TameError("score and --tm-out need training targets, so add --train-tgt")


def _build_index(args: argparse.Namespace, config: Config) -> Index:
    source = read_lines(args.train_src)
    target = None if args.train_tgt is None else read_lines(args.train_tgt)
    return Index.build(source, target, config, threads=args.threads)


def _config_changes(args: argparse.Namespace) -> dict[str, Any]:
    """Return only the settings given on the command line."""
    changes: dict[str, Any] = {}
    if args.threads is not None and args.threads < 1:
        raise TameError("--threads must be at least 1")
    if args.ngram_orders is not None:
        changes["ngram_orders"] = _parse_orders(args.ngram_orders)
    if args.normalize is not None:
        chosen = _parse_normalize(args.normalize)
        changes["lowercase"] = "lower" in chosen
        changes["strip_diacritics"] = "diacritics" in chosen
        changes["normalize_punctuation"] = "punct" in chosen
    if args.command == "index":
        return changes
    if args.metrics is not None:
        changes["metrics"] = tuple(args.metrics.split(",")) if args.metrics else ()
    if args.bins is not None:
        bins = _parse_numbers(args.bins, "--bins")
        if len(bins) != 2:
            raise TameError(f"--bins expects FAR,NEAR, got {args.bins!r}")
        changes["far_threshold"], changes["near_threshold"] = bins
    if args.leak_thresholds is not None:
        changes["leak_thresholds"] = _parse_numbers(args.leak_thresholds, "--leak-thresholds")
    if args.clean_threshold is not None:
        changes["clean_threshold"] = args.clean_threshold
    if args.bleu_tokenize is not None:
        changes["bleu_tokenize"] = args.bleu_tokenize
    if args.bootstrap is not None:
        changes["samples"] = args.bootstrap
    return changes


def _parse_orders(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in value.split(","))
    except ValueError:
        raise TameError(f"--ngram-orders expects integers, got {value!r}") from None


def _parse_normalize(value: str) -> list[str]:
    chosen = value.split(",") if value else []
    if len(set(chosen)) != len(chosen) or not set(chosen) <= {"lower", "diacritics", "punct"}:
        raise TameError(f"--normalize got unknown or repeated names: {value!r}")
    return chosen


def _parse_numbers(value: str, option: str) -> tuple[float, ...]:
    try:
        return tuple(float(part) for part in value.split(","))
    except ValueError:
        raise TameError(f"{option} expects numbers, got {value!r}") from None


def _parse_hypotheses(values: Sequence[str]) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    names: set[str] = set()
    for value in values:
        head, separator, tail = value.partition("=")
        named = bool(separator) and "/" not in head and "\\" not in head
        path = tail if named else value
        name = head if named else path.replace("\\", "/").rsplit("/", 1)[-1]
        if not name or not path:
            raise TameError(f"--hyp has an empty name or path: {value!r}")
        if name in names:
            raise TameError(f"--hyp repeats the name {name!r}")
        names.add(name)
        entries.append((name, path))
    return entries


def _parse_score_options(values: Sequence[str]) -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for value in values:
        metric, colon, rest = value.partition(":")
        system, equals, path = rest.partition("=")
        if not (colon and equals and metric and system and path):
            raise TameError(f"--scores expects METRIC:SYSTEM=FILE, got {value!r}")
        if (metric, system) in seen:
            raise TameError(f"--scores repeats {metric}:{system}")
        seen.add((metric, system))
        entries.append((metric, system, path))
    return entries


def _check_paths(
    inputs: Sequence[tuple[str, str | None]], outputs: Sequence[tuple[str, str | None]]
) -> None:
    """Make sure that no output would replace an input or another output."""
    known = [(option, Path(path)) for option, path in inputs if path is not None]
    for option, path in outputs:
        if path is None:
            continue
        candidate = Path(path)
        for other, existing in known:
            if _same_file(candidate, existing):
                raise TameError(f"{option} and {other} name the same file: {path}")
        known.append((option, candidate))


def _same_file(first: Path, second: Path) -> bool:
    """Report whether two names would reach the same file."""
    if first.resolve() == second.resolve():
        return True
    first_exists, second_exists = first.exists(), second.exists()
    if first_exists and second_exists:
        try:
            return os.path.samefile(first, second)
        except FileNotFoundError:
            return False
    # Only names that do not exist yet can still collide, because an existing one
    # was compared above. Folders that ignore case make such names one file.
    # Probing for that would create a file, so assume case folding on macOS and
    # Windows, whose filesystems usually ignore case, and not on other systems.
    return (
        not first_exists
        and not second_exists
        and sys.platform in ("darwin", "win32")
        and str(first.resolve()).casefold() == str(second.resolve()).casefold()
    )


def _write_text(path: Path, text: str) -> None:
    """Replace `path` only after writing the whole text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _silence_stdout() -> None:
    """Keep the interpreter from reporting the closed pipe again at exit."""
    with contextlib.suppress(OSError, ValueError):
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def _os_message(error: OSError) -> str:
    reason = error.strerror or str(error)
    return f"{error.filename}: {reason}" if error.filename else reason


def _run_index_build(args: argparse.Namespace) -> int:
    config = Config(**_config_changes(args))
    inputs = [("--train-src", args.train_src), ("--train-tgt", args.train_tgt)]
    _check_paths(inputs, [("--out", args.out)])
    built = _build_index(args, config)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    built.save(args.out)
    print(f"Built index with {built.rows} rows: {args.out}")
    print(f"{_PROGRAM}: warning: {args.out} contains the training text", file=sys.stderr)
    return 0


def _run_index_info(args: argparse.Namespace) -> int:
    index = Index.open(args.path)
    config = index.config
    print(f"rows: {index.rows}")
    print(f"has_target: {'yes' if index.has_target else 'no'}")
    print(f"ngram_orders: {','.join(str(order) for order in config.ngram_orders)}")
    print(f"lowercase: {'yes' if config.lowercase else 'no'}")
    print(f"strip_diacritics: {'yes' if config.strip_diacritics else 'no'}")
    print(f"normalize_punctuation: {'yes' if config.normalize_punctuation else 'no'}")
    print(f"size: {Path(args.path).stat().st_size}")
    return 0


def _run_index_verify(args: argparse.Namespace) -> int:
    Index.open(args.path).verify()
    print(f"OK: {args.path}")
    return 0


def _run_doctor(args: argparse.Namespace) -> int:
    tiny = Index.build(["tame-mt"], ["tame-mt"])
    checked = audit(tiny, ["tame-mt"], [["tame-mt"]])
    print(f"TAME-MT: {__version__}")
    print(f"Python: {platform.python_version()}")
    print(f"SacreBLEU: {sacrebleu.__version__}")
    print(f"NumPy: {numpy.__version__}")
    print(f"Unicode: {checked.unicode_version}")
    print(f"Platform: {platform.platform()}")
    print("engine: ok")
    return 0
