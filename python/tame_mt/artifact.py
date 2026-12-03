"""Segment files: reusable caches and shareable diagnostics without text."""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, fields
from hashlib import sha256
from pathlib import Path
from typing import Any, BinaryIO

from tame_mt.errors import ConfigError, FormatError
from tame_mt.types import Audit, Config, DataInfo, Match, Segment

CACHE_VERSION = 1
_FORMAT = "tame-mt-segments"
_HEX = frozenset("0123456789abcdef")
_RERUN = "damaged or not a TAME-MT segment file; run `tame-mt audit` again"
_Entry = tuple[Segment, str | None]


@contextmanager
def atomic_write(path: Path) -> Iterator[BinaryIO]:
    """Open `path` for writing. The file is replaced only if the block finishes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as stream:
            yield stream
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_segments(path: str | Path, audit: Audit, tame_version: str, *, include_tm: bool) -> None:
    """Write an audit as JSON Lines. `include_tm` stores training-target text."""
    destination = Path(path)
    if include_tm and audit.tm is not None and len(audit.tm) != len(audit.segments):
        raise ValueError("tm must have one entry per segment")
    gz = destination.name.endswith(".gz")
    mode = "none" if audit.tm is None else "included" if include_tm else "omitted"
    digest = sha256()
    with atomic_write(destination) as raw:
        compressed = gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") if gz else None
        with compressed or nullcontext(raw) as stream:

            def put(record: dict[str, Any]) -> None:
                line = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode()
                digest.update(line)
                stream.write(line)

            put(
                {
                    "format": _FORMAT,
                    "version": CACHE_VERSION,
                    "tame_version": tame_version,
                    "unicode_version": audit.unicode_version,
                    "config": asdict(audit.config),
                    "data": asdict(audit.data),
                    "tm": mode,
                }
            )
            for index, segment in enumerate(audit.segments):
                record: dict[str, Any] = {"index": index, **asdict(segment)}
                if include_tm and audit.tm is not None:
                    record["tm"] = audit.tm[index]
                put(record)
            stream.write((json.dumps({"sha256": digest.hexdigest()}) + "\n").encode())


def read_cache(path: str | Path) -> Audit:
    """Read and validate a file that can be scored."""
    location = Path(path)
    label = str(location)
    raw = location.read_bytes()
    try:
        data = gzip.decompress(raw) if location.name.endswith(".gz") else raw
        text = data.decode("utf-8")
    except (OSError, EOFError, zlib.error) as error:
        raise FormatError(f"{label}: invalid gzip data: {error}") from error
    except UnicodeDecodeError as error:
        raise FormatError(f"{label}: invalid UTF-8: {error}") from error
    parts = text.rsplit("\n", 2)
    _need(len(parts) == 3 and not parts[2], label, _RERUN)
    body, footer = parts[0] + "\n", parts[1]
    check = _load(footer, label)
    valid = isinstance(check, dict) and set(check) == {"sha256"}
    _need(valid and check["sha256"] == sha256(body.encode("utf-8")).hexdigest(), label, _RERUN)
    lines = body.split("\n")[:-1]
    where = f"{location}:1"
    config, unicode_version, info, mode = _header(_load(lines[0], where), where)
    rows = lines[1:]
    _need(len(rows) == info.test_segments, label, f"expected {info.test_segments} segments")
    parsed = [_segment(line, location, i, mode, info) for i, line in enumerate(rows)]
    tm = tuple(t for _, t in parsed if t is not None) if mode == "included" else None
    return Audit(config, unicode_version, info, tuple(s for s, _ in parsed), tm)


def _load(line: str, where: str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        if len({key for key, _ in pairs}) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)

    try:
        return json.loads(line, object_pairs_hook=unique)
    except (ValueError, RecursionError) as error:
        # Python also rejects very long integers and very deep nesting.
        raise FormatError(f"{where}: invalid JSON: {error}") from error


def _need(ok: bool, where: str, message: str) -> None:
    if not ok:
        raise FormatError(f"{where}: {message}")


def _keys(value: object, names: Any, where: str) -> dict[str, Any]:
    expected = set(names.split() if isinstance(names, str) else names)
    if type(value) is dict and set(value) == expected:
        return value
    raise FormatError(f"{where}: keys must be exactly {sorted(expected)}")


def _one(value: object, kind: Any, where: str) -> Any:
    if kind is str and type(value) is str:
        # A JSON escape can hold a lone surrogate, which no UTF-8 file can store.
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise FormatError(f"{where}: must be valid UTF-8") from None
        return value
    if kind in (int, str, bool, list) and type(value) is kind:
        return value
    if kind == "share" and (type(value) is int or type(value) is float):
        _need(0 <= value <= 1, where, "must be between 0 and 1")
        return float(value)
    if kind == "hash" and type(value) is str and len(value) == 64 and set(value) <= _HEX:
        return value
    raise FormatError(f"{where}: must be {kind.__name__ if isinstance(kind, type) else kind}")


def _header(value: object, where: str) -> tuple[Config, str, DataInfo, str]:
    node = _keys(value, "format version tame_version unicode_version config data tm", where)
    _need(node["format"] == _FORMAT, where, _RERUN)
    _need(type(node["version"]) is int and node["version"] == CACHE_VERSION, where, _RERUN)
    _one(node["tame_version"], str, where)
    unicode_version = _one(node["unicode_version"], str, where)
    cfg = _keys(node["config"], [item.name for item in fields(Config)], where)
    lists = ("ngram_orders", "leak_thresholds", "metrics")
    _need(all(type(cfg[name]) is list for name in lists), where, "bad config")
    _one(cfg["bleu_tokenize"], str, where)
    try:
        config = Config(**{**cfg, **{name: tuple(cfg[name]) for name in lists}})
    except (ConfigError, TypeError) as error:
        raise FormatError(f"{where}: {error}") from error
    dat = _keys(node["data"], [item.name for item in fields(DataInfo)], where)
    for name in ("train_rows", "test_segments"):
        dat[name] = _one(dat[name], int, where)
    _need(dat["train_rows"] >= 0 and dat["test_segments"] >= 0, where, "negative count")
    target = dat["train_target_hash"]
    dat["train_target_hash"] = None if target is None else _one(target, "hash", where)
    for name in ("train_source_hash", "test_source_hash"):
        dat[name] = _one(dat[name], "hash", where)
    refs = _one(dat["reference_hashes"], list, where)
    dat["reference_hashes"] = tuple(_one(item, "hash", where) for item in refs)
    info = DataInfo(**dat)
    mode = _one(node["tm"], str, where)
    _need(mode in ("included", "omitted", "none"), where, "bad tm")
    _need((mode == "none") == (info.train_target_hash is None), where, "bad tm")
    _need(mode != "omitted", where, "diagnostics only; use --cache-out to score")
    return config, unicode_version, info, mode


def _match(value: object, where: str, data: DataInfo, source: bool) -> Match | None:
    if value is None:
        return None
    node = _keys(value, [item.name for item in fields(Match)], where)
    score = _one(node["score"], "share", where)
    row = None if node["row"] is None else _one(node["row"], int, where)
    reference = _one(node["reference"], int, where)
    exact = _one(node["exact"], bool, where)
    if score == 0:
        _need(row is None and reference == 0 and not exact, where, "zero score with a match")
    else:
        _need(row is not None and 0 <= row < data.train_rows, where, "row must be below train_rows")
        limit = 1 if source else len(data.reference_hashes)
        _need(0 <= reference < limit, where, f"reference must be below {limit}")
    _need(not exact or score == 1, where, "exact requires a score of 1")
    return Match(score, row, reference, exact)


def _segment(line: str, location: Path, index: int, mode: str, info: DataInfo) -> _Entry:
    where = f"{location}:{index + 2}"
    names = "index source target pair tm" if mode == "included" else "index source target pair"
    node = _keys(_load(line, where), names, where)
    _need(_one(node["index"], int, where) == index, where, f"index must be {index}")
    source = _match(node["source"], f"{where}: source", info, True)
    target = _match(node["target"], f"{where}: target", info, False)
    pair = _match(node["pair"], f"{where}: pair", info, False)
    refs = info.train_target_hash is not None and bool(info.reference_hashes)
    _need(target is None or refs, where, "target exposure needs targets and references")
    _need((pair is None) == (source is None or target is None), where, "pair needs both sides")
    if source is not None and target is not None and pair is not None:
        _need(pair.score <= min(source.score, target.score), where, "pair score above a side")
        _need(not pair.exact or (source.exact and target.exact), where, "bad exact pair")
    tm_text = None if mode != "included" else _one(node["tm"], str, where)
    return Segment(source, target, pair), tm_text
