import gzip
import json
from dataclasses import replace
from hashlib import sha256
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from factories import audit
from jsonschema import Draft202012Validator
from tame_mt.artifact import CACHE_VERSION, read_cache, write_segments
from tame_mt.errors import FormatError


def saved(path: Path, *, target: bool = True, include_tm: bool = True) -> Path:
    write_segments(path, audit(target=target), "1.0.0", include_tm=include_tm)
    return path


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().split(b"\n")[:-1]]


def write_signed(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write edited rows with a correct checksum, so only their values are wrong."""
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    path.write_bytes(body + json.dumps({"sha256": sha256(body).hexdigest()}).encode() + b"\n")


@pytest.mark.parametrize("name", ["run.tamecache", "nested/run.tamecache.gz"])
@pytest.mark.parametrize("target", [True, False])
def test_round_trip(tmp_path: Path, name: str, target: bool) -> None:
    path = saved(tmp_path / name, target=target)
    assert read_cache(path) == audit(target=target)
    assert read_cache(str(path)) == audit(target=target)
    first = path.read_bytes()
    assert saved(path, target=target).read_bytes() == first
    assert [item.name for item in path.parent.iterdir()] == [path.name]
    assert first.startswith(b"\x1f\x8b") == name.endswith(".gz")


def test_file_has_the_agreed_shape(tmp_path: Path) -> None:
    path = saved(tmp_path / "run.tamecache")
    header, *rows, footer = lines(path)
    assert list(header) == [
        "format", "version", "tame_version", "unicode_version", "config", "data", "tm",
    ]  # fmt: skip
    assert (header["format"], header["version"]) == ("tame-mt-segments", CACHE_VERSION)
    assert header["tm"] == "included"
    assert list(rows[0]) == ["index", "source", "target", "pair", "tm"]
    assert rows[0]["source"] == {"score": 1.0, "row": 4, "reference": 0, "exact": True}
    assert rows[2]["source"] is None
    body = path.read_bytes()[: path.read_bytes().rindex(b'{"sha256"')]
    assert footer == {"sha256": sha256(body).hexdigest()}

    schema = json.loads(
        (resources.files("tame_mt") / "schemas" / "cache.schema.json").read_text(encoding="utf-8")
    )
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for line in (header, *rows, footer):
        validator.validate(line)
    assert not validator.is_valid({**rows[0], "extra": 1})
    assert not validator.is_valid({**header, "tm": "maybe"})


def test_diagnostics_have_no_text_and_cannot_be_scored(tmp_path: Path) -> None:
    path = saved(tmp_path / "segments.jsonl", include_tm=False)
    assert b"SECRET" not in path.read_bytes()
    header, *rows, _ = lines(path)
    assert header["tm"] == "omitted"
    assert all("tm" not in row for row in rows)
    with pytest.raises(FormatError, match=r"segments\.jsonl.*--cache-out"):
        read_cache(path)


def test_source_only_files_need_no_tm_text(tmp_path: Path) -> None:
    for include_tm in (True, False):
        path = saved(tmp_path / f"{include_tm}.jsonl", target=False, include_tm=include_tm)
        assert lines(path)[0]["tm"] == "none"
        assert read_cache(path) == audit(target=False)


def test_failed_writes_keep_the_old_file(tmp_path: Path) -> None:
    path = saved(tmp_path / "run.tamecache")
    before = path.read_bytes()
    bad = replace(audit(), tm=("ok", "\ud800", "ok"))
    with pytest.raises(ValueError, match=r"."):
        write_segments(path, bad, "1.0.0", include_tm=True)
    assert path.read_bytes() == before
    assert [item.name for item in tmp_path.iterdir()] == [path.name]


def test_every_changed_or_missing_byte_is_detected(tmp_path: Path) -> None:
    path = saved(tmp_path / "run.tamecache")
    good = path.read_bytes()
    for position in range(len(good)):
        for mask in (0x01, 0x80):
            changed = bytearray(good)
            changed[position] ^= mask
            path.write_bytes(changed)
            with pytest.raises(FormatError, match=r"run\.tamecache"):
                read_cache(path)
    for length in range(len(good)):
        path.write_bytes(good[:length])
        with pytest.raises(FormatError, match=r"run\.tamecache"):
            read_cache(path)
    path.write_bytes(good + b"\n")
    with pytest.raises(FormatError):
        read_cache(path)


def test_bad_gzip_files_are_reported(tmp_path: Path) -> None:
    path = saved(tmp_path / "run.gz")
    good = path.read_bytes()
    for bad in (good[: len(good) // 2], good[:-4], b"plain", b"", gzip.compress(b"hello\n")):
        path.write_bytes(bad)
        with pytest.raises(FormatError, match=r"run\.gz"):
            read_cache(path)
    with pytest.raises(FileNotFoundError):
        read_cache(tmp_path / "missing")


MATCH = {"score": 0.5, "row": 1, "reference": 0, "exact": False}
BAD_VALUES: list[tuple[int, list[str], Any]] = [
    (0, ["version"], 99),
    (0, ["format"], "other"),
    (0, ["tm"], "none"),
    (0, ["config", "far_threshold"], 2),
    (0, ["config", "surprise"], 1),
    (0, ["config", "ngram_orders"], "345"),
    (0, ["data", "train_rows"], True),
    (0, ["data", "train_rows"], -1),
    (0, ["data", "test_segments"], 4),
    (0, ["data", "train_target_hash"], None),
    (0, ["data", "reference_hashes"], []),
    (0, ["data", "test_source_hash"], "not a hash"),
    (1, ["index"], 1),
    (1, ["index"], False),
    (1, ["tm"], None),
    (1, ["surprise"], 1),
    (1, ["source", "score"], 1.5),
    (1, ["source", "score"], float("nan")),
    (1, ["source", "score"], 0.9),
    (1, ["source", "row"], 10),
    (1, ["source", "row"], None),
    (1, ["source", "reference"], 1),
    (1, ["source", "exact"], 1),
    (1, ["target", "reference"], 2),
    (1, ["target", "score"], 0.1),
    (1, ["pair"], None),
    (2, ["pair"], MATCH),
    (2, ["source", "row"], 3),
    (3, ["pair"], MATCH),
    (3, ["target"], None),
]


@pytest.mark.parametrize(("line", "keys", "value"), BAD_VALUES)
def test_invalid_values_are_rejected(
    tmp_path: Path, line: int, keys: list[str], value: Any
) -> None:
    path = saved(tmp_path / "run.tamecache")
    rows = lines(path)[:-1]
    node = rows[line]
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    write_signed(path, rows)
    if (line, keys) == (3, ["target"]):
        # A target can be undefined when every reference is blank.
        assert read_cache(path).segments[2].target is None
        return
    with pytest.raises(FormatError, match=r"run\.tamecache"):
        read_cache(path)


def test_duplicate_keys_are_rejected(tmp_path: Path) -> None:
    path = saved(tmp_path / "run.tamecache")
    body = path.read_bytes()[: path.read_bytes().rindex(b'{"sha256"')]
    body = body.replace(b'{"index": 0,', b'{"index": 0, "index": 0,', 1)
    body = body.replace(b'{"index":0,', b'{"index":0,"index":0,', 1)
    assert body.count(b'"index"') == 4
    path.write_bytes(body + json.dumps({"sha256": sha256(body).hexdigest()}).encode() + b"\n")
    with pytest.raises(FormatError, match=r"run\.tamecache"):
        read_cache(path)


def test_old_files_say_what_to_do(tmp_path: Path) -> None:
    path = tmp_path / "old.tamecache"
    path.write_text('{"index": 0, "source_exposure": 1.0, "bin": "near"}\n', encoding="utf-8")
    with pytest.raises(FormatError, match=r"old\.tamecache.*tame-mt audit"):
        read_cache(path)


@pytest.mark.parametrize("value", ["[" * 100_000 + "]" * 100_000, "9" * 10_000])
def test_extreme_json_is_rejected(tmp_path: Path, value: str) -> None:
    path = saved(tmp_path / "run.tamecache")
    body = path.read_bytes()[: path.read_bytes().rindex(b'{"sha256"')]
    body = body.replace(b'"index": 0', b'"index": ' + value.encode(), 1)
    path.write_bytes(body + json.dumps({"sha256": sha256(body).hexdigest()}).encode() + b"\n")
    with pytest.raises(FormatError, match=r"run\.tamecache"):
        read_cache(path)
