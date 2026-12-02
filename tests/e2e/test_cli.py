"""End-to-end tests of the command line, written from the documented interface."""

from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tame_mt import Config, Index, __version__, read_lines, render, to_json
from tame_mt import audit as api_audit
from tame_mt import score as api_score
from tame_mt.artifact import read_cache

Capsys = pytest.CaptureFixture[str]
ROOT = Path(__file__).resolve().parents[2]
TOY = ROOT / "examples" / "toy"
PYTHON = ROOT / "python"
SRC, TGT = TOY / "train.src", TOY / "train.tgt"
TEST, REF, HYP = TOY / "test.src", TOY / "test.ref", TOY / "hyp.out"
BASE = ("--train-src", SRC, "--train-tgt", TGT, "--test-src", TEST, "--ref", REF, "--hyp", HYP)
REF_HYP = ("--ref", REF, "--hyp", HYP)
BOOT = ("--bootstrap", "0")
ERROR = re.compile(r"tame-mt: error: .+\n")
SCRIPT = "import sys; from tame_mt.cli import main; sys.exit(main(sys.argv[1:]))"


def run(capsys: Capsys, *args: object) -> tuple[int, str, str]:
    from tame_mt.cli import main

    try:
        status = main([str(arg) for arg in args])
    except SystemExit as error:
        status = error.code if isinstance(error.code, int) else 0
    captured = capsys.readouterr()
    return (0 if status is None else status), captured.out, captured.err


def go(capsys: Capsys, *args: object) -> str:
    status, out, err = run(capsys, *args)
    assert (status, err) == (0, ""), err
    return out


def failed(capsys: Capsys, *args: object) -> str:
    status, out, err = run(capsys, *args)
    assert (status, out) == (2, "")
    assert ERROR.fullmatch(err), err
    return err


def refused(capsys: Capsys, *args: object) -> str:
    status, out, err = run(capsys, *args)
    assert (status, out) == (2, "")
    assert "Traceback" not in err
    return err


def fresh(*extra: object) -> list[object]:
    return ["score", *BASE, *extra]


def from_index(index: Path, *extra: object) -> list[object]:
    return ["score", "--index", index, "--test-src", TEST, *REF_HYP, *extra]


def from_cache(cache: Path, *extra: object) -> list[object]:
    return ["score", "--cache", cache, *REF_HYP, *extra]


def audit_cmd(*extra: object, target: Any = TGT, refs: Any = (REF,)) -> list[object]:
    args: list[object] = ["audit", "--train-src", SRC, "--test-src", TEST]
    args += ["--train-tgt", target] if target is not None else []
    for ref in refs:
        args += ["--ref", ref]
    return [*args, *extra]


def config(**values: Any) -> Config:
    return Config(samples=0, **values)


def expected(want: Config, **options: Any) -> tuple[Any, Any]:
    """Build the report the CLI should produce for the same inputs."""
    train, target = options.get("train", SRC), options.get("target", TGT)
    test, refs = options.get("test", TEST), options.get("refs", (REF,))
    systems = options.get("systems", {"hyp.out": HYP})
    index = Index.build(read_lines(train), None if target is None else read_lines(target), want)
    references = [read_lines(path) for path in refs]
    found = api_audit(index, read_lines(test), references, want)
    outputs = {name: read_lines(path) for name, path in systems.items()}
    return found, api_score(found, references, outputs, scores=options.get("scores"), config=want)


def tree_args(root: Path, *extra: object) -> list[object]:
    paths = [root / name for name in ("train.src", "train.tgt", "test.src", "test.ref", "hyp.out")]
    args: list[object] = ["score", "--train-src", paths[0], "--train-tgt", paths[1]]
    return [*args, "--test-src", paths[2], "--ref", paths[3], "--hyp", paths[4], *extra]


def write_tree(root: Path, texts: tuple[str, ...], change: Any = str) -> None:
    root.mkdir()
    names = ("train.src", "train.tgt", "test.src", "test.ref", "hyp.out")
    for name, text in zip(names, texts, strict=True):
        path = root / name
        path.write_bytes(change(text).encode("utf-8"))


def put(path: Path, text: str) -> Path:
    path.write_bytes(text.encode("utf-8"))
    return path


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build(capsys: Capsys, path: Path, *extra: object, target: bool = True) -> tuple[int, str, str]:
    args: list[object] = ["index", "build", "--train-src", SRC, "--out", path]
    args += ["--train-tgt", TGT] if target else []
    return run(capsys, *args, *extra)


OPTIONS = [
    (("--metrics", "chrf++"), config(metrics=("chrf++",))),
    (("--metrics", ""), config(metrics=())),
    (("--ngram-orders", "2,3"), config(ngram_orders=(2, 3))),
    (("--normalize", ""), config()),
    (("--normalize", "lower,punct"), config(lowercase=True, normalize_punctuation=True)),
    (("--bins", "0.5,0.9"), config(far_threshold=0.5, near_threshold=0.9)),
    (("--leak-thresholds", "0.5,0.9"), config(leak_thresholds=(0.5, 0.9))),
    (("--clean-threshold", "0.5"), config(clean_threshold=0.5)),
    (("--bleu-tokenize", "char"), config(bleu_tokenize="char")),
]

BAD_VALUES = [
    ("--metrics", "nope"),
    ("--metrics", "bleu,bleu"),
    ("--ngram-orders", "3,3"),
    ("--ngram-orders", "0"),
    ("--normalize", "unknown"),
    ("--normalize", "lower,lower"),
    ("--bins", "0.3"),
    ("--bins", "0.9,0.5"),
    ("--leak-thresholds", "0.9,0.5"),
    ("--leak-thresholds", "1.5"),
    ("--clean-threshold", "0"),
    ("--bootstrap", "-1"),
    ("--bleu-tokenize", "bogus"),
]


class TestCommandLine:
    def test_usage_version_and_doctor(self, capsys: Capsys) -> None:
        assert run(capsys, "--version") == (0, f"tame-mt {__version__}\n", "")
        refused(capsys, "score")
        refused(capsys, "audit", *audit_cmd("--hyp", HYP))
        refused(capsys, *fresh("--boot", "0"))
        refused(capsys, "score", "--train-src", SRC, "--test-src", TEST, "--hyp", HYP)
        refused(capsys, "audit", "--train-src", SRC, "--train-tgt", TGT, "--ref", REF)
        status, out, err = run(capsys, "doctor")
        assert (status, err) == (0, "")
        assert all(re.fullmatch(r"[^:]+: .+", line) for line in out.splitlines())
        for word in ("tame", "python", "sacrebleu", "numpy", "unicode", "platform"):
            assert re.search(rf"(?i){word}[^:]*: .+", out), word
        assert "engine: ok" in out

    def test_score_outputs_defaults_and_threads(self, tmp_path: Path, capsys: Capsys) -> None:
        found, report = expected(config())
        json_path, tm_path = tmp_path / "a" / "r.json", tmp_path / "a" / "tm.txt"
        out = go(capsys, *fresh(*BOOT, "--json-out", json_path, "--tm-out", tm_path))
        assert out == render(report)
        raw = json_path.read_bytes()
        assert (raw.endswith(b"}\n"), b"\r" in raw) == (True, False)
        assert read_json(json_path) == json.loads(to_json(report))
        assert tm_path.read_bytes() == ("\n".join(found.tm or ()) + "\n").encode()
        assert go(capsys, *fresh(*BOOT, "--quiet")) == ""
        _, defaults = expected(Config())
        path = tmp_path / "default.json"
        assert go(capsys, *fresh("--json-out", path)) == render(defaults)
        blobs = []
        for threads in (1, 4):
            path = tmp_path / f"t{threads}.json"
            go(capsys, *fresh(*BOOT, "--threads", str(threads), "--json-out", path))
            blobs.append(path.read_bytes())
        assert blobs[0] == blobs[1]

    @pytest.mark.parametrize(("extra", "want"), OPTIONS)
    def test_options(self, tmp_path: Path, capsys: Capsys, extra: Any, want: Config) -> None:
        path = tmp_path / "option.json"
        go(capsys, *fresh(*BOOT, "--json-out", path, *extra))
        _, report = expected(want)
        assert read_json(path) == json.loads(to_json(report))

    @pytest.mark.parametrize("samples", [0, 20])
    def test_bootstrap(self, tmp_path: Path, capsys: Capsys, samples: int) -> None:
        alt = put(tmp_path / "alt.out", "uno\ndos\ntres\ncuatro\n")
        _, report = expected(Config(samples=samples), systems={"hyp.out": HYP, "alt.out": alt})
        path = tmp_path / "boot.json"
        args = fresh("--hyp", f"alt.out={alt}", "--bootstrap", str(samples), "--json-out", path)
        go(capsys, *args)
        data = read_json(path)
        assert data == json.loads(to_json(report))
        first = data["systems"][0]["corpus"]["scores"]["bleu"]
        assert (first["low"] is None, first["high"] is None) == (not samples, not samples)
        assert len(data["comparisons"]) == (2 if samples else 0)

    def test_index(self, tmp_path: Path, capsys: Capsys) -> None:
        full, bare = tmp_path / "full.tameidx", tmp_path / "bare.tameidx"
        options = ("--threads", "1", "--ngram-orders", "2,3", "--normalize", "lower,punct")
        status, out, err = build(capsys, full, *options)
        assert (status, out.count("\n"), str(full) in out) == (0, 1, True)
        assert re.search(r"\b4\b", out)
        assert "training" in err.lower()
        assert build(capsys, bare, *options, target=False)[0] == 0
        built = Index.open(bare)
        assert (built.has_target, built.rows, built.config.ngram_orders) == (False, 4, (2, 3))
        info_text = go(capsys, "index", "info", full)
        minimal = go(capsys, "index", "info", bare)
        go(capsys, *from_index(full, *BOOT, "--json-out", tmp_path / "index.json"))
        assert read_json(tmp_path / "index.json")["config"]["ngram_orders"] == [2, 3]

        def fields(text: str) -> dict[str, str]:
            pairs = (line.split(": ", 1) for line in text.splitlines())
            return {name.lower(): value.strip() for name, value in pairs}

        assert all(re.fullmatch(r"[^:]+: .+", line) for line in info_text.splitlines())
        info, minimal_info = fields(info_text), fields(minimal)
        rows = next(value for name, value in info.items() if "row" in name)
        orders = next(value for name, value in info.items() if "order" in name)
        size = next(value for name, value in info.items() if "size" in name)
        lowered = info_text.lower()
        assert ("4" in rows, "2" in orders, "3" in orders) == (True, True, True)
        assert re.search(r"\d", size) is not None
        assert ("lower" in lowered, "punct" in lowered) == (True, True)
        target = next(name for name in info if "target" in name)
        assert info[target] != minimal_info[target]
        assert go(capsys, "index", "verify", full) == f"OK: {full}\n"
        data = bytearray(full.read_bytes())
        data[-1] ^= 1
        full.write_bytes(data)
        failed(capsys, "index", "verify", full)
        assert go(capsys, "index", "info", full) == info_text
        train = put(tmp_path / "input.src", "alpha\nbeta\n")
        before = train.read_bytes()
        refused(capsys, "index", "build", "--train-src", train, "--out", train)
        assert train.read_bytes() == before

    def test_saved_runs_and_targets(self, tmp_path: Path, capsys: Capsys) -> None:
        index, cache = tmp_path / "toy.tameidx", tmp_path / "toy.tamecache"
        assert build(capsys, index)[0] == 0
        go(capsys, *audit_cmd(*BOOT, "--leak-thresholds", "0.5", "--cache-out", cache))
        inherited = ["--leak-thresholds", "0.5", *BOOT]
        runs = [fresh(*inherited), from_index(index, *inherited), from_cache(cache, *BOOT)]
        blobs = []
        for args in runs:
            path = tmp_path / f"run{len(blobs)}.json"
            go(capsys, *args, "--json-out", path)
            blobs.append(path.read_bytes())
        assert blobs[0] == blobs[1] == blobs[2]
        cached = read_cache(cache)
        systems = {"hyp.out": read_lines(HYP)}
        refs = [read_lines(REF)]
        want = replace(cached.config, leak_thresholds=(0.75, 0.9), samples=10)
        path = tmp_path / "override.json"
        args = from_cache(cache, "--leak-thresholds", "0.75,0.9", "--bootstrap", "10")
        go(capsys, *args, "--json-out", path)
        assert read_json(path) == json.loads(to_json(api_score(cached, refs, systems, config=want)))
        segments = tmp_path / "segments.jsonl"
        go(capsys, *audit_cmd(*BOOT, "--cache-out", cache, "--segments-out", segments))
        cache2, segments2 = tmp_path / "again.tamecache", tmp_path / "again.jsonl"
        args = from_cache(cache, *BOOT, "--cache-out", cache2, "--segments-out", segments2)
        go(capsys, *args, "--json-out", tmp_path / "again.json")
        assert cache2.read_bytes() == cache.read_bytes()
        assert segments2.read_bytes() == segments.read_bytes()
        failed(capsys, *from_index(index, "--ngram-orders", "2,3"))
        failed(capsys, *from_cache(cache, "--normalize", "lower"))
        refused(capsys, *from_cache(cache, "--test-src", TEST))
        bare = ["score", "--train-src", SRC, "--test-src", TEST, *REF_HYP]
        assert "target" in refused(capsys, *bare).lower()
        untargeted = tmp_path / "bare.tameidx"
        assert build(capsys, untargeted, target=False)[0] == 0
        assert "target" in refused(capsys, *from_index(untargeted)).lower()
        go(capsys, *audit_cmd(*BOOT, "--cache-out", tmp_path / "source", target=None))
        assert "target" in refused(capsys, *from_cache(tmp_path / "source")).lower()
        tm_path = tmp_path / "tm.txt"
        assert "target" in refused(capsys, *audit_cmd("--tm-out", tm_path, target=None)).lower()
        for refs in ((), (REF,)):
            _, report = expected(config(), target=None, refs=refs, systems={})
            path = tmp_path / "audit.json"
            out = go(capsys, *audit_cmd(*BOOT, "--json-out", path, target=None, refs=refs))
            assert out == render(report)
            data = read_json(path)
            assert (data["data"]["train_target_hash"], data["tm"]) == (None, None)
            assert (data["exposure"]["target"], data["exposure"]["pair"]) == (None, None)
        report = expected(config(), systems={})[1]
        assert go(capsys, *audit_cmd(*BOOT, "--json-out", path)) == render(report)

    def test_hypotheses_and_imported_scores(self, tmp_path: Path, capsys: Capsys) -> None:
        directory = tmp_path / "a=b"
        directory.mkdir()
        copy = directory / "system.out"
        copy.write_bytes(HYP.read_bytes())
        base = ["score", "--train-src", SRC, "--train-tgt", TGT, "--test-src", TEST, "--ref", REF]
        cases = ((str(HYP), "hyp.out"), (f"baseline={HYP}", "baseline"), (str(copy), "system.out"))
        for spec, name in cases:
            path = tmp_path / f"{name}.json"
            go(capsys, *base, "--hyp", spec, *BOOT, "--json-out", path)
            assert read_json(path) == json.loads(
                to_json(expected(config(), systems={name: HYP})[1])
            )
        alt = put(tmp_path / "alt.out", "\n".join(read_lines(HYP)) + "\n")
        refused(capsys, *base, "--hyp", HYP, "--hyp", f"hyp.out={alt}")
        refused(capsys, *base, "--hyp", f"={alt}")
        refused(capsys, *base, "--hyp", "empty=")
        comet = put(tmp_path / "comet.txt", "1\n2\n3\n4\n")
        tm_scores = put(tmp_path / "tm.txt", "0.5\n0.5\n0.5\n0.5\n")
        scores = {"comet": {"hyp.out": [1.0, 2.0, 3.0, 4.0], "TM": [0.5] * 4}}
        _, report = expected(config(), scores=scores)
        path = tmp_path / "scores.json"
        args = ["--scores", f"comet:hyp.out={comet}", "--scores", f"comet:TM={tm_scores}"]
        go(capsys, *fresh(*BOOT, *args, "--json-out", path))
        data = read_json(path)
        assert data == json.loads(to_json(report))
        corpus = data["systems"][0]["corpus"]
        assert corpus["tm_gain"]["comet"]["value"] == 2.0
        assert data["tm"]["corpus"]["scores"]["comet"]["value"] == 0.5
        short = put(tmp_path / "short.txt", "1\n2\n")
        bad = put(tmp_path / "bad.txt", "1\nnope\n")
        specs = [f":hyp.out={comet}", f"comet:={comet}", "comet:hyp.out=", "comet"]
        for spec in specs:
            refused(capsys, *fresh(*BOOT, "--scores", spec))
        twice = ["--scores", f"comet:hyp.out={comet}", "--scores", f"comet:hyp.out={comet}"]
        refused(capsys, *fresh(*BOOT, *twice))
        for spec in (f"comet:unknown={comet}", f"comet:hyp.out={short}", f"comet:hyp.out={bad}"):
            failed(capsys, *fresh(*BOOT, "--scores", spec))

    def test_text_formats(self, tmp_path: Path, capsys: Capsys) -> None:
        texts = ("alpha\n\ngamma delta\n", "uno\ndos\ntres\n", "alpha\n\n", "alfa\n\n", "alfa\n\n")
        variants = {"lf": str, "crlf": lambda t: t.replace("\n", "\r\n"), "bom": lambda t: "﻿" + t}
        blobs, tm_blobs = [], []
        for name, change in variants.items():
            root = tmp_path / name
            write_tree(root, texts, change)
            path, tm_path = root / "report.json", root / "tm.txt"
            go(capsys, *tree_args(root, *BOOT, "--json-out", path, "--tm-out", tm_path))
            blobs.append(path.read_bytes())
            tm_blobs.append(tm_path.read_bytes())
        assert len(set(blobs)) == 1
        assert tm_blobs[0] == b"uno\n\n"
        data = read_json(tmp_path / "lf" / "report.json")
        assert (data["data"]["train_rows"], data["data"]["test_segments"]) == (3, 2)
        assert data["exposure"]["source"]["undefined"] == 1
        root = tmp_path / "cr"
        write_tree(root, ("alpha\rbeta\n", "uno\n", "alpha beta\n", "uno\n", "uno\n"))
        path = root / "report.json"
        go(capsys, *tree_args(root, *BOOT, "--json-out", path))
        data = read_json(path)
        assert (data["data"]["train_rows"], data["exposure"]["source"]["exact"]) == (1, 1.0)
        root = tmp_path / "gz"
        root.mkdir()
        for source in (SRC, TGT, TEST, REF, HYP):
            target = root / f"{source.name}.gz"
            target.write_bytes(gzip.compress(source.read_bytes(), mtime=0))
        gz = ["score", "--train-src", root / "train.src.gz"]
        gz += ["--train-tgt", root / "train.tgt.gz", "--test-src", root / "test.src.gz"]
        gz += ["--ref", root / "test.ref.gz", "--hyp", f"same={root / 'hyp.out.gz'}"]
        gz += [*BOOT, "--json-out", root / "gz.json"]
        go(capsys, *gz)
        plain = tmp_path / "plain.json"
        args = ["score", "--train-src", SRC, "--train-tgt", TGT, "--test-src", TEST]
        args += ["--ref", REF, "--hyp", f"same={HYP}", *BOOT, "--json-out", plain]
        go(capsys, *args)
        assert (root / "gz.json").read_bytes() == plain.read_bytes()
        second = put(tmp_path / "second.ref", "otra\ncosa\nmas\nlinea\n")
        _, report = expected(config(), refs=(REF, second))
        path = tmp_path / "refs.json"
        go(capsys, *fresh("--ref", second, *BOOT, "--json-out", path))
        assert read_json(path) == json.loads(to_json(report))
        source = "the quick brown fox jumps over the lazy dog"
        reference = "el rápido zorro marrón salta sobre el perro perezoso"
        root = tmp_path / "pair"
        write_tree(
            root,
            (
                f"{source}\ndifferent source\n{source}\n",
                f"weather\n{reference}\n{reference}\n",
                source + "\n",
                reference + "\n",
                reference + "\n",
            ),
        )
        cache = root / "pair.tamecache"
        args = ["audit", "--train-src", root / "train.src", "--train-tgt", root / "train.tgt"]
        args += ["--test-src", root / "test.src", "--ref", root / "test.ref", *BOOT]
        go(capsys, *args, "--cache-out", cache)
        found = read_cache(cache).segments[0]
        assert (found.source.row, found.source.exact) == (0, True)
        assert (found.target.row, found.target.exact) == (1, True)
        assert (found.pair.score, found.pair.row, found.pair.reference) == (1.0, 2, 0)
        marker = "SECRETTRAININGTEXT"
        root = tmp_path / "private"
        tree = ("alpha beta gamma\n", f"{marker} one two three\n", "alpha beta gamma\n")
        write_tree(root, (*tree, "un ref\n", "un ref\n"))
        report, segments = root / "report.json", root / "segments.jsonl"
        tm_path, cache = root / "tm.txt", root / "run.tamecache"
        extra = ("--json-out", report, "--segments-out", segments, "--tm-out", tm_path)
        go(capsys, *tree_args(root, *BOOT, *extra, "--cache-out", cache))
        assert marker.encode() not in report.read_bytes()
        assert marker.encode() not in segments.read_bytes()
        assert marker.encode() in tm_path.read_bytes()
        assert marker.encode() in cache.read_bytes()

    def test_output_and_option_errors(self, tmp_path: Path, capsys: Capsys) -> None:
        same = put(tmp_path / "same.json", "keep")
        refused(capsys, *fresh("--json-out", same, "--tm-out", same))
        assert same.read_bytes() == b"keep"
        target = tmp_path / "report.json"
        resolved = tmp_path / "sub" / ".." / "report.json"
        refused(capsys, *fresh("--json-out", resolved, "--tm-out", target))
        assert not target.exists()
        source = put(tmp_path / "input.src", "\n".join(read_lines(SRC)) + "\n")
        before = source.read_bytes()
        args = ["score", "--train-src", source, "--train-tgt", TGT, "--test-src", TEST]
        refused(capsys, *args, *REF_HYP, "--json-out", source)
        assert source.read_bytes() == before
        alternative = put(tmp_path / "alt.out", "\n".join(read_lines(HYP)) + "\n")
        before = alternative.read_bytes()
        refused(capsys, *fresh("--segments-out", alternative, "--hyp", alternative))
        assert alternative.read_bytes() == before
        written = {path.name for path in tmp_path.rglob("*") if path.is_file()}
        assert written == {"same.json", "input.src", "alt.out"}
        ghost = tmp_path / "ghost.index"
        cases = [
            (["score", "--test-src", TEST], ("--train-src", "--index", "--cache")),
            (["score", "--train-src", SRC, "--index", ghost], ("--train-src", "--index")),
            (["score", "--index", ghost, "--train-tgt", TGT], ("--train-tgt", "--train-src")),
        ]
        for case, names in cases:
            err = refused(capsys, *case, "--test-src", TEST, *REF_HYP)
            for name in names:
                assert name in err
        short = put(tmp_path / "short.txt", "one line\n")
        guard = put(tmp_path / "guard.json", "keep")
        failed(capsys, *fresh("--ref", short))
        failed(capsys, *fresh(*BOOT, "--hyp", short, "--json-out", guard))
        assert guard.read_bytes() == b"keep"
        single = put(tmp_path / "scores.txt", "1\n")
        failed(capsys, *fresh("--scores", f"comet:hyp.out={single}"))
        missing = tmp_path / "nowhere.src"
        args = ["score", "--train-src", missing, "--train-tgt", TGT, "--test-src", TEST]
        for err in (failed(capsys, *args, *REF_HYP), failed(capsys, "index", "info", missing)):
            assert f"error: {missing}: " in err
            assert "Errno" not in err
            assert "os error" not in err
        for suffix, data in (("txt", b"\xff\n"), ("gz", b"not gzip")):
            bad = tmp_path / f"bad.{suffix}"
            bad.write_bytes(data)
            args = ["score", "--train-src", bad, "--train-tgt", TGT, "--test-src", TEST]
            assert bad.name in failed(capsys, *args, *REF_HYP)
            assert bad.read_bytes() == data

    @pytest.mark.parametrize(("option", "value"), BAD_VALUES)
    def test_invalid_option_values(self, capsys: Capsys, option: str, value: str) -> None:
        refused(capsys, *fresh(*BOOT, option, value))

    def test_subprocess(self) -> None:
        result = self.invoke("--version")
        expected = (0, f"tame-mt {__version__}\n", "")
        assert (result.returncode, result.stdout, result.stderr) == expected
        missing = Path("does-not-exist.src")
        args = ["score", "--train-src", missing, "--train-tgt", TGT, "--test-src", TEST]
        result = self.invoke(*args, *REF_HYP)
        assert (result.returncode, result.stdout) == (2, "")
        assert ERROR.fullmatch(result.stderr)

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes only")
    def test_closed_pipe(self) -> None:
        reader, writer = os.pipe()
        os.close(reader)
        try:
            result = subprocess.run(
                [sys.executable, "-c", SCRIPT, *map(str, fresh(*BOOT))],
                stdout=writer,
                stderr=subprocess.PIPE,
                env=os.environ | {"PYTHONPATH": str(PYTHON)},
            )
        finally:
            os.close(writer)
        assert (result.returncode, result.stderr) == (0, b"")

    def test_no_command_prints_help(self, capsys: Capsys) -> None:
        assert "index" in go(capsys)

    def test_small_files_are_read_before_the_index_is_built(
        self, capsys: Capsys, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def build(*_args: object, **_options: object) -> None:
            raise AssertionError("the index was built first")

        monkeypatch.setattr(Index, "build", build)
        for option in ("--ref", "--hyp"):
            assert "missing.txt" in failed(capsys, *fresh(option, "missing.txt"))
        assert "missing.txt" in failed(capsys, *fresh("--scores", "comet:hyp.out=missing.txt"))

    @staticmethod
    def invoke(*args: object) -> subprocess.CompletedProcess[str]:
        parts = (str(PYTHON), os.environ.get("PYTHONPATH"))
        env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, parts))}
        command = [sys.executable, "-c", SCRIPT, *map(str, args)]
        return subprocess.run(command, capture_output=True, encoding="utf-8", env=env)
