"""Measure reading, indexing, auditing, caching and scoring with the package itself."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from tame_mt import Index, __version__, audit, read_lines, score
from tame_mt.artifact import read_cache, write_segments

SEED = 12345
VOCAB = 50_000
CONSONANTS = "bcdfgklmnprstvz"
VOWELS = "aeiou"
AUDITED = {"audit", "open_audit", "cache_write", "cache_read", "score", "score_boot"}
STAGES = ("read", "build", "audit", "save", "open", "open_audit", "verify")
STAGES += ("cache_write", "cache_read", "score", "score_boot")
LABELS = {"read": "read files", "open_audit": "open + audit", "score": "score (no bootstrap)"}
LABELS["score_boot"] = "score (bootstrap)"


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-src", "train-tgt", "test-src", "ref", "json-out"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--synthetic", type=int)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--child", choices=STAGES, help=argparse.SUPPRESS)
    parser.add_argument("--work-dir", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return args
    if args.synthetic is not None:
        if args.synthetic < 1 or any((args.train_src, args.train_tgt, args.test_src, args.ref)):
            parser.error("--synthetic needs a positive row count and no input files")
    elif not (args.train_src and args.test_src and args.ref):
        parser.error("give --train-src, --test-src and --ref, or --synthetic ROWS")
    if args.repeat < 1 or (args.threads is not None and args.threads < 1):
        parser.error("--repeat and --threads must be at least 1")
    if args.synthetic is None:
        for path in (args.train_src, args.test_src, args.ref, args.train_tgt):
            if path and not Path(path).is_file():
                parser.error(f"no such file: {path}")
    return args


def _timed(action, repeat):
    durations = []
    value = None
    for _ in range(repeat):
        started = time.perf_counter()
        value = action()
        durations.append(time.perf_counter() - started)
    return durations, value


def _stage(args: argparse.Namespace) -> dict[str, object]:
    stage, repeat = args.child, args.repeat
    if stage == "read":
        paths = [p for p in (args.train_src, args.train_tgt, args.test_src, args.ref) if p]
        durations, loaded = _timed(lambda: [read_lines(p) for p in paths], repeat)
        items = list(zip(paths, loaded, strict=True))
        files = [{"path": p, "rows": len(v), "bytes": os.path.getsize(p)} for p, v in items]
        return {"durations": durations, "files": files}
    target = read_lines(args.train_tgt) if args.train_tgt else None
    train = read_lines(args.train_src)
    index = None if stage == "build" else Index.build(train, target, threads=args.threads)
    result = None
    if stage in AUDITED:
        test, refs = read_lines(args.test_src), [read_lines(args.ref)]
        result = audit(index, test, refs, threads=args.threads)
    index_path, cache_path = Path(args.work_dir, "index.tameidx"), Path(args.work_dir, "cache")
    if stage in {"open", "open_audit", "verify"}:
        index.save(index_path)
    if stage == "cache_read":
        write_segments(cache_path, result, __version__, include_tm=True)
    config = replace(result.config, samples=0) if stage == "score" else None
    actions = {
        "build": lambda: Index.build(train, target, threads=args.threads),
        "audit": lambda: audit(index, test, refs, threads=args.threads),
        "save": lambda: index.save(index_path),
        "open": lambda: Index.open(index_path),
        "open_audit": lambda: audit(Index.open(index_path), test, refs, threads=args.threads),
        "cache_write": lambda: write_segments(cache_path, result, __version__, include_tm=True),
        "cache_read": lambda: read_cache(cache_path),
        "score": lambda: score(result, refs, {"system": refs[0]}, config=config),
        "score_boot": lambda: score(result, refs, {"system": refs[0]}, config=result.config),
    }
    action = Index.open(index_path).verify if stage == "verify" else actions[stage]
    durations, value = _timed(action, repeat)
    if stage == "audit":
        text = json.dumps(asdict(value), sort_keys=True, ensure_ascii=False).encode()
        return {"durations": durations, "audit_hash": hashlib.sha256(text).hexdigest()}
    if stage == "save":
        return {"durations": durations, "index_bytes": index_path.stat().st_size}
    return {"durations": durations}


def _generate(rows: int, directory: Path) -> None:
    def word(index: int) -> str:
        letters = []
        while True:
            letters.append(CONSONANTS[index % len(CONSONANTS)])
            letters.append(VOWELS[(index // len(CONSONANTS)) % len(VOWELS)])
            index //= len(CONSONANTS) * len(VOWELS)
            if index == 0:
                return "".join(letters)

    def row(pool, chance):
        count = rng.randint(4, 28)
        words = rng.choices(range(VOCAB), cum_weights=cumulative, k=count)
        entry = (words, [rng.random() < 0.12 for _ in range(count)], rng.random() < 0.6)
        if pool and rng.random() < chance:
            words, commas, capital = pool[rng.randrange(len(pool))]
            entry = (list(words), list(commas), capital)
            if rng.random() < 0.5 and len(words) > 2:
                index = rng.randrange(len(words))
                entry[0][index] = rng.choices(range(VOCAB), cum_weights=cumulative)[0]
        return entry

    def render(entry, translate=False):
        words, commas, capital = entry
        parts = []
        for position, index in enumerate(words):
            text = word((index * 7919 + 104729) % VOCAB if translate else index)
            text = text[0].upper() + text[1:] if position == 0 and capital else text
            text += "." if position == len(words) - 1 else "," if commas[position] else ""
            parts.append(text)
        return " ".join(parts)

    rng = random.Random(SEED)
    cumulative = list(itertools.accumulate(1.0 / (rank + 1) ** 1.07 for rank in range(VOCAB)))
    train = []
    for _ in range(rows):
        train.append(row(train, 0.12))
    test = [row(train, 0.4) for _ in range(max(1, rows // 10))]
    files = {
        "train.src": [render(entry) for entry in train],
        "train.tgt": [render(entry, True) for entry in train],
        "test.src": [render(entry) for entry in test],
        "test.ref": [render(entry, True) for entry in test],
    }
    for name, lines in files.items():
        (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _report(args: argparse.Namespace, results: dict[str, dict]) -> dict[str, object]:
    for result in results.values():
        d = result.pop("durations")
        result.update(median_s=statistics.median(d), min_s=min(d), seconds=d)
    return {
        "tame_version": __version__,
        "machine": f"{platform.platform()} | {platform.processor() or platform.machine()}",
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "sacrebleu": version("sacrebleu"),
        "data": results["read"]["files"],
        "index_bytes": results["save"]["index_bytes"],
        "audit_hash": results["audit"]["audit_hash"],
        "repeat": args.repeat,
        "threads": args.threads,
        "stages": results,
    }


def _print_report(report: dict) -> None:
    def size(value):
        return "n/a" if value is None else f"{value / (1024 * 1024):.1f} MiB"

    data = ", ".join(
        f"{Path(item['path']).name} {item['rows']} rows ({size(item['bytes'])})"
        for item in report["data"]
    )
    threads = "all" if report["threads"] is None else report["threads"]
    print(f"tame-mt {report['tame_version']} benchmark")
    print(f"machine: {report['machine']} | {report['cpu_count']} CPUs")
    py, np, sb = report["python"], report["numpy"], report["sacrebleu"]
    print(f"versions: Python {py}, numpy {np}, sacrebleu {sb}")
    print(f"data: {data}")
    print(f"index: {size(report['index_bytes'])} | repeat: {report['repeat']} | threads: {threads}")
    print(f"audit hash: {report['audit_hash']}")
    print()
    print(f"{'stage':<24}{'median s':>10}{'min s':>10}{'peak RSS':>12}")
    for key in STAGES:
        name = LABELS.get(key, key.replace("_", " "))
        stage = report["stages"][key]
        peak = size(stage["peak_rss_bytes"])
        print(f"{name:<24}{stage['median_s']:>10.4f}{stage['min_s']:>10.4f}{peak:>12}")


def main() -> None:
    args = _parse()
    if args.child:
        result = _stage(args)
        if sys.platform == "win32":
            result["peak_rss_bytes"] = None
        else:
            import resource

            # ru_maxrss is bytes on macOS and KiB on the other POSIX systems.
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result["peak_rss_bytes"] = peak * (1 if sys.platform == "darwin" else 1024)
        print(json.dumps(result))
        return
    with tempfile.TemporaryDirectory(prefix="tame-bench-") as work:
        args.work_dir = work
        if args.synthetic is not None:
            data = Path(work, "data")
            data.mkdir()
            _generate(args.synthetic, data)
            args.train_src, args.train_tgt = str(data / "train.src"), str(data / "train.tgt")
            args.test_src, args.ref = str(data / "test.src"), str(data / "test.ref")
        results = {}
        for key in STAGES:
            command = [sys.executable, __file__, "--child", key]
            command += ["--repeat", str(args.repeat), "--work-dir", work]
            command += ["--train-src", args.train_src, "--test-src", args.test_src]
            command += ["--ref", args.ref]
            command += ["--train-tgt", args.train_tgt] if args.train_tgt else []
            command += ["--threads", str(args.threads)] if args.threads is not None else []
            results[key] = json.loads(subprocess.check_output(command, text=True))
        report = _report(args, results)
        _print_report(report)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
