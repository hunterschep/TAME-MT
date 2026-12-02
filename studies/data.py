"""Load OPUS-100 pairs, drop test segments seen in training, and plant leaks."""

from __future__ import annotations

import hashlib
import json
import tarfile
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
URL = "https://object.pouta.csc.fi/OPUS-100/v1.0/opus-100-corpus-{pair}-v1.0.tar.gz"
# The first language of a pair is the source.
HASHES = {
    "de-en": "aca2cb2f71268700c5734c7b177fbc91dcadc1ac59844000a85d9d10d0bb19c0",
    "ar-en": "efc55eaab636e5c469b1ab3e2543bcfdc57f375ee6d57f248cfcfa589b46594b",
    "en-hi": "f6efc00fd95972b9b13157167356152766d962db07b6e73e6cc87479083c3b90",
    "en-tr": "0d4a941721721c94e99013052491894062d7782efb94a6593a91fd1f0f06cba0",
}
TRAIN_ROWS = 200_000
CASES = ("pair", "embedded", "source_only", "target_only", "none")
PROBS = (0.20, 0.05, 0.10, 0.10, 0.55)
LEAKS = ("pair", "embedded")
RATES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)


def normalize(text: str) -> str:
    """NFKC and one space per whitespace run. The package does not expose its own function."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


@dataclass
class Pair:
    train_src: list[str]
    train_tgt: list[str]
    test_src: list[str]
    test_ref: list[str]
    dropped: int


@dataclass
class Planted:
    train_src: list[str]
    train_tgt: list[str]
    cases: np.ndarray
    rates: np.ndarray


def _fetch(pair: str) -> Path:
    path = DATA / f"opus-100-corpus-{pair}-v1.0.tar.gz"
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(pair=pair), path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[pair]:
        raise ValueError(f"{path} does not match the stored SHA-256 hash")
    return path


def _lines(tar: tarfile.TarFile, pair: str, split: str, lang: str) -> list[str]:
    name = f"opus-100-corpus/v1.0/supervised/{pair}/opus.{pair}-{split}.{lang}"
    member = tar.extractfile(name)
    if member is None:
        raise ValueError(f"{name} is missing")
    lines = member.read().decode("utf-8").split("\n")
    return lines[:-1] if lines[-1] == "" else lines


def load(pair: str) -> Pair:
    """Read the first 200,000 training rows and the test split. Nothing is written to disk."""
    source, target = pair.split("-")
    with tarfile.open(_fetch(pair)) as tar:
        train_src = _lines(tar, pair, "train", source)[:TRAIN_ROWS]
        train_tgt = _lines(tar, pair, "train", target)[:TRAIN_ROWS]
        test_src = _lines(tar, pair, "test", source)
        test_ref = _lines(tar, pair, "test", target)
    if len(train_src) != len(train_tgt) or len(test_src) != len(test_ref):
        raise ValueError(f"{pair} has unequal source and target lengths")
    seen = {normalize(line) for line in train_src} | {normalize(line) for line in train_tgt}
    keep = [
        i
        for i, (s, r) in enumerate(zip(test_src, test_ref, strict=True))
        if normalize(s) not in seen and normalize(r) not in seen
    ]
    return Pair(
        train_src,
        train_tgt,
        [test_src[i] for i in keep],
        [test_ref[i] for i in keep],
        len(test_src) - len(keep),
    )


def _edit(text: str, rate: float, vocab: list[str], rng: np.random.Generator) -> str:
    """Visit each word. With probability `rate`, delete it, replace it, or swap it with the next."""
    words, out, i = text.split(), [], 0
    while i < len(words):
        if rng.random() >= rate:
            out.append(words[i])
            i += 1
            continue
        op = rng.integers(3)
        if op == 0:
            i += 1
        elif op == 1:
            out.append(vocab[rng.integers(len(vocab))])
            i += 1
        elif i + 1 < len(words):
            out += [words[i + 1], words[i]]
            i += 2
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


def plant(pair: str, data: Pair, seed: int) -> Planted:
    """Add leaks and one-sided copies to the training data and write the labels to disk."""
    rng = np.random.default_rng(seed)
    n = len(data.test_src)
    cases = rng.choice(CASES, size=n, p=PROBS)
    rates = rng.choice(RATES, size=n)
    vocab_src = [w for line in data.train_src for w in line.split()]
    vocab_tgt = [w for line in data.train_tgt for w in line.split()]
    train_src, train_tgt = list(data.train_src), list(data.train_tgt)
    rows = len(data.train_src)
    embed = iter(rng.choice(rows, size=int((cases == "embedded").sum()), replace=False))
    added: list[tuple[str, str]] = []
    records = []
    for i, (case, rate) in enumerate(zip(cases, rates, strict=True)):
        src, ref = data.test_src[i], data.test_ref[i]
        record: dict[str, object] = {
            "i": i,
            "case": str(case),
            "leak": str(case) in LEAKS,
            "rate": float(rate),
        }
        if case == "pair":
            added.append((_edit(src, rate, vocab_src, rng), _edit(ref, rate, vocab_tgt, rng)))
        elif case == "embedded":
            row = int(next(embed))
            train_src[row] += " " + src
            train_tgt[row] += " " + ref
            record["row"] = row
        elif case == "source_only":
            added.append((_edit(src, rate, vocab_src, rng), data.train_tgt[rng.integers(rows)]))
        elif case == "target_only":
            added.append((data.train_src[rng.integers(rows)], _edit(ref, rate, vocab_tgt, rng)))
        if case in ("pair", "source_only", "target_only"):
            record["added"] = added[-1]
        records.append(record)
    train_src += [s for s, _ in added]
    train_tgt += [t for _, t in added]
    order = rng.permutation(len(train_src))
    out = DATA / "runs"
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{pair}-seed{seed}.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(item, ensure_ascii=False) + "\n" for item in records)
    return Planted([train_src[i] for i in order], [train_tgt[i] for i in order], cases, rates)
