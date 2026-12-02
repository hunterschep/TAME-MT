"""Run Study A as written in PROTOCOL.md. Writes studies/results/ and studies/RESULTS.md."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from data import CASES, HASHES, LEAKS, RATES, Pair, Planted, load, plant
from methods import GRADED, METHODS, score_all

HERE = Path(__file__).parent
SEEDS = (0, 1, 2)
THRESHOLDS = (0.7, 0.85, 0.95)
BINS = ("short", "middle", "long")
Cells = dict[str, list[int]]


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores, kind="stable")
    ranked, hits = scores[order], labels[order]
    last = np.r_[ranked[1:] != ranked[:-1], True]
    tp = np.cumsum(hits)[last]
    precision, recall = tp / (np.flatnonzero(last) + 1), tp / hits.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def bootstrap(scores: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> list[float]:
    draws = rng.integers(0, len(scores), size=(1000, len(scores)))
    values = [average_precision(scores[d], labels[d]) for d in draws]
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def thresholds(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidate thresholds from high to low, with the true and total flags at each."""
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    last = np.r_[ranked[1:] != ranked[:-1], True]
    return ranked[last], np.cumsum(labels[order])[last], np.flatnonzero(last) + 1


def tuned_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """The threshold with the best F1. Ties go to the higher threshold."""
    values, tp, flagged = thresholds(scores, labels)
    return float(values[np.argmax(2 * tp / (flagged + labels.sum()))])


def recall_threshold(scores: np.ndarray, labels: np.ndarray, target: float = 0.9) -> float:
    """The highest threshold that reaches the target recall."""
    values, tp, _ = thresholds(scores, labels)
    return float(values[np.argmax(tp / labels.sum() >= target)])


def cell(scores: np.ndarray, mask: np.ndarray, t: float) -> list[int]:
    return [int((scores[mask] >= t).sum()), int(mask.sum())]


def evaluate(pair: str, seed: int, data: Pair, planted: Planted, scores: dict[str, np.ndarray]):
    cases, rates = planted.cases, planted.rates
    n = len(cases)
    labels = np.isin(cases, LEAKS)
    tune = np.arange(n) % 2 == 0
    report = ~tune
    lengths = np.array([len(s) for s in data.test_src])
    size = np.searchsorted(np.quantile(lengths, [1 / 3, 2 / 3]), lengths)
    rng = np.random.default_rng([seed, 1])
    run: dict[str, Any] = {
        "pair": pair,
        "seed": seed,
        "kept": n,
        "dropped": data.dropped,
        "auprc": {},
        "flags": {},
        "edit": {},
        "length": {},
        "tuned": {},
        "h2": {},
    }
    for m in METHODS:
        s = scores[m]
        run["auprc"][m] = [
            average_precision(s[report], labels[report]),
            *bootstrap(s[report], labels[report], rng),
        ]
        if m in GRADED:
            run["flags"][m] = {
                str(t): {c: cell(s, report & (cases == c), t) for c in CASES} for t in THRESHOLDS
            }
            t = recall_threshold(s[tune], labels[tune])
            run["h2"][m] = {
                "threshold": t,
                **{c: cell(s, report & (cases == c), t) for c in ("source_only", "target_only")},
            }
        pair_case = report & (cases == "pair")
        run["edit"][m] = {f"{e:g}": cell(s, pair_case & (rates == e), 0.85) for e in RATES}
        run["length"][m] = {
            b: cell(s, report & labels & (size == i), 0.85) for i, b in enumerate(BINS)
        }
        t = tuned_threshold(s[tune], labels[tune])
        flagged = s[report] >= t
        tp = int((flagged & labels[report]).sum())
        run["tuned"][m] = {
            "threshold": t,
            "f1": float(2 * tp / (flagged.sum() + labels[report].sum())),
        }
    return run


def pooled(runs: list[dict[str, Any]], pair: str, *paths: Sequence[str]) -> float:
    """Hits over total, summed over the seeds of a pair and over every given cell."""
    hits = total = 0
    for run in runs:
        for path in paths if run["pair"] == pair else ():
            node = run
            for key in path:
                node = node[key]
            hits, total = hits + node[0], total + node[1]
    return hits / total if total else float("nan")


def mean(
    runs: list[dict[str, Any]], pair: str, path: Sequence[str], at: int | None = None
) -> float:
    values = []
    for run in runs:
        if run["pair"] == pair:
            node = run
            for key in path:
                node = node[key]
            values.append(node if at is None else node[at])
    return float(np.mean(values))


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def hypotheses(runs: list[dict[str, Any]], pairs: Sequence[str]) -> list[list[str]]:
    one_sided = ("source_only", "target_only")
    h1, h2, h3, h4 = [], [], [], []
    for p in pairs:
        a = {m: mean(runs, p, ["auprc", m], 0) for m in METHODS}
        h1.append(a["TAME pair"] > max(a["Exact pair"], a["Exact source"]))
        flag = {(m, c): pooled(runs, p, ["h2", m, c]) for m in GRADED for c in one_sided}
        h2.append(
            all(
                flag["TAME pair", c] < flag[o, c]
                for c in one_sided
                for o in ("Word 4-gram", "Char 5-gram")
            )
        )
        edit = [["edit", "TAME pair", f"{e:g}"] for e in RATES]
        none = pooled(runs, p, ["flags", "TAME pair", "0.85", "none"])
        h3.append(
            pooled(runs, p, edit[0]) == 1 and pooled(runs, p, *edit[:3]) >= 0.9 and none < 0.01
        )
        threshold = mean(runs, p, ["tuned", "TAME pair", "threshold"])
        h4.append(abs(threshold - 0.85) <= 0.1 + 1e-9)
    rules = [
        ("H1", "TAME pair AUPRC above exact pair and exact source", h1),
        ("H2", "TAME pair flags fewer one-sided copies than both overlap methods", h2),
        ("H3", "At 0.85: all e=0 pair leaks, 90% of e<=0.1, under 1% of none", h3),
        ("H4", "Tuned TAME pair threshold within 0.1 of 0.85", h4),
    ]
    return [
        [
            name,
            rule + ", on every pair",
            "PASS" if all(found) else "FAIL",
            ", ".join(
                f"{p} {'pass' if ok else 'fail'}" for p, ok in zip(pairs, found, strict=True)
            ),
        ]
        for name, rule, found in rules
    ]


def write_markdown(runs: list[dict[str, Any]], pairs: Sequence[str]) -> str:
    out = ["# Study A results", ""]
    out += [
        "Generated by `python studies/run.py` from `studies/PROTOCOL.md`.",
        "Values are on the reporting half (odd positions) unless noted.",
        "Rates are pooled over the 3 seeds and means are over seeds.",
        "Exact methods have no graded score, so threshold tables leave them out.",
        "Exact and overlap methods normalize with Python NFKC and collapsed whitespace.",
        "",
        "## Hypotheses",
        "",
        table(["", "Rule", "Result", "By pair"], hypotheses(runs, pairs)),
        "## Data",
        "",
    ]
    rows = [
        [p, p.split("-")[0], runs[3 * i]["kept"], runs[3 * i]["dropped"]]
        for i, p in enumerate(pairs)
    ]
    out += [table(["Pair", "Source", "Kept test segments", "Dropped"], rows), "## AUPRC", ""]
    out += ["Mean over seeds, with the mean of the 95% bootstrap bounds.", ""]
    rows = []
    for m in METHODS:
        row = [m]
        for p in pairs:
            v, lo, hi = (mean(runs, p, ["auprc", m], i) for i in range(3))
            row.append(f"{v:.3f} ({lo:.3f}-{hi:.3f})")
        rows.append(row)
    out += [table(["Method", *pairs], rows)]
    for t in THRESHOLDS:
        out += [
            f"## Recall and flag rate at {t}",
            "",
            "Leak cases are recall. Clean cases are flag rates.",
            "",
        ]
        rows = [
            [p, m, *(f"{pooled(runs, p, ['flags', m, str(t), c]):.3f}" for c in CASES)]
            for p in pairs
            for m in GRADED
        ]
        out += [
            table(["Pair", "Method", *(f"{c} (leak)" if c in LEAKS else c for c in CASES)], rows)
        ]
    out += ["## Recall by edit rate", "", "`pair` leaks at 0.85, by edit rate.", ""]
    rows = [
        [p, m, *(f"{pooled(runs, p, ['edit', m, f'{e:g}']):.3f}" for e in RATES)]
        for p in pairs
        for m in METHODS
    ]
    out += [table(["Pair", "Method", *(f"{e:g}" for e in RATES)], rows)]
    out += [
        "## Recall by length",
        "",
        "All leaks at 0.85, by tertile of source length in characters.",
        "",
    ]
    rows = [
        [p, m, *(f"{pooled(runs, p, ['length', m, b]):.3f}" for b in BINS)]
        for p in pairs
        for m in METHODS
    ]
    out += [table(["Pair", "Method", *BINS], rows)]
    out += [
        "## Tuned threshold",
        "",
        "Best F1 on the tuning half. F1 is on the reporting half.",
        "",
    ]
    rows = [
        [
            p,
            m,
            *(f"{mean(runs, p, ['tuned', m, k]):.3f}" for k in ("threshold", "f1")),
            ", ".join(f"{r['tuned'][m]['threshold']:.3f}" for r in runs if r["pair"] == p),
        ]
        for p in pairs
        for m in METHODS
    ]
    out += [table(["Pair", "Method", "Mean threshold", "Mean F1", "Threshold by seed"], rows)]
    out += [
        "## H2: flag rates at 0.9 recall",
        "",
        "Threshold is the highest one reaching 0.9 leak recall on the tuning half.",
        "",
    ]
    names = ("TAME pair", "Word 4-gram", "Char 5-gram")
    rows = [
        [
            p,
            m,
            f"{mean(runs, p, ['h2', m, 'threshold']):.3f}",
            f"{pooled(runs, p, ['h2', m, 'source_only']):.3f}",
            f"{pooled(runs, p, ['h2', m, 'target_only']):.3f}",
        ]
        for p in pairs
        for m in names
    ]
    out += [
        table(
            ["Pair", "Method", "Mean threshold", "source_only flagged", "target_only flagged"], rows
        )
    ]
    out += ["## Conclusions", "", "Written by hand after review.", ""]
    return "\n".join(out)


def draw(runs: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in METHODS:
        values = [
            sum(r["edit"][m][f"{e:g}"][0] for r in runs)
            / sum(r["edit"][m][f"{e:g}"][1] for r in runs)
            for e in RATES
        ]
        ax.plot(RATES, values, marker="o", label=m)
    ax.set(
        xlabel="Edit rate", ylabel="Recall at 0.85", ylim=(0, 1.02), title="Recall of pair leaks"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    start = time.time()
    runs = []
    for pair in HASHES:
        data = load(pair)
        for seed in SEEDS:
            planted = plant(pair, data, seed)
            scores = score_all(planted.train_src, planted.train_tgt, data.test_src, data.test_ref)
            runs.append(evaluate(pair, seed, data, planted, scores))
            print(f"{pair} seed {seed} done at {time.time() - start:.0f}s", file=sys.stderr)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    (results / "results.json").write_text(json.dumps(runs, indent=1) + "\n", encoding="utf-8")
    (HERE / "RESULTS.md").write_text(write_markdown(runs, list(HASHES)), encoding="utf-8")
    draw(runs, results / "recall_by_edit_rate.png")


if __name__ == "__main__":
    main()
