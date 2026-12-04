# Quickstart

These examples use the five files in [`examples/toy`](https://github.com/hunterschep/TAME-MT/blob/main/examples/toy/README.md).
Copy them into an empty directory and run the commands there, or substitute your
own corpus files. Inputs are UTF-8 text with one segment per line; names ending
in `.gz` are read as gzip.

## Install

```bash
pip install tame-mt
tame-mt doctor
```

Python 3.11 or newer is required. `doctor` prints the package, Python, SacreBLEU,
NumPy, Unicode, and platform versions, then `engine: ok`. TAME-MT never uses the
network.

## Score one system

```bash
tame-mt score \
  --train-src train.src --train-tgt train.tgt \
  --test-src test.src --ref test.ref --hyp hyp.out
```

The default metrics are BLEU and chrF2 (SacreBLEU's default chrF). Add
`--metrics bleu,chrf,chrf++` to choose metrics. Target exposure, pair exposure,
and the translation-memory (TM) baseline need `--train-tgt`.

```text
Quality
-------
system   metric                  score                 TM gain
hyp.out  BLEU    85.02 [24.97, 100.00]  +26.01 [+7.40, +49.60]
hyp.out  chrF2   84.58 [43.96, 100.00]  +22.15 [+6.66, +47.22]
TM       BLEU      59.00 [2.87, 92.60]                     n/a
```

Brackets hold 95% bootstrap intervals over test segments.

## Score several systems and compare them

```bash
tame-mt score \
  --train-src train.src --train-tgt train.tgt \
  --test-src test.src --ref test.ref \
  --hyp baseline=baseline.out --hyp improved=hyp.out
```

`baseline.out` and `hyp.out` are two outputs on the same test set. Without `name=`,
the file name becomes the system name. Each later system is compared with the first
using a paired test.

```text
comparison           metric               difference         p
improved - baseline  BLEU    +43.62 [+21.50, +60.98]  p=0.2278
improved - baseline  chrF2   +35.68 [+16.37, +46.85]  p=0.1239
```

The interval covers test-segment sampling only. The p-value is not corrected for
multiple comparisons.

## Save and reuse an index

```bash
tame-mt index build --train-src train.src --train-tgt train.tgt --out train.tameidx
tame-mt score --index train.tameidx --test-src test.src --ref test.ref --hyp hyp.out
```

`index info` prints rows and settings; `index verify` checks the file for
damage. The index contains the original training text. Exposure settings
(n-gram orders and normalization) are fixed at build time; reporting settings
such as `--bins` can change on reuse.

## Save and reuse a cache

```bash
tame-mt audit \
  --train-src train.src --train-tgt train.tgt \
  --test-src test.src --ref test.ref --cache-out run.tamecache
tame-mt score --cache run.tamecache --ref test.ref --hyp hyp.out
```

An audit computes exposure once; later score runs reuse it. The cache contains
the TM output, so it contains training target text. `--segments-out FILE` writes
diagnostics without text, and those files cannot be scored. Reporting settings
can change on reuse; exposure settings cannot.

## Add COMET or another score

TAME-MT does not run COMET. Any tool that writes one score per segment works.
First write the TM output for the test set:

```bash
tame-mt audit \
  --train-src train.src --train-tgt train.tgt \
  --test-src test.src --ref test.ref \
  --cache-out run.tamecache --tm-out tm.txt
```

Score `hyp.out` and `tm.txt` against `test.ref` with the other tool, one number
per line. This stand-in gives 1 for an exact match and 0 otherwise:

```python
from tame_mt import read_lines

references = read_lines("test.ref")
for name, out in (("hyp.out", "hyp.score"), ("tm.txt", "tm.score")):
    lines = read_lines(name)
    with open(out, "w", encoding="utf-8") as handle:
        handle.write("".join(f"{int(a == b)}\n" for a, b in zip(lines, references)))
```

Then pass the scores with the system name. `TM` is reserved for the TM output:

```bash
tame-mt score --cache run.tamecache --ref test.ref --hyp system=hyp.out \
  --scores exact:system=hyp.score --scores exact:TM=tm.score
```

Imported metrics are reported as means; TM gain needs both system and `TM`
scores. The names `bleu`, `chrf`, and `chrf++`
are reserved for built-in metrics.

## Large corpora and memory

Build the index once and reuse it across test sets and systems. A cache avoids
repeating the search when scoring many systems. `--threads N` sets native search
threads; the default is automatic. Memory grows with training rows, test
segments, and bootstrap samples; `--bootstrap 0` turns off intervals and reduces
memory and run time.

For scale, with 1M real German-English training pairs and 2,000 test pairs on an
Apple M3 Max:

| Step | Time | Peak memory |
| --- | --- | --- |
| `index build` (1.8 GB file) | 3.9 s | 1.7 GiB |
| `audit --index` | 5.1 s | 2.0 GiB |
| `audit` without an index | 7.2 s | 3.9 GiB |

`index build` writes one side at a time, so it needs far less memory than an audit
that builds in memory. The saved index is memory-mapped, so later audits need less
memory.

**Files that can contain training text:** the index from `index build` or `--index`,
the cache from `--cache-out`, and the TM output from `--tm-out`. The JSON report
and `--segments-out` do not contain corpus text. Training text may be restricted
or community-owned. Get permission before sharing these files.
