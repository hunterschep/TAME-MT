# TAME-MT

[![CI](https://github.com/hunterschep/TAME-MT/actions/workflows/ci.yml/badge.svg)](https://github.com/hunterschep/TAME-MT/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tame-mt.svg)](https://pypi.org/project/tame-mt/)

TAME-MT evaluates machine translation output alongside its overlap with the
system's training data. Standard metrics answer how good an output is. TAME-MT
also answers how close each test segment is to training text, so a high score on
familiar segments is visible next to the score on unfamiliar ones.

## Install and run

Run this from a checkout of the repository:

```bash
pip install tame-mt
tame-mt doctor
tame-mt score --train-src examples/toy/train.src --train-tgt examples/toy/train.tgt --test-src examples/toy/test.src --ref examples/toy/test.ref --hyp examples/toy/hyp.out
```

Output, shortened with `...`:

```text
TAME-MT 1.0.0rc1
...
Exposure
--------
side    defined   mean  median    p95   exact
source        4  0.484   0.451  0.966  25.00%
...
Quality
-------
system   metric                  score                 TM gain
hyp.out  BLEU    85.02 [24.97, 100.00]  +26.01 [+7.40, +49.60]
hyp.out  chrF2   84.58 [43.96, 100.00]  +22.15 [+6.66, +47.22]
TM       BLEU      59.00 [2.87, 92.60]                     n/a
...
```

The toy corpus has four segments, so intervals are wide and groups are
unstable.

## What the results mean

- **Exposure** is the highest character n-gram similarity between a test segment
  and the training data. The report gives it for source, target, and pair. Pair
  exposure is high only when one training row is close on both sides.
- **TM gain** is the system score minus a translation-memory (TM) baseline that
  copies the training target from the closest training source. Positive means the
  system beats copying.
- **Bins** group test segments by source exposure: exact, near, medium, far.
  **ExposureGap** is the near-bin score minus the far-bin score.
- **Clean subset** holds segments below the pair-exposure threshold, and the
  report gives its size. Its score does not estimate an uncontaminated score.
- **Comparisons** give each later system minus the first, with a paired
  randomization p-value.
- **Signature** records every setting that can change a reported value. Quote it
  with results.

High exposure shows overlap. It does not prove that a model memorized anything.
Low exposure does not prove that a test set is clean.

In a [planted-leak study](https://github.com/hunterschep/TAME-MT/tree/main/studies) on four OPUS-100 language pairs, pair
exposure ranked leaked pairs better than exact deduplication and word or character
overlap checks, and rarely flagged copies of only one side. At the default 0.85
threshold it finds unedited copies but misses most copies with a few changed words.

## When not to use it

Do not use TAME-MT as proof that data is contaminated or clean, as a semantic
paraphrase detector, or as a replacement for human evaluation or COMET.
Similarity is based on spelling. The audit covers only the training data you
provide. Scores from different languages or scripts may not be comparable.

## Python

```python
from tame_mt import Index, audit, read_lines, score

index = Index.build(read_lines("train.src"), read_lines("train.tgt"))
references = [read_lines("test.ref")]
found = audit(index, read_lines("test.src"), references)
report = score(found, references, {"system": read_lines("hyp.out")})
print(f"{report.systems[0].corpus.scores['bleu'].value:.2f}")
```

On the toy files above, this prints `85.02`.

## Documentation

- [Quickstart](docs/quickstart.md)
- [Interpreting results](docs/interpreting.md)
- [Method](docs/method.md), the source of truth
- [Command line](docs/cli.md) and [Python API](docs/api.md)
- [Migration from 0.x](docs/migration.md)
- [Contributing](CONTRIBUTING.md), [Security and privacy](SECURITY.md),
  [Changelog](CHANGELOG.md)
- [Toy example](examples/toy/README.md), [Benchmarks](benchmarks/README.md)

## Citation

Scheppat, Hunter M. *TAME-MT: Training-Aware Machine Translation Evaluation*.
<https://github.com/hunterschep/TAME-MT>. See [CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).
