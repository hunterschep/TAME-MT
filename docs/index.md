# TAME-MT documentation

TAME-MT is a command-line tool and Python package for training-aware machine
translation evaluation. It reports BLEU and chrF2 next to train-test exposure:
how close each test segment is to the training data. It also reports a
translation-memory baseline, scores by exposure bin, a clean subset, and paired
system comparisons.

## Start here

- [Quickstart](quickstart.md): install, score, compare, and reuse files.
- [Interpreting results](interpreting.md): read the report and describe it
  accurately.
- [Method](method.md): definitions for every value. The code follows it.
- [Command line](cli.md) and [Python API](api.md): complete references.
- [Migration from 0.x](migration.md): commands, flags, APIs, reports, and files.
- [Contributing](https://github.com/hunterschep/TAME-MT/blob/main/CONTRIBUTING.md),
  [security and privacy](https://github.com/hunterschep/TAME-MT/blob/main/SECURITY.md),
  [changelog](https://github.com/hunterschep/TAME-MT/blob/main/CHANGELOG.md),
  [toy example](https://github.com/hunterschep/TAME-MT/blob/main/examples/toy/README.md), and
  [benchmarks](https://github.com/hunterschep/TAME-MT/blob/main/benchmarks/README.md).

Install with `pip install tame-mt`, then run `tame-mt doctor`. Python 3.11 or
newer is required.

## Data and privacy

TAME-MT never uses the network. Index files, caches, and translation-memory
output can contain training text, including text that a community controls. The
JSON report and per-segment diagnostics do not contain corpus text. See
[security and privacy](https://github.com/hunterschep/TAME-MT/blob/main/SECURITY.md) before sharing any file.
