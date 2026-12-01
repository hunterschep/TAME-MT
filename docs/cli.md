# Command line

`tame-mt` scores MT output and measures test-to-training overlap. [Method](method.md) defines every reported value. The Python API is in [api.md](api.md).

Run `tame-mt COMMAND [OPTION ...]`; with no command it prints help and exits 0.

## Commands

| Command | Purpose |
| --- | --- |
| `tame-mt score` | Audit exposure and score systems. |
| `tame-mt audit` | Audit exposure without systems. |
| `tame-mt index build` | Build a saved index. |
| `tame-mt index info FILE` | Show an index's settings and size. |
| `tame-mt index verify FILE` | Check every byte of an index. |
| `tame-mt doctor` | Check the installation. |
| `tame-mt --version` | Print the version. |
| `tame-mt --help` | Print help. |

## Inputs and outputs

Inputs are aligned UTF-8 text, one segment per line. Names ending in `.gz` are read as gzip. [Method](method.md) gives the line rules.

`score` needs training data, a test source, a `--ref` and a `--hyp`. `audit` needs training data and a test source; references are optional.

For `score` and `audit`, exactly one of `--train-src`, `--index` or `--cache` is required. `audit` has no `--cache`. `--train-tgt` requires `--train-src`. `--cache` replaces `--test-src`. `score` and `--tm-out` need training targets.

`--ngram-orders` and `--normalize` must match a reused index or cache; rebuild if they differ. A cache must be scored with the references it was built with. Reporting settings (`--metrics`, `--bins`, `--leak-thresholds`, `--clean-threshold`, `--bleu-tokenize`, `--bootstrap`) may change. Reused and fresh runs with the same settings agree.

An output may not replace an input or another output; the command fails first. Files are replaced only after a complete write. `--json-out` and the text report contain counts, hashes and scores, not corpus text.

`--cache-out` writes a file that `score --cache` can reuse and stores TM output, so it contains training target text. `--tm-out` also contains training target text. `--segments-out` omits that text and cannot be reused as a cache. `--quiet` suppresses the text report.

## Options

| Option | Meaning |
| --- | --- |
| `--train-src FILE` | Training source. |
| `--train-tgt FILE` | Training target. |
| `--index FILE` | Saved index. |
| `--cache FILE` | Saved cache (`score` only). |
| `--test-src FILE` | Test source. |
| `--ref FILE` | Reference; repeatable. |
| `--hyp [NAME=]FILE` | System output (`score` only); repeatable; the name defaults to the file name. |
| `--scores METRIC:SYSTEM=FILE` | Per-segment scores from another metric (`score` only); repeatable; SYSTEM names a `--hyp` or `TM`. |
| `--metrics LIST` | `bleu,chrf,chrf++`; default `bleu,chrf`; empty disables. |
| `--ngram-orders LIST` | Unique increasing orders from 1 to 6; default `3,4,5`. |
| `--normalize LIST` | `lower,diacritics,punct`; default none. |
| `--threads N` | Workers of at least 1; default automatic. |
| `--bins FAR,NEAR` | Default `0.3,0.7`. |
| `--leak-thresholds LIST` | Default `0.7,0.85,0.95`. |
| `--clean-threshold NUMBER` | Default `0.85`. |
| `--bleu-tokenize NAME` | Default `13a`. |
| `--bootstrap N` | Samples, at most 100000, or 0 for none; default `1000`. |
| `--json-out FILE` | JSON report. |
| `--cache-out FILE` | Cache; contains training text. |
| `--segments-out FILE` | Segments without text. |
| `--tm-out FILE` | TM lines; contains training text. |
| `--out FILE` | Index to write (`index build` only); contains training text. |
| `--quiet` | No text report. |
| `--help` | Print help. |
| `--version` | Print the version. |

## Exit status

Exit 0 on success, help, version or a closed output pipe. Exit 2 on invalid arguments, settings, inputs or files; errors print `tame-mt: error: MESSAGE` on stderr. Exit 130 when interrupted.

## Examples

Score a system:

```bash
tame-mt score --train-src train.src --train-tgt train.tgt \
  --test-src test.src --ref test.ref --hyp system.out --json-out report.json
```

Audit and save a cache:

```bash
tame-mt audit --index train.tameidx --test-src test.src --ref test.ref \
  --cache-out segments.cache
```

Score from that cache:

```bash
tame-mt score --cache segments.cache --ref test.ref --hyp system.out
```

Build an index:

```bash
tame-mt index build --train-src train.src --train-tgt train.tgt --out train.tameidx
```

Inspect and verify:

```bash
tame-mt index info train.tameidx
tame-mt index verify train.tameidx
```

Check the installation, version and help:

```bash
tame-mt doctor
tame-mt --version
tame-mt --help
```
