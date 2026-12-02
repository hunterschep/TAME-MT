# Python API

The exported names below come from `tame_mt`. [Method](method.md) defines the values. The command line is in [cli.md](cli.md).

## Settings

```text
Config(*, ngram_orders=(3, 4, 5), lowercase=False, strip_diacritics=False,
       normalize_punctuation=False, far_threshold=0.3, near_threshold=0.7,
       leak_thresholds=(0.7, 0.85, 0.95), clean_threshold=0.85,
       metrics=("bleu", "chrf"), bleu_tokenize="13a", samples=1000,
       seed=12345, confidence=0.95, min_segments=30)
```

A frozen dataclass of every value-changing setting. Invalid values raise `ConfigError`; `samples` must be between 0 and 100,000. The first four fields are exposure settings, which a reused `Index` must match.

## Files and indexes

`read_lines(path) -> list[str]` reads UTF-8 text, or gzip when the name ends in `.gz`. It raises `InputError` for invalid data and `FileNotFoundError` for a missing file.

`Index.build(source, target=None, config=None, *, threads=None) -> Index` indexes training lines. `target` enables target and pair exposure and TM output; different source and target lengths raise `InputError`.

`Index.open(path) -> Index` opens a saved index and raises `FormatError` if it is invalid. `Index.save(path) -> None` writes one. The file contains training text, so open trusted files or call `verify` first. `Index.verify() -> None` checks every byte and raises `FormatError` on damage. Properties: `rows`, `has_target` and `config`.

## Exposure

`audit(index, source, references=(), config=None, *, threads=None) -> Audit` measures each test segment against the training data. `references` holds one sequence of lines per reference. It raises `ConfigError` if the settings differ from the index, and `InputError` for empty training or test data, or a reference of the wrong length.

`Audit` has `config`, `unicode_version`, `data`, `segments` and `tm`, which holds the TM output lines or `None`. A segment has `source`, `target` and `pair`; each is `None` when undefined or a `Match` with `score`, `row`, `reference` and `exact`.

## Scoring

`score(audit, references=(), systems=None, *, scores=None, config=None) -> Report` adds quality scores. `references` must be the ones used for the audit. `systems` maps a name to one line per segment. `scores` maps a metric to a system to one number per segment; use `TM` for the TM baseline. The TM baseline is added when the audit has one and references are given, and the first system is the comparison baseline.

It raises `InputError` when systems have no references, references differ from the audit, a length is wrong, a value is not finite, a system name is blank or `TM`, an imported metric name is blank or a SacreBLEU name, or an imported score names an unknown system.

`render(report) -> str` returns the text report. `to_json(report) -> str` returns strict JSON ending in a newline. `__version__` is the installed version string.

## Errors

`TameError` is the base class. `ConfigError`, `InputError` and `FormatError` subclass it and `ValueError`; they live in `tame_mt.errors`. File system failures raise `OSError`.

## Example

```python runnable
import tempfile
from pathlib import Path

from tame_mt import Index, audit, read_lines, render, score

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    for name, text in {
        "train.src": "hola mundo\n",
        "train.tgt": "hello world\n",
        "test.src": "hola mundo\n",
        "test.ref": "hello world\n",
    }.items():
        (root / name).write_text(text, encoding="utf-8")
    index = Index.build(read_lines(root / "train.src"), read_lines(root / "train.tgt"))
    references = [read_lines(root / "test.ref")]
    found = audit(index, read_lines(root / "test.src"), references)
    report = score(found, references, {"system": ["hello world"]})
    print(render(report))
```

## Report JSON

`to_json` writes this shape. The [report schema](https://github.com/hunterschep/TAME-MT/blob/main/python/tame_mt/schemas/report.schema.json) is the exact contract.

| Key | Content |
| --- | --- |
| `schema_version` | Format version, currently 2. |
| `tame_version`, `unicode_version` | Versions used. |
| `signature` | Value-changing settings and metric signatures. |
| `config` | All settings. |
| `metric_signatures` | Metric signatures. |
| `data` | Counts and content hashes. |
| `exposure` | `source`, `target`, `pair` summaries or null; each has `defined`, `undefined`, `mean`, `median`, `p95`, `exact`, `at_least`. |
| `tm` | TM result or null. |
| `systems` | One result per system with `corpus`, four `bins`, `clean`, `exposure_gap`. |
| `comparisons` | Paired differences and p-values against the first system. |
| `warnings` | Messages about copies, leaks, empty bins and small groups. |

A group has `name`, `count`, `mean_source`, `scores` and `tm_gain`. An estimate has `value`, `low` and `high`; the bounds are null without bootstrap.

## Segment files

`--cache-out` and `--segments-out` write UTF-8 JSON Lines: a header object, one object per segment, and a footer. The [cache schema](https://github.com/hunterschep/TAME-MT/blob/main/python/tame_mt/schemas/cache.schema.json) is the exact contract. A name ending in `.gz` is written as gzip.

The header has `format` (`tame-mt-segments`), `version` (1), `tame_version`, `unicode_version`, `config`, `data` and `tm` (`included`, `omitted` or `none`). Each segment object has `index`, `source`, `target` and `pair`, plus `tm` when included. A match has `score`, `row`, `reference` and `exact`, or is null. The footer is `{"sha256": HASH}` over every byte before the footer line.

`--cache-out` writes `included` when training targets exist and `none` otherwise. The file can be read with `tame_mt.artifact.read_cache(path)`, which returns an `Audit` and raises `FormatError` on damage. `--segments-out` writes `omitted` or `none` and is for diagnostics only.
