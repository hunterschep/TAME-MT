# Migrating from 0.x to 1.0

TAME-MT 1.0 is a rewrite. It requires Python 3.11 or newer. Old indexes and
caches must be rebuilt, and scores from 0.x and 1.0 should not be mixed in one
table.

## Main changes

- Pair search is exact. It has no candidate limit and no approximate mode.
  `PairLeak@t` replaces `PairLeakTopK` and `PairLeakExact`.
- `GenGap` is now `ExposureGap`.
- The default `chrf` metric is now chrF2. 0.x used chrF2++ but called it chrF.
  Use `chrf++` to get the old behavior.
- Blank lines are kept and counted. Blank training lines never match, blank
  references are ignored, and a blank test source has undefined source exposure.
  Corpus metrics include blank segments.
- Exposure settings and reporting settings are separate. An index or cache must
  match on n-gram orders and normalization. Reporting settings such as bins and
  thresholds can change when it is reused.

## Changes by category

| Category | 0.x | 1.0 |
| --- | --- | --- |
| Command | `tame-mt score-cached` | `tame-mt score --cache FILE` |
| Command | `tame-mt score-cached-batch` | `tame-mt score --cache FILE` with repeated `--hyp` |
| Command | `tame-mt index inspect` | `tame-mt index info` |
| Flag | `--cache-in` | `--cache` |
| Flag | `--diagnostic-out` | `--segments-out`, which is not scoreable |
| Flag | `--exact-pair-thresholds` | Removed; pair search is always exact. Use `--leak-thresholds` |
| Flag | `--verbose` | Removed |
| Flag | Approximate retrieval options | Removed; retrieval is exact |
| Python | `TameScorer` | `Config`, `Index`, `audit`, `score` |
| Python | `CachedArtifact`, `load_cached_artifact`, `read_segment_jsonl` | No public equivalent; score an `Audit`, or use `--cache` |
| Python | `MetricConfig` | `Config(metrics=..., bleu_tokenize=...)` |
| Python | `ConfigurationError` | `ConfigError` |
| Python | `ArtifactValidationError`, `SecurityError` | `FormatError` or `ConfigError` |
| Python | `ApproximationError` | Removed; retrieval is exact |
| Report | `GenGap-*`, `generalization_gap` | `ExposureGap`, `exposure_gap` |
| Report | `PairLeakTopK@t`, `PairLeakExact@t` | `PairLeak@t` |
| Report | `pair_exact`, `pair_nn_index` | `pair.exact`, `pair.row` |
| Report | `system`, `tm`, `delta_tm` | `systems`, `tm`, `tm_gain` |
| Report | `chrF` | `chrF2`; `chrf++` is `chrF2++` |
| Report | Old JSON layout and signature | New `schema_version` and signature; regenerate reports |
| File | Old `.tameidx` index | Rebuild with `tame-mt index build` |
| File | Old cached or diagnostic segments | Rebuild with `tame-mt audit ... --cache-out FILE` |
| File | Old report JSON | Regenerate; do not mix with 1.0 results |

Extensions are conventions; old files still fail.

## Rebuilding

```bash
tame-mt index build --train-src train.src --train-tgt train.tgt --out train.tameidx
tame-mt audit --train-src train.src --train-tgt train.tgt \
  --test-src test.src --ref test.ref --cache-out run.tamecache
```

Rebuild indexes from the original training text when you can.

## Why not mix scores

Metric definitions, pair search, blank-line handling, default chrF, signatures,
and report fields all changed. A comparison between a 0.x score and a 1.0 score
does not hold one definition constant.

See [`method.md`](method.md) and [`CHANGELOG.md`](https://github.com/hunterschep/TAME-MT/blob/main/CHANGELOG.md).
