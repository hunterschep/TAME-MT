---
name: tame-mt
description: Use TAME-MT for training-aware MT evaluation. Choose commands, reuse indexes and caches, interpret exposure within its limits, and protect training text.
---

# TAME-MT

Use this skill for TAME-MT, train/test overlap, or exposure-aware MT evaluation. Read [docs/method.md](../../../docs/method.md) for what every value means.

## Choose a command

- `tame-mt score` scores systems and reports exposure. It needs training data, a test source, at least one `--ref` and at least one `--hyp`.
- `tame-mt audit` reports exposure without systems. Add `--cache-out` to score later.
- `tame-mt index build --train-src FILE [--train-tgt FILE] --out FILE` saves training data for repeated runs.
- `tame-mt index info FILE` and `tame-mt index verify FILE` inspect and check an index.
- `tame-mt doctor` checks the installation. `tame-mt --version` prints the version.

## Reuse work

Build an index once for a fixed training corpus, then pass it with `--index`. Audit once for a fixed test set and references with `--cache-out`, then pass that file with `--cache`. `--cache` replaces `--test-src` and cannot be combined with it. `--ngram-orders` and `--normalize` must match the saved index or cache; reporting settings may change. Rebuild when exposure settings differ.

## Interpret results

Describe exposure as overlap and near-duplicate risk, never as proof that a model memorized data. Apply the limits in `method.md`: similarity is spelling-based, scores may not compare across scripts, and low exposure covers only the supplied training data. Keep undefined segments separate from zero. Report the clean subset count, thresholds and confidence intervals with the scores. Do not call a high score contamination or claim memorization.

## Protect training text

Index files, `--cache-out` files and `--tm-out` files contain training text. `--json-out` and `--segments-out` do not. Treat these artifacts as sensitive, keep them out of version control, and never paste them into external services.

## Never run heavy checks locally

Never run mutation testing or fuzzing on a personal computer. Use the `quality.yml` workflow instead. Run only `doctor`, documentation checks and small toy examples locally.
