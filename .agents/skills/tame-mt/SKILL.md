---
name: tame-mt
description: "Use TAME-MT for training-aware machine translation evaluation: score MT outputs with BLEU/chrF plus train-test exposure, audit MT corpora for SourceExposure, TargetExposure, PairLeakTopK, interpret TAME-MT JSON reports, use the CLI or Python API in notebooks/pandas, run cached large-corpus workflows, run OPUS-100 demos, or prepare this repo's release checks."
---

# TAME-MT

Use this skill when a task involves TAME-MT, train-aware MT evaluation, train/test contamination analysis, or explaining exposure metrics.

## First Steps

1. Locate the working repo or installed package. In this repo, prefer `python -m tame_mt ...` when validating local code and `tame-mt ...` when demonstrating installed CLI use.
2. Run `python -m tame_mt doctor` or `tame-mt doctor` before debugging backend, install, or performance questions.
3. Identify the required columns or files: training source, training target, test source, reference target, and hypothesis target.
4. Keep downloaded corpora and large generated indexes out of git unless the repo already tracks that artifact class.

## Choose The Workflow

- Full MT evaluation: use `tame-mt score` when hypotheses, references, test sources, and training bitext are available.
- Exposure-only audit: use `tame-mt audit` when the user wants contamination or leakage risk without system hypotheses.
- Large or repeated evaluations: build or reuse a `.tameidx` index, then use cached scoring or batch scoring rather than rescanning training data each time.
- Notebook or pandas work: use the Python API and split the dataframe into train/test/validation rows explicitly.
- Public-corpus demonstration: use the OPUS-100 demo command and summarize the resulting exposure, quality, and warning fields.
- Release work in this repo: run the acceptance script and version checks before tagging; PyPI filenames are immutable, so never retry an already-uploaded file as the same version.

## Reporting Standards

When interpreting results, explain:

- `SourceExposure`: how close each test source is to its nearest training source.
- `TargetExposure`: how close each reference translation is to a training target.
- `PairLeakTopK@threshold`: the fraction of test examples where source and target are both highly similar to the same or nearby training pair under the configured threshold.
- `exact_overlap`: exact duplicate rate, not fuzzy similarity.
- `tm` quality: quality of the nearest training translation used as a translation-memory baseline.
- `delta_tm`: system score minus the translation-memory baseline.

Do not present exposure as proof of memorization. Describe it as evidence of overlap, near-duplicate risk, or train/test exposure that must be interpreted with corpus context.

## References

Read `references/workflows.md` when the user needs exact commands, Python snippets, pandas examples, cached large-corpus patterns, metric interpretation language, or the release sequence.
