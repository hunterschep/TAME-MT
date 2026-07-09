# OPUS-100 Public Corpora Analysis

This folder demonstrates TAME-MT on real public MT data rather than toy
fixtures. It uses OPUS-100 supervised train/test splits from the official OPUS
downloads:

- OPUS-100 corpus page: <https://opus.nlpl.eu/OPUS-100>
- Pair archive pattern:
  `https://object.pouta.csc.fi/OPUS-100/v1.0/opus-100-corpus-{pair}-v1.0.tar.gz`
- Pairs in the standard demo: `de-en`, `en-hi`, `en-tr`, `ar-en`

OPUS documents that the corpus is English-centric, split into training,
development, and test portions, with up to 1M training pairs and up to 2,000
development/test pairs per supervised language pair. The demo caps each
standard run at 50,000 training pairs and 2,000 test pairs so it remains small
enough for release smoke testing.

## What Is Scored

For each pair, the demo prepares:

- `train.src`: source side of the capped OPUS-100 training split.
- `train.tgt`: target side of the capped OPUS-100 training split.
- `test.src`: source side of the capped OPUS-100 test split.
- `test.ref`: target/reference side of the capped OPUS-100 test split.
- `test.pred.tm`: deterministic demo prediction file.

`test.pred.tm` is not a neural MT system. It is the target sentence attached to
the nearest training source under TAME-MT source exposure. This makes the demo
dependency-free and makes the relationship between exposure and
translation-memory reuse visible. For real model outputs, replace `test.pred.tm`
with your system hypothesis and run `tame-mt score` on the prepared files.

## Current Standard Summary

Generated with:

```bash
python -m tame_mt demo opus100 \
  --standard \
  --retrieval exact \
  --require-native \
  --prediction-baseline tm \
  --output-dir demo_runs/opus100_public_corpora \
  --summary-dir examples/public_corpora_demo/results
```

Current committed summary: [results/standard.summary.md](results/standard.summary.md)

| Pair | Train | Test | Mean Source Exposure | SourceNearDup@0.85 | PairLeakTopK@0.85 | Exact Pair | Far % | TM-BLEU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `de-en` | 50,000 | 2,000 | 0.235 | 0.65% | 0.15% | 0.00% | 78.90% | 9.18 |
| `en-hi` | 50,000 | 2,000 | 0.293 | 1.10% | 0.10% | 0.00% | 63.70% | 6.32 |
| `en-tr` | 50,000 | 2,000 | 0.272 | 0.75% | 0.20% | 0.00% | 68.80% | 2.04 |
| `ar-en` | 50,000 | 2,000 | 0.215 | 0.45% | 0.15% | 0.00% | 82.85% | 5.89 |

## Interpretation

The capped OPUS-100 slices show low exact leakage in this run. Exact bilingual
pair overlap is `0.00%` for all four pairs, and `PairLeakTopK@0.85` is between
`0.10%` and `0.20%`. That means very few test examples have a near-duplicate
training pair whose source and target sides are both highly similar.

Mean source exposure ranges from `0.215` to `0.293`. In practical terms, the
average test source has some lexical surface similarity to its nearest training
source, but most examples are not close duplicates. The `far` bin contains
`63.70%` to `82.85%` of the test examples depending on the language pair.

TM-BLEU is low across pairs (`2.04` to `9.18`). A simple nearest-neighbor
translation memory built from these capped training subsets does not explain
the OPUS-100 test references well. For a real system, a high BLEU score with
low TM-BLEU and low pair leak would be stronger evidence that the model is not
just recovering near-duplicate training examples.

The committed summaries intentionally score the `tm` prediction baseline, so
`Sys-BLEU` equals `TM-BLEU` and TAME-MT emits a warning that the system is fully
explained by the TM baseline. That warning is expected for this demo baseline;
it becomes an important diagnostic when the hypothesis file is a real MT system
output.

## Reproduce

Quick smoke:

```bash
python -m tame_mt demo opus100 \
  --quick \
  --retrieval exact \
  --require-native \
  --prediction-baseline tm \
  --output-dir demo_runs/opus100_public_corpora \
  --summary-dir examples/public_corpora_demo/results
```

Standard four-pair run:

```bash
python -m tame_mt demo opus100 \
  --standard \
  --retrieval exact \
  --require-native \
  --prediction-baseline tm \
  --output-dir demo_runs/opus100_public_corpora \
  --summary-dir examples/public_corpora_demo/results
```

Score a real system output after preparation:

```bash
tame-mt score \
  --train-src demo_runs/opus100_public_corpora/prepared/de-en/train.src \
  --train-tgt demo_runs/opus100_public_corpora/prepared/de-en/train.tgt \
  --test-src demo_runs/opus100_public_corpora/prepared/de-en/test.src \
  --ref demo_runs/opus100_public_corpora/prepared/de-en/test.ref \
  --hyp path/to/system.de-en.out \
  --json-out demo_runs/opus100_public_corpora/reports/de-en.system.json
```

Raw downloaded corpora and prepared text files are ignored by git. Commit only
small summary artifacts under `examples/public_corpora_demo/results/`.
