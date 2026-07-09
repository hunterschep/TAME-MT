# TAME-MT Workflows

## CLI scoring

Use this when training bitext, test sources, references, and hypotheses are files with aligned lines.

```bash
tame-mt score \
  --train-src train.src \
  --train-tgt train.tgt \
  --test-src test.src \
  --ref test.ref \
  --hyp system.out \
  --json-out tame-report.json
```

For local repo validation, prefer:

```bash
python -m tame_mt score \
  --train-src train.src \
  --train-tgt train.tgt \
  --test-src test.src \
  --ref test.ref \
  --hyp system.out \
  --json-out tame-report.json
```

## Exposure-only audit

Use this when no system hypotheses exist yet.

```bash
tame-mt audit \
  --train-src train.src \
  --train-tgt train.tgt \
  --test-src test.src \
  --ref test.ref \
  --json-out exposure-audit.json
```

## Large or repeated corpora

For repeated scoring against the same training data, build an index once and reuse it.

```bash
tame-mt index build \
  --train-src train.src \
  --train-tgt train.tgt \
  --out train.tameidx

tame-mt score-cached \
  --index train.tameidx \
  --test-src test.src \
  --ref test.ref \
  --hyp system.out \
  --json-out tame-report.json
```

For many systems on the same test set, use the batch command if available in the checked-out version.

```bash
tame-mt score-cached-batch \
  --index train.tameidx \
  --test-src test.src \
  --ref test.ref \
  --hyp-dir systems/ \
  --json-out-dir reports/
```

## Pandas or Jupyter API pattern

Use explicit split masks. Do not infer train/test rows from row order.

```python
import pandas as pd
from tame_mt import score

# df columns: source, ref, pred, split
train = df[df["split"].eq("train")]
test = df[df["split"].eq("test")]

result = score(
    train_src=train["source"].tolist(),
    train_tgt=train["ref"].tolist(),
    test_src=test["source"].tolist(),
    refs=[test["ref"].tolist()],
    hyps=test["pred"].tolist(),
)

print(result["quality"]["system"])
print(result["exposure"])
print(result["generalization_gap"])
```

SacreBLEU-only comparison:

```python
import sacrebleu

test = df[df["split"].eq("test")]
bleu = sacrebleu.corpus_bleu(
    test["pred"].tolist(),
    [test["ref"].tolist()],
)

print(bleu.score)
```

TAME-MT reports ordinary quality plus training-aware diagnostics; SacreBLEU reports the quality metric only.

## Interpreting exposure

Use this language in user-facing summaries:

- `source.mean = 0.71`: on average, each test source has a nearest training source with Jaccard similarity `0.71` under TAME-MT's n-gram representation. This is substantial source-side overlap, not a percentage of copied sentences.
- `source.exact_overlap = 0.042`: `4.2%` of test sources exactly match a training source.
- `target.mean = 0.684`: references are also close to training targets on average, suggesting target-side overlap or formulaic translations.
- `pair.exact_overlap = 0.031`: `3.1%` of test source-reference pairs exactly appear as training pairs.
- `PairLeakTopK@0.85 = 0.12`: `12%` of test examples have a high-similarity training-pair candidate at threshold `0.85`; the threshold is the minimum similarity cutoff used to count a near leak.
- `tm.bleu`: BLEU for the nearest training target treated as a translation-memory baseline.
- `delta_tm.bleu`: system BLEU minus translation-memory BLEU. Larger positive values mean the MT system is doing more than nearest-neighbor reuse.

Avoid saying TAME-MT proves memorization. It measures exposure and near-duplicate risk.

## OPUS-100 demo

Use this for a public-corpus demonstration.

```bash
tame-mt demo opus100 --profile quick --out-dir examples/public_corpora_demo/results
```

If the demo command downloads data, keep raw downloads out of git unless the repository already tracks them.

## Release checklist

For a release such as `0.2.2`, update versioned files, run the full checks, commit, tag, push, and let GitHub Actions publish through the protected PyPI environment.

```bash
python -m pip install -U pip build twine
python -m pip install -e '.[dev]'
python scripts/check_versions.py
./scripts/acceptance.sh
git status --short
git add -A
git commit -m "Prepare TAME-MT 0.2.2"
git push origin main
git tag -a v0.2.2 -m "TAME-MT v0.2.2"
git push origin v0.2.2
gh run list --workflow Release --limit 5
gh run watch --exit-status
```

If publishing is gated by an environment approval, approve the `pypi` deployment in GitHub Actions after the wheels build. Do not rerun an upload for a version whose files already exist on PyPI; bump the patch version instead.
