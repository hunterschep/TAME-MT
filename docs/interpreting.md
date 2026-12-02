# Interpreting results

The text report has a header, up to five sections, and a signature.
[`method.md`](method.md) defines every value.

## Header

This gives the version and corpus sizes. Target and pair exposure need training
targets and at least one reference.

## Exposure

**Exposure** is the highest similarity between one side of a test segment and the
training data. Similarity is the Jaccard index of character n-grams, from 0 to 1.
`source` matches test sources, `target` references, and `pair` both sides against
the same training row, so pair exposure is high only when one row is close on
both sides.

`defined` counts segments with a value; `undefined` counts segments without one.
Undefined is not zero. Blank sources, missing training targets, or blank
references can make a side undefined; those segments stay out of the summary.

`mean`, `median`, and `p95` summarize defined segments. `exact` is the share with
identical normalized text, since similarity 1 alone does not imply it.

## Share at each threshold

This gives the share of defined segments at or above each leak threshold. Source
and target print `>=t`; the pair prints `PairLeak@t`. The defaults are 0.7, 0.85,
and 0.95. They are conventions, not validated cutoffs, so report the values used.

What 0.85 catches, from [Study A](https://github.com/hunterschep/TAME-MT/tree/main/studies)
on four OPUS-100 language pairs with planted copies:

| Planted case | Share with pair exposure >= 0.85 |
| --- | --- |
| Unedited copy of the test pair | 100% |
| Copy with about 1 in 20 words changed | 61% to 67% |
| Copy with about 1 in 10 words changed | 31% to 38% |
| Test pair inside a longer training row | 2% to 11% |
| Copy of only the source or only the reference | under 2% |
| Nothing planted | 1% or less |

So `PairLeak@0.85` counts near-verbatim copies. Lightly edited copies often score
between 0.3 and 0.85, so also look at the pair mean and the lower thresholds.

## Quality

Each row gives a corpus score, its interval, and TM gain.

- Scores come from SacreBLEU and use every segment, including blanks. `chrf` is
  chrF2; `chrf++` is chrF2++.
- Brackets hold a 95% percentile bootstrap interval over test segments, covering
  test-segment choice only.
- **TM gain** is system score minus the translation-memory (TM) score. TM output
  copies the training target from the best training source and is empty when
  source exposure is 0 or undefined. References do not affect it.
- The `TM` row is the baseline, so its gain is `n/a`.
- Imported metrics are per-segment means; TM gain needs system and `TM` scores.

## Bins and clean subset

A segment with defined source exposure enters one bin: `exact` (identical
normalized source), `near` (>=0.7), `medium` (>=0.3, <0.7), or `far` (<0.3).

`ExposureGap` is the near-bin score minus the far-bin score. The bins hold
different segments and can differ in length, topic, and difficulty, so it is not
a memorization measure.

The **clean subset** removes segments with pair exposure at or above the clean
threshold, 0.85 by default. Undefined pair exposure stays in. Report how many
segments remain. The clean score does not estimate an uncontaminated score.

A `*` marks a nonempty group below 30 segments; treat its score as unstable.

## Comparisons

Each later system is compared with the first. The difference is system minus
baseline, with an interval from shared resampling. The two-sided p-value comes
from a paired approximate randomization test. It is uncorrected for multiple
comparisons and describes these segments only.

## Warnings

Warnings list exact training-pair copies, removed segments, blank test sources,
small groups, and a missing ExposureGap. Read them.

## Signature and JSON

The signature lists every setting that can change a value, plus TAME-MT, Unicode,
and metric versions. Fresh, indexed, and cached runs with the same settings share
it. The JSON report adds data hashes, group counts, and metric signatures. Quote
the signature and hashes with results.

## Common patterns

| Pattern | Careful reading |
| --- | --- |
| High corpus score, many exact or near segments, small clean subset | Much of the score comes from segments close to training. Report the clean score and its size. This is not proof of memorization. |
| High corpus score, high far-bin score, few high-pair-exposure segments | The score also holds far from the provided training data. This is consistent with generalization on this test set, not proof that the model or test set is clean. |
| Large positive TM gain in every bin | The system beats copying the closest training target. In high-exposure bins this can reflect learning from related pairs. Elsewhere it is better evidence of translation ability. |
| Clean score close to the corpus score | Removing high-pair-exposure segments changed little here. This does not make the score uncontaminated. |

## Methods paragraph

Adapt this paragraph and fill in the placeholders:

> We evaluated each system on `<name>` (`<n>` segments; source hash `<hash>`;
> reference hashes `<hashes>`) with TAME-MT `<version>`. Training data had `<n>`
> rows (source hash `<hash>`; target hash `<hash>`). Exposure used orders
> `<orders>` and normalization `<settings>`; run signature `<signature>`.
> Intervals are 95% percentile bootstrap over test segments (`<samples>` samples,
> seed `<seed>`), covering test-segment choice only. The clean subset (pair
> exposure below `<threshold>`) has `<n>` segments; its score is not an estimate
> of an uncontaminated score. Thresholds are conventions, not validated cutoffs.

## Checklist for papers

- Version and full run signature.
- Data hashes and corpus counts.
- Exposure settings, thresholds, bootstrap settings.
- Corpus scores with intervals and metric settings.
- TM baseline and TM gain.
- Exposure summaries with defined and undefined counts; PairLeak.
- Bin and clean subset scores and counts.
- ExposureGap, comparisons, p-values, warnings.

## Common mistakes

- Saying that high exposure proves memorization.
- Saying that low exposure proves clean data.
- Calling the clean score uncontaminated.
- Describing default thresholds as validated.
- Mixing 0.x and 1.0 scores, or comparing exposure across scripts as equal.
- Dropping undefined segments or hiding the clean subset size.
- Treating a p-value as the probability that one system is better.
- Sharing an index, cache, or TM output without permission. These can contain
  training text that a community controls.
