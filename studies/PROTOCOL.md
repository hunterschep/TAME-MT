# Study A protocol: finding planted leaks

Written on 2026-12-02, before any study code ran or any result was seen. Changes after
that date are listed at the end with the reason.

## Question

When training data contains copies of test pairs, some edited, does TAME-MT's pair
exposure find them better than simpler methods? And does it avoid flagging training
rows that copy only one side of a test pair?

## Data

OPUS-100 v1.0 (public), four pairs with different scripts: de-en, ar-en, en-hi and
en-tr. The tarballs are downloaded from the official OPUS mirror and checked against
SHA-256 hashes stored in the study code. For each pair:

- Training: the first 200,000 rows of the train split.
- Test: the 2,000-row test split.
- Before planting, drop test segments whose normalized source or reference exactly
  matches any training source or target. Natural near duplicates may remain. They
  affect every method in the same way, and the count of dropped segments is reported.

## Planting

Each run uses one seed. There are 3 seeds per pair (12 runs). For each kept test
segment, draw one case with these probabilities:

| Case | Prob. | Label | What is added to training |
| --- | --- | --- | --- |
| `pair` | 0.20 | leak | The source and reference, both edited at rate `e` |
| `embedded` | 0.05 | leak | The pair appended to a random training row, on both sides |
| `source_only` | 0.10 | clean | The edited source with a random training target |
| `target_only` | 0.10 | clean | A random training source with the edited reference |
| `none` | 0.55 | clean | Nothing |

The edit rate `e` is drawn uniformly from 0, 0.05, 0.1, 0.2, 0.3 and 0.5. Editing visits
each word and, with probability `e`, deletes it, replaces it with a random word from
the same side of the training data, or swaps it with the next word (equal chances).
Added rows go to random positions. Each run writes its planted rows and labels so they
can be checked.

Test segments are split by position into a tuning half (even) and a reporting half
(odd). Everything below is reported on the reporting half unless it says otherwise.

## Methods

Every method gives one score per test segment. Higher means more likely leaked.

1. **TAME pair**: pair exposure with default settings (orders 3-5, NFKC).
2. **TAME source**: source exposure only.
3. **Exact pair**: 1 if the normalized source and reference appear together in one
   training row, else 0. This is standard deduplication.
4. **Exact source**: 1 if the normalized source appears in training, else 0.
5. **Word 4-gram overlap**: for each side, the share of the test line's word 4-grams
   found anywhere in that side of training (lines with fewer than 4 words use their
   longest available n-gram order). The score is the smaller of the two shares.
6. **Character 5-gram overlap**: the same, using character 5-grams of normalized text.

Methods 5 and 6 ignore which training row a match came from. Comparing them with
TAME pair shows what requiring one row to match both sides is worth.

## Measures

- **AUPRC** (average precision) of leak vs clean, per pair and seed, with a 95%
  bootstrap interval over test segments (1,000 samples).
- **Recall** of each leak case and **flag rate** of each clean case at 0.7, 0.85 and
  0.95, for methods with graded scores.
- **Recall by edit rate** at the default 0.85 threshold.
- **Recall by length**: three bins of test source length in characters, split at the
  tertiles of each pair's kept test sources.
- **Tuned threshold**: on the tuning half, the threshold with the best F1 for each
  method, pair and seed. Report it and its F1 on the reporting half.

## Hypotheses and what counts as failure

- **H1.** TAME pair has a higher AUPRC than exact pair and exact source on every
  language pair. Fails if not, on any language pair (mean over seeds).
- **H2.** TAME pair flags fewer `source_only` and `target_only` segments than word and
  character overlap, at the threshold where each method reaches 0.9 recall on the
  tuning half. Fails if either overlap method flags as few or fewer on any language pair.
- **H3.** At 0.85, TAME pair finds every `pair` leak with `e = 0`, at least 90% of those
  with `e <= 0.1`, and flags under 1% of `none` segments. Fails if any part misses on
  any language pair.
- **H4.** The tuned TAME pair threshold is within 0.1 of 0.85 for every language pair.
  Fails otherwise.

Expected weakness, reported but not tested: `embedded` leaks will often score low,
because Jaccard similarity drops when the training row is much longer than the test
line.

## What happens after results

- Results are reported in full in `studies/RESULTS.md`, including failures.
- If a simpler method's mean AUPRC is within 0.02 of TAME pair on every language pair,
  the README and method page say so and narrow the claim.
- If H2 fails, the docs stop claiming that pair exposure separates one-sided overlap
  better than bag-of-n-gram checks.
- If H3 or H4 fails, the default thresholds stay labeled as conventions and the docs
  give the measured recall and flag rates instead.
- No settings, seeds, cases or methods change after results are seen. A bug fix
  reruns everything and is listed below.

## Reproducing

`python studies/run.py` downloads the data, plants the leaks, runs all methods and
writes `studies/results/` and `studies/RESULTS.md`. It needs the `study` dependency
group and about 2 GB of disk.

## Study B (not part of 1.0)

Study B asks whether exposure predicts score gains from contamination, using small MT
models trained with 0, 1, 5, 10 and 25% of test pairs added, with several seeds. It
needs GPUs and has not run. TAME-MT 1.0 makes no claims about MT quality gains.

## Changes after 2026-12-02

None yet.
