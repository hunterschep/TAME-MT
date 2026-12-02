# Method

This page defines every value TAME-MT reports. The code and tests follow it.

## Inputs

TAME-MT compares a test set with the training data of an MT system. Files are UTF-8
text with one segment per line. Names ending in `.gz` are read as gzip.

- Only a line feed ends a line. One carriage return before it is removed. Any other
  carriage return is part of the line.
- One byte-order mark at the start of a file is removed.
- A final line feed does not start another line.
- Invalid UTF-8 or gzip data is an error.

## Normalization

Exposure uses normalized text. Corpus metrics such as BLEU use the original text.
TAME-MT applies these steps in order:

1. Apply Unicode NFKC.
2. Optional `punct`: replace `‘ ’ ‚ ‛` with `'`, `“ ” „ ‟` with `"`, and U+2010
   through U+2015 with `-`.
3. Optional `lower`: apply full Unicode case folding, then NFKC. Do both twice.
4. Optional `diacritics`: apply NFD, remove nonspacing marks (category Mn), then apply
   NFKC. In some scripts these marks are vowels, so check the effect first.
5. Replace each run of Unicode `White_Space` characters with one space and trim the ends.

A line is **blank** if nothing is left. Unicode data comes from a pinned library, not
from Python, so the Python version does not change results. Every report records the
Unicode version.

## Similarity

`G(a)` is the set of character n-grams in a normalized line. The default orders are 3,
4 and 5, and orders from 1 to 6 are supported. Characters are Unicode code points. If
a line is shorter than the smallest order, the whole line is its only n-gram.

Similarity is the Jaccard index:

$$\mathrm{sim}(a, b) = \frac{|G(a) \cap G(b)|}{|G(a) \cup G(b)|}$$

A score of 1 does not always mean identical text, because different lines can have
the same n-grams. An **exact** match also requires identical normalized text, checked
with 128-bit BLAKE3 fingerprints.

## Exposure

Training row `j` has source `u_j` and target `v_j`. Test segment `i` has source `x_i`
and references `r_ik`. Every maximum covers all training rows:

$$E^{src}_i = \max_j \mathrm{sim}(x_i, u_j)$$

$$E^{tgt}_i = \max_{j,k} \mathrm{sim}(r_{ik}, v_j)$$

$$E^{pair}_i = \max_{j,k} \min(\mathrm{sim}(x_i, u_j), \mathrm{sim}(r_{ik}, v_j))$$

**Pair exposure** is high only if a single training row is close on both sides. The
search is exact: it has no candidate limit and no approximate mode.

- Ties go to an exact match, then the lowest row, then the lowest reference. An exact
  pair needs both sides to match with the same row and reference.
- A score of 0 has no row and uses reference 0.
- Blank training lines never match, and blank references are ignored.
- Source exposure is undefined if the test source is blank. Target exposure is
  undefined without training targets or a nonblank reference. Pair exposure is
  undefined if either one is undefined.
- Undefined is not zero. Undefined segments are counted separately and left out of
  exposure summaries.

Pair exposure is never higher than source or target exposure. An exact pair always
scores 1.

## Summaries

For the source, target and pair, reports give the mean, median and 95th percentile of
the defined segments. Percentiles use linear interpolation. Reports also give the
share of exact matches and the share at or above each leak threshold. For pairs, that
share is **PairLeak@t**.

Each segment with a defined source belongs to one bin:

| Bin | Rule |
| --- | --- |
| `exact` | The normalized source is identical to a training source |
| `near` | Not exact, and source exposure is at least 0.7 |
| `medium` | Not exact, and source exposure is at least 0.3 but below 0.7 |
| `far` | Not exact, and source exposure is below 0.3 |

The **clean** subset has every segment except those with pair exposure at or above
the clean threshold (0.85 by default). Segments with undefined pair exposure stay in.
Removing leaked segments also changes which content is tested, so always report how
many segments remain. The clean score does not estimate an uncontaminated score.

The default thresholds are conventions. Report them with the results.

## Translation-memory baseline

For each test source, the translation-memory (TM) output is the original target line
from the best source row. It is empty if source exposure is 0 or undefined. References
never affect it. **TM gain** is the system score minus the TM score.

## Quality scores

BLEU and chrF come from SacreBLEU and use every segment, including blank ones.
`chrf` is chrF2, SacreBLEU's default. `chrf++` is chrF2++, which also uses word
1-grams and 2-grams. Group scores come from summed segment statistics, so they match
SacreBLEU run on that group alone.

You can also import one score per segment from another metric. TAME-MT reports the
mean. TM gain for that metric also needs scores for the TM output.

**ExposureGap** is the near-bin score minus the far-bin score. It describes two
different sets of segments, which can also differ in length, topic and difficulty. It
does not measure memorization or generalization by itself.

## Uncertainty

Intervals are percentile bootstrap intervals over test segments, with 1,000 samples
and 95% confidence by default. TM gain and system comparisons use the same resampled
segments for both outputs. ExposureGap resamples its two bins independently. The
intervals only cover the choice of test segments. They do not cover training runs,
references or corpora, and they assume segments are independent. Related segments,
such as lines from one document, can make the intervals too narrow.

Each later system is compared with the first one using a paired approximate
randomization test. Its two-sided p-value is `(c + 1) / (n + 1)`, where `c` is how many
of the `n` random swaps give a difference at least as large as the observed one.
P-values are not corrected for multiple comparisons.

Groups with fewer than 30 segments are marked, because their scores are unstable.

## Signature

The signature lists every setting that can change a value, at full precision, along
with the TAME-MT version, Unicode version and SacreBLEU signatures. Fresh, indexed and
cached runs with the same settings have the same signature. Data hashes are separate.

## Limits

- Similarity is based on spelling. It misses paraphrases and can overrate shared
  templates and names.
- Scores from different languages or scripts may not be comparable, because n-grams
  hold different amounts of information.
- High exposure shows overlap. It does not prove that a model memorized anything. Low
  exposure does not prove that a test set is clean, because it only covers the
  training data you provide.

## Related work

[Knowles and Littell (2022)](https://aclanthology.org/2022.lrec-1.728) proposed
translation-memory baselines for low-resource MT. They also compared MT and TM output
for individual sentences by source similarity. TAME-MT builds on both ideas.
[Kocyigit et al. (2025)](https://arxiv.org/abs/2501.18771) deliberately contaminated
LLM training data. Contamination with both the source and target raised scores by up
to 30 BLEU. Source-only and target-only contamination did not raise scores
consistently. That is one reason TAME-MT reports exposure for the pair as well as each
side. Their results do not validate TAME-MT's scores or thresholds.
