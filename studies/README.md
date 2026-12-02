# Study A: finding planted leaks

Study A tests whether pair exposure finds copies of test pairs planted in real
training data better than simpler checks. The plan, hypotheses and failure rules in
[PROTOCOL.md](PROTOCOL.md) were committed before any code ran. The full tables are in
[RESULTS.md](RESULTS.md).

Run it with:

```bash
uv sync --group study
uv run python studies/run.py
```

It downloads about 180 MB of OPUS-100 data into `studies/data/` and takes about 2 minutes.

## Conclusions

The study uses synthetic leaks
in real OPUS-100 data, so it says how well each method finds copies of a known kind.
It says nothing about how much a leak changes MT scores (Study B).

- **H1 passed.** TAME pair ranks leaks better than exact deduplication on every
  language pair (AUPRC 0.77 to 0.88 against 0.44 to 0.47). Exact matching misses any
  copy with even one changed word.
- **H2 passed, with a caveat.** Requiring one training row to match both sides keeps
  one-sided copies from being flagged. To reach 0.9 recall, TAME pair flags 11% to 29%
  of one-sided copies. Word and character overlap only reach 0.9 recall by flagging
  everything. They are weak baselines for this test, so the result shows that bag-of-n-gram
  checks cannot separate one-sided copies, not that TAME pair does it perfectly.
- **H3 failed.** At 0.85, TAME pair finds every unedited copy and flags under 1% of
  untouched segments, but finds only 61% to 67% of copies at edit rate 0.05 and 31% to
  38% at 0.1. OPUS-100 test lines are short, so one changed word moves a line well
  below 0.85. **PairLeak@0.85 counts near-verbatim copies. It is not a recall-oriented
  leak detector.**
- **H4 failed.** The F1-best threshold is 0.33 to 0.37 on every language pair and is
  stable across seeds. It depends on the mix of edits planted here, so it is not a
  recommended default either. Thresholds stay labeled as conventions.
- **Embedded leaks** (a test pair inside a longer training row) are mostly missed at
  0.85 (2% to 11%), as expected for Jaccard similarity. Word 4-gram overlap finds all
  of them. A containment score would catch this case and is left for future work.
- Character 5-gram overlap over all of training flags 79% to 89% of untouched segments
  at 0.85, so it is not usable as a leak check at this training size.

The results are close across the four language pairs and three scripts, and segment
length changes recall only a little.
