# Benchmarks

`run.py` measures reading, building, auditing, saving, opening, opening plus auditing,
verifying, caching, and scoring with and without bootstrap. Each stage runs in its own
child process; `--json-out` adds machine details, versions, data sizes and an audit hash.

## Real data
`python benchmarks/run.py --train-src train.src --train-tgt train.tgt --test-src test.src --ref test.ref --json-out out.json`

The scored system is the reference text; `--train-tgt` is optional.

## Synthetic data

`python benchmarks/run.py --synthetic ROWS` generates deterministic sentence-like
text from a 50,000 word vocabulary with Zipf-like frequencies, varied lengths,
duplicate and near-duplicate rows, and a related target side. No n-gram appears in
every row.

## Publishing

Report published numbers only for real data, with the machine details, versions, data
sizes and audit hash the benchmark prints.
