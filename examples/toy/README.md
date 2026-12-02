# Toy example

This corpus has four training pairs and four test segments. The test set covers
an exact training pair, a near source match, and two far segments.

```bash
tame-mt score \
  --train-src examples/toy/train.src \
  --train-tgt examples/toy/train.tgt \
  --test-src examples/toy/test.src \
  --ref examples/toy/test.ref \
  --hyp examples/toy/hyp.out
```

The report shows one segment in exact, one in near, none in medium, and two in
far. Most groups are marked unstable. Adding `--tm-out` or `--cache-out` writes
training text.

`baseline.out` is a weaker output, used in the quickstart to compare two systems.
