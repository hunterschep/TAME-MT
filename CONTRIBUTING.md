# Contributing

TAME-MT is a small, deterministic tool with two runtime dependencies, NumPy and
SacreBLEU. Keep it that way.

## Setup

```bash
uv sync
uv run maturin develop
uv run tame-mt doctor
```

`uv sync` installs the development group. `maturin develop` builds the Rust
extension into the environment. Run every check with:

```bash
uv run scripts/check.sh
```

Use `scripts/check.sh rust` or `scripts/check.sh python` for one half. The script
runs cargo fmt, clippy, cargo test, ruff format, ruff check, mypy, and pytest. CI
runs the same checks.

## Changing a result

Any change that can change a reported value needs three things:

1. An update to `docs/method.md`.
2. A test that fails before the change.
3. A `CHANGELOG.md` entry.

This covers normalization, similarity, bins, thresholds, metrics, intervals, and
signature fields. If you are unsure, treat the change as one that affects results.

## Review

Keep changes focused and public signatures stable. Explain new behavior in the
method page. Test error paths as well as normal ones. Do not add runtime
dependencies or network access. A change is ready when `scripts/check.sh` passes
and the docs match the code.

## Quality runs

Mutation testing and fuzzing can use all of a computer's memory. Run them with
the `quality.yml` workflow, not on a personal computer.

## Release

1. Update the version in `Cargo.toml`, `CHANGELOG.md`, and `CITATION.cff`.
2. Run `scripts/check.sh`.
3. Commit, tag `vX.Y.Z`, and push the tag. A prerelease tag uses the Python
   version, such as `v1.0.0rc1`.
4. Wait for the Release workflow. It builds and tests every file once.
5. Approve the `pypi` environment. The workflow publishes those same files.

If publishing fails, rerun only the failed job. Never rebuild the files by hand.
