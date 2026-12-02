#!/usr/bin/env bash
# Run every check, or only one part: scripts/check.sh [rust|python]
set -euo pipefail
cd "$(dirname "$0")/.."
part="${1:-all}"
if [[ "$part" != python ]]; then
  cargo fmt --all --check
  cargo clippy --workspace --all-targets --locked -- -D warnings
  cargo test -p tame-core --locked
fi
if [[ "$part" != rust ]]; then
  ruff format --check .
  ruff check .
  mypy
  pytest
fi
