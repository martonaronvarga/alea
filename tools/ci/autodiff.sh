#!/usr/bin/env bash
set -euo pipefail
# Execute Enzyme lowering; cargo check alone is not an autodiff gate.
rustc --version --verbose
args=(--manifest-path crates/Cargo.toml --release --locked)
cargo test "${args[@]}" -p alkat-autodiff --features std-autodiff --test autodiff --test models --test m14_models --test codegen --test numerical
cargo test "${args[@]}" -p alkat-core --test transforms
# A real downstream build script emits the primal and executes nested Enzyme AD.
cargo test --manifest-path tools/enzyme-conformance/Cargo.toml --release --locked
if [[ "${ALKAT_ENZYME_MEMCHECK:-0}" == 1 ]]; then
  # Enzyme's reverse tape uses libc allocation outside the Rust allocator.
  host=$(rustc -vV | sed -n 's/^host: //p')
  runner="CARGO_TARGET_${host^^}_RUNNER"
  env "${runner//-/_}=valgrind --leak-check=full --show-leak-kinds=definite --errors-for-leak-kinds=definite --error-exitcode=97" \
    cargo test --manifest-path tools/enzyme-conformance/Cargo.toml --release --locked --test generated -- --test-threads=1
fi
cargo test --manifest-path tools/enzyme-conformance/Cargo.toml --release --features faer --test information --locked
cargo test --manifest-path tools/enzyme-conformance/Cargo.toml --release --features faer --example gaussian_uncertainty --locked
cargo run --manifest-path tools/enzyme-conformance/Cargo.toml --release --features faer --example gaussian_uncertainty --locked | python3 tools/enzyme-conformance/python/gaussian_uncertainty.py
python3 -m unittest discover -s tools/enzyme-conformance/python
cargo clippy --manifest-path tools/enzyme-conformance/Cargo.toml --release --all-targets --locked -- -D warnings
cargo clippy --manifest-path tools/enzyme-conformance/Cargo.toml --release --features faer --all-targets --locked -- -D warnings
cargo clippy "${args[@]}" -p alkat-autodiff -p alkat-cli --features alkat-autodiff/std-autodiff,alkat-cli/std-autodiff --all-targets -- -D warnings
cargo run "${args[@]}" -p alkat-cli --features std-autodiff --bin alkat-gradient-check -- all
