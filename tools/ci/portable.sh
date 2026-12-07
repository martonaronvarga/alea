#!/usr/bin/env bash
set -euo pipefail
# Scalar reference surface, no Nix prerequisite. Integration-test fixtures use
# distributions/cubature and therefore require a C compiler on every host.
args=(--manifest-path crates/Cargo.toml --locked)
cargo check "${args[@]}" -p alkat-core -p alkat-math -p alkat-mcmc -p alkat-runtime --lib
cargo test "${args[@]}" -p alkat-math --lib --test metrics --test interpolation
cargo test "${args[@]}" -p alkat-core --test target --test transforms --test density --test capability --test transport
cargo test "${args[@]}" -p alkat-mcmc --test hmc_chain --test nuts_contracts --test rwmh --test adaptation --test warmup --test nuts_warmup --test isokinetic_failures --test static_warmup
cargo test "${args[@]}" -p alkat-runtime --test streaming --test collection --test session
RUSTDOCFLAGS='-D warnings' cargo doc "${args[@]}" -p alkat-core -p alkat-math -p alkat-mcmc -p alkat-runtime --no-deps
