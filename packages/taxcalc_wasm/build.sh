#!/usr/bin/env bash
# Build dist/taxcalc.wasm from the Rust source (taxcalc_core.rs is included by path). Needs rustup with the
# wasm32-unknown-unknown target; no other tool (no wasm-bindgen, no wasm-opt).
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true
cargo build --release --locked --target wasm32-unknown-unknown
mkdir -p dist
cp target/wasm32-unknown-unknown/release/taxcalc_wasm.wasm dist/taxcalc.wasm
ls -l dist/taxcalc.wasm
