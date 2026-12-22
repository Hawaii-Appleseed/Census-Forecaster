#!/usr/bin/env bash
# Build the tax engine the site loads and install it next to the JS that loads it.
#
#   packages/taxcalc_wasm/build.sh            build, then write into site/assets/simulator/:
#                                               taxcalc.<sha8>.wasm   the binary, named by a hash of its bytes
#                                               taxcalc_file.js       `export const WASM_FILE = "taxcalc.<sha8>.wasm"`,
#                                                                     the only place taxcalc.js learns the name from
#                                               taxcalc_build.json    the binary's and the sources' hashes, the compiler
#   packages/taxcalc_wasm/build.sh --verify   no Rust needed: fail unless the committed files are consistent with each other
#                                             and with the sources (checks 1 to 3 below)
#   packages/taxcalc_wasm/build.sh --check    --verify, then rebuild into a temp dir and compare the bytes (check 4)
#
# What the checks guarantee (and what they do not):
#   1. source hash: the committed taxcalc_build.json was written from exactly these sources (the crate, the two shared
#      core files it includes, Cargo.lock, the pinned toolchain file and this script). Always enforced.
#   2. the binary is the file taxcalc_build.json names (its sha256), is named by the first 8 hex digits of it, and is the
#      only taxcalc.*.wasm; taxcalc_file.js, the one place the JS wrapper learns the name from, names it.
#   3. (with 1 and 2: a changed source without a rebuilt binary, or a hand-edited binary, fails here without Rust.)
#   4. byte identity: this machine's rebuild equals the committed file, byte for byte. Enforced when BYTE_IDENTICAL=1
#      (CI sets it). The build is made reproducible (pinned compiler, --locked, source paths remapped, no debug info),
#      but a different host (macOS arm64 against Linux x86) can still produce other bytes, so by default a mismatch is
#      reported and not fatal, and the source hash plus the parity tests (tests/taxcalc_wasm, tests/simulator, which
#      run the committed binary against the golden file) are what tie the binary to the source.
#
# Needs rustup (the toolchain in rust-toolchain.toml is installed on first use); no other tool.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SITE="$REPO/site/assets/simulator"
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"

sha256() { shasum -a 256 "$@" | cut -d' ' -f1; }

source_hash() {
  (cd "$REPO" && {
    ls packages/taxcalc_wasm/Cargo.toml packages/taxcalc_wasm/Cargo.lock packages/taxcalc_wasm/rust-toolchain.toml \
       packages/taxcalc_wasm/build.sh packages/taxcalc_wasm/src/*.rs \
       packages/units_rs/rust/taxcalc_core.rs packages/units_rs/rust/response_core.rs | LC_ALL=C sort |
      while read -r f; do printf '%s %s\n' "$(sha256 "$f")" "$f"; done
  } | shasum -a 256 | cut -d' ' -f1)
}

# Build into $1; prints nothing. A reproducible build: the compiler is pinned by rust-toolchain.toml, dependencies by
# Cargo.lock, and the absolute paths that panic messages embed are remapped.
build_into() {
  local out="$1" target_dir sysroot
  cd "$HERE"
  rustup toolchain install >/dev/null 2>&1
  sysroot="$(rustc --print sysroot)"
  target_dir="$(mktemp -d)"
  RUSTFLAGS="--remap-path-prefix=$REPO=/repo --remap-path-prefix=$sysroot=/rustc --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo" \
    CARGO_TARGET_DIR="$target_dir" CARGO_INCREMENTAL=0 \
    cargo build --release --locked --target wasm32-unknown-unknown >&2
  cp "$target_dir/wasm32-unknown-unknown/release/taxcalc_wasm.wasm" "$out"
  rm -rf "$target_dir"
}

write_json() {   # wasm_name wasm_sha source_sha rustc
  printf '{\n  "wasm": "%s",\n  "wasm_sha256": "%s",\n  "source_sha256": "%s",\n  "rustc": "%s"\n}\n' "$1" "$2" "$3" "$4"
}

rustc_version() { (cd "$HERE" && rustc --version); }

field() { sed -n "s/.*\"$1\": \"\(.*\)\".*/\1/p" "$SITE/taxcalc_build.json"; }

# Checks 1 and 2; sets $status.
verify() {
  status=0
  [ -f "$SITE/taxcalc_build.json" ] || { echo "FAIL: $SITE/taxcalc_build.json is missing"; status=1; return; }
  local src wasm file sha
  src="$(source_hash)"; wasm="$(field wasm)"; file="$SITE/$wasm"
  if [ "$(field source_sha256)" = "$src" ]; then
    echo "ok: the committed artifact was built from these sources ($src)"
  else
    echo "FAIL: sources changed since the committed artifact was built (committed $(field source_sha256), now $src): run packages/taxcalc_wasm/build.sh and commit the result"
    status=1
  fi
  if [ -f "$file" ] && sha="$(sha256 "$file")" && [ "$sha" = "$(field wasm_sha256)" ] && [ "$wasm" = "taxcalc.${sha:0:8}.wasm" ]; then
    echo "ok: $wasm is the file taxcalc_build.json names, and is named by its bytes"
  else
    echo "FAIL: $wasm is missing, is not the bytes taxcalc_build.json names, or is not named by them"
    status=1
  fi
  if grep -q "WASM_FILE = \"$wasm\"" "$SITE/taxcalc_file.js"; then
    echo "ok: taxcalc_file.js loads $wasm"
  else
    echo "FAIL: taxcalc_file.js does not name $wasm"
    status=1
  fi
  if [ "$(ls "$SITE"/taxcalc.*.wasm | wc -l | tr -d ' ')" != "1" ]; then
    echo "FAIL: more than one taxcalc.*.wasm in $SITE"
    status=1
  fi
}

if [ "${1:-}" = "--verify" ]; then
  verify
  exit $status
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
build_into "$TMP/taxcalc.wasm"
WASM_SHA="$(sha256 "$TMP/taxcalc.wasm")"
NAME="taxcalc.${WASM_SHA:0:8}.wasm"
SRC_SHA="$(source_hash)"
RUSTC="$(rustc_version)"

if [ "${1:-}" = "--check" ]; then
  verify
  if [ "$WASM_SHA" = "$(field wasm_sha256)" ]; then
    echo "ok: rebuilt bytes are identical to the committed file ($WASM_SHA) on $(uname -sm), $RUSTC"
  elif [ "${BYTE_IDENTICAL:-0}" = "1" ]; then
    echo "FAIL: rebuilt bytes differ from the committed file (committed $(field wasm_sha256), rebuilt $WASM_SHA) on $(uname -sm), $RUSTC"
    status=1
  else
    echo "note: rebuilt bytes differ from the committed file on $(uname -sm) (committed $(field wasm_sha256), rebuilt $WASM_SHA); not enforced here"
  fi
  exit $status
fi

mkdir -p "$SITE"
for old in "$SITE"/taxcalc.*.wasm; do [ -e "$old" ] && [ "$(basename "$old")" != "$NAME" ] && rm "$old"; done
cp "$TMP/taxcalc.wasm" "$SITE/$NAME"
printf '// Generated by packages/taxcalc_wasm/build.sh: the binary this wrapper belongs to, named by a hash of its bytes.\nexport const WASM_FILE = "%s";\n' "$NAME" > "$SITE/taxcalc_file.js"
write_json "$NAME" "$WASM_SHA" "$SRC_SHA" "$RUSTC" > "$SITE/taxcalc_build.json"
ls -l "$SITE/$NAME"
