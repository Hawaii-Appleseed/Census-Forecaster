# taxcalc_wasm: the simulator's tax and response arithmetic on WebAssembly

The tax simulator (`site/tax-simulator/`) and the two household calculators (`site/afford/`, `site/tax-receipt/`) do
their tax and behavioural-response arithmetic in one Rust implementation, the one the Python model's opt-in Rust engine
also runs:

- `packages/units_rs/rust/taxcalc_core.rs`: `TaxCalculator.unit_liabilities` (brackets, the capital-gains alternative
  tax, deductions, exemptions, the credits).
- `packages/units_rs/rust/response_core.rs`: `apply_behavioral_response` (ETI, migration, capital-gains realization).
- `src/lib.rs`, `src/score.rs` here: the C ABI over linear memory, `prepareSystem`'s arithmetic, the household
  calculator, and what only the site does (revenue and distribution totals, the migration phase-in over the scored
  years). Both core files are included by path, unchanged. No dependencies (no wasm-bindgen, no wasm-opt).

`site/assets/simulator/taxcalc.js` moves data across the boundary; `kernel.js` keeps what is not arithmetic.

## What moved, what stayed JS

| Rust / WebAssembly | JavaScript (`kernel.js`, `taxcalc.js`, `plan.js`, `app.js`, `worker.js`) |
|---|---|
| `prepareSystem`'s arithmetic (decimal rates, tax at each floor, alternative-tax floor, food/excise ceilings) | the system buffer layout (a loop over the plain system) |
| `unitTax`, `unitNetTaxes`, `credits`, `householdTax` (incl. the care credit on a household's own spending) | spec parsing and validation in the model's error words, `resolveSpec`, `creditChanges` (lookups), `federalEitc` |
| `behave` (ETI, migration with its phase-in over the years, realization), `scoreYear`, `distribution` | `decodePopulation`, `unitArrays` and `gainsClasses` (picking the scenario's arrays; one `min(1, share x k)`) |
| the revenue and group totals | `score`'s loop over scenarios and years, which calls `scoreYear` once per pair; the names of the result's fields |

`unitArrays` stayed JS on purpose: moving it, and so `score` into a single call, needs the 6.3 MB population resident
in wasm memory as well as in JS. It has no tax arithmetic and the Python model's own function of the same name is the
reference for it (`kernel.test.mjs`).

## Build and keep in sync

```bash
packages/taxcalc_wasm/build.sh           # build; writes site/assets/simulator/{taxcalc.<sha8>.wasm, taxcalc_file.js, taxcalc_build.json}
packages/taxcalc_wasm/build.sh --verify  # no Rust: the committed files agree with each other and with the sources
packages/taxcalc_wasm/build.sh --check   # --verify, then rebuild and compare the bytes
cargo test --locked --manifest-path packages/taxcalc_wasm/Cargo.toml
```

The binary is committed, so Pages needs no Rust. It is built by `rustc` 1.94.1 (`rust-toolchain.toml`, installed by
`build.sh`), `--locked`, with source paths remapped and no debug info. Three things keep it from being paired with the
wrong JS or the wrong source:

1. **Name.** The file is `taxcalc.<first 8 hex of its sha256>.wasm`. `taxcalc.js` learns the name only from
   `taxcalc_file.js` (generated), and `abi_version()` is checked on load. A cached or stale wrapper asks for a file that
   either is the binary it was built with or does not exist (the load then fails in words, below).
2. **Source hash.** `taxcalc_build.json` records the sha256 of the crate, the two shared core files, `Cargo.lock`, the
   toolchain file and `build.sh`. `build.sh --verify` (the smoke job, no Rust) fails if any of them changed without a
   rebuilt binary, and if the `.wasm` is not the bytes the JSON names or is not named by them.
3. **Rebuild.** The `rust-engine` job rebuilds with the pinned toolchain and fails unless the bytes equal the committed
   file (`BYTE_IDENTICAL=1`). Tested: the build is byte-identical on macOS arm64 (at two different checkout paths) and
   on the Linux x86_64 CI runner, whose default `stable` is a different compiler (1.100.1) from the pinned one (1.94.1).
   If a future toolchain bump or host ever breaks that, set `BYTE_IDENTICAL` to 0 for the job: the source hash (1 and 2)
   and the tests below, which run the committed binary against the Python golden file, still bind the binary to its
   source and its numbers to the model, and the job says in its log that the bytes differed.

What is guaranteed in every case: the committed binary is the one the page loads, `build.sh --verify` ties it to the
sources it claims, and `tests/simulator` (run in the smoke job on the committed binary) ties its numbers to the Python
model. wasm arithmetic is IEEE and its `pow`/`exp` are compiled in, so the binary gives the same results on every
browser and CPU; the JS engines' `Math.pow`/`Math.exp` no longer enter into it.

A change to `taxcalc_core.rs`, `response_core.rs`, this crate or `build.sh` therefore needs `build.sh` and the new files
committed; `tax_modeler.simulator.web.engine_source` folds `kernel.js`, `taxcalc.js` and the binary into the simulator's
`model_version`, so a new binary also needs `scripts/build_simulator_population.py --from-saved` (share links made before
carry the old version and say the numbers may have moved).

## Loading

`kernel.js` exports `initKernel()`. The worker awaits it with the population; each page awaits it before showing a form
or a number (the household calculators call `householdTax` synchronously afterwards). A failed load gives a
`TaxEngineError`: `could not load the tax engine (taxcalc.<hash>.wasm): <reason>`, shown in each page's own error style
(the simulator's "could not start" line with its fallback table; the receipt's and calculator's message lines).
URLs are relative to `taxcalc.js` (`new URL(WASM_FILE, import.meta.url)`), so they hold under `/Census-Forecaster/`.
A server that does not send `application/wasm` still works: the same bytes are instantiated from memory.

## Phase 3b measurements (M-series Mac, Chromium 145 / Node 24)

| | before (kernel.js) | after |
|---|---|---|
| a full `score`, as the worker runs it (`top_rate_14`; 3 scenarios, 5 years, one distribution year), Chromium median | 172 ms | 111 ms |
| same, Node, first call / median | 187 / 161 ms | 130 / 106 ms |
| simulator JS and wasm, gzip -9 | 34.3 KB (kernel.js 12.2) | 73.5 KB (kernel.js 7.9, taxcalc.js 6.1, wasm 37.0) |
| simulator page, all assets, gzip where compressible | 2,714,537 B | 2,753,772 B (+1.4%) |
| compile + instantiate | none | about 8 ms in Node, inside the page's load |

The tax passes were two thirds of a `score`; moving them and the response to Rust took it from 160 to 105 ms, not an
order of magnitude: V8 already JIT-compiled the JS loops well, and the Rust per-unit work (binary searches, Python's NaN
rules) is not vectorised. The calculators call the engine once per household; the break-even search (800 households)
reuses the prepared system.

## Accuracy against the retired JS (recorded before it was deleted)

New `score` against the old `kernel.js` for every golden case, preset and golden spec (99 plans) in all scenarios and
years with a distribution for every year: 8,910 revenue figures, **largest relative difference 1.1e-11** (summation order:
the Rust sums are numpy's pairwise, the JS ones sequential; 2,310 are bit-identical); 69,300 distribution figures,
bit-identical; 963,024 per-unit net taxes, bit-identical; 6,635,520 household results over a 2.2 million-household grid
(40 systems, every status, 0 to 11 dependents, incomes at every threshold, gains, itemizing, care on and off its own
spending), bit-identical. Against the Python golden file the tests use the same tolerances as before (1e-6 on totals,
1e-9 per unit); the per-unit golden values (34,632) agree to 0.

## Retiring the JS comparison: what that cost, what replaces it

The old parity test compared wasm to `kernel.js` unit by unit over every system, year and scenario, and over 1.37 million
edge-value units. With the JS arithmetic gone that comparison cannot exist. What covers it now: the Python golden file
(`tests/simulator/golden.json.gz`: revenue, distribution, per-unit and household values) run through the wasm path by
`kernel.test.mjs`, `accounting.test.mjs` and `capital_gains.test.mjs`; `engine.test.mjs`, which checks 455,280
edge-value units against a plain reference for the tax before credits written in the test, checks the household
calculator's care paths against the population path, and covers non-finite incomes and load failures; and the Python
tests of the same Rust core (`test_rust_taxcalc.py`, `test_rust_response.py`, bit-identical to Python, 1000 fuzz
examples in CI). Lost: a unit-by-unit reference on edge values for the credits (they are covered by the golden file's
34,632 units and 800 households, and by the core's fuzz against Python, not by an independent edge grid).

## Non-finite income

For an infinite `agi` the statute path computes `income * share = Infinity * 0 = NaN`, and the Rust kernel leaves the
credits of any non-finite row to its caller. The household calculator returns `NaN` for credits and net there so a wrong
number cannot pass for a right one (the old JS returned numbers); `householdTax` refuses a `NaN` input outright. The
population decoder's test asserts every unit's income is finite, and the scoring functions fail rather than return a
total over such a row.

## Not done

Care and renters credits stay precomputed in the population (`care_exp_<year>`, `rent_ex`): moving the real Rust care
path onto the site needs `children` and `earned` columns in `population.bin` (a format bump), which this step does not
make. The system buffer therefore builds the care tables in three modes (see `src/lib.rs`).
