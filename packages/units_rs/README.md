# units_rs — Rust engine for the per-household tax-unit rules

The rules of `tax_modeler.units` that run once per household (dependents and claimants, joint and separate filers,
single and head-of-household units, income components, hybrid and replicate weights, dependent details), in Rust with
PyO3. **The units are identical to the Python engine's**, down to dtypes and the `repr` of every object column; the
Python engine stays the reference and the oracle. The motive is memory (rayon threads in one process instead of forked
workers) and a compiled core that a Rust tax calculator can join later.

Rust does only the rules. Input validation, `_preprocess_data`, `_optimize_dataframe_dtypes`, the overcounting fixes
and the tenure/rent merges stay in Python (`tax_modeler/units/rust_engine.py` is the glue).

## Use

```bash
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"        # rustup via Homebrew
uv pip install maturin
(cd packages/units_rs && VIRTUAL_ENV=../../.venv ../../.venv/bin/maturin develop --release)   # or: uv pip install ./packages/units_rs
python chain/....py                          # rust is the default; CF_UNITS_ENGINE=python CF_TAX_ENGINE=python for Python
```

`scripts/new_worktree.py` installs it when cargo is on the machine, and `scripts/publish.py` refuses to run without it: the
published figures use its fixed-order rake.

`uv sync` removes packages that are not in the lock; use `uv sync --inexact`, or reinstall afterwards. The crate is
deliberately **not** a uv workspace member: `uv sync --all-packages` (what `scripts/new_worktree.py` and CI run) would
then need a Rust toolchain on every machine. Sources are in `rust/`, not `src/`, so the cache fingerprint
(`common.fingerprint` hashes every non-Python file under `packages/*/src`) is not touched by a crate edit; with
the Rust engine (the default) the units-cache code key (`tax_modeler.artifacts.construction_code_key`) covers `rust/` and
`Cargo.toml` as well, and with `CF_UNITS_ENGINE=python` it does not.

`build.rs` stamps the build with a hash of its sources. If that is not the checkout's (`tax_modeler.rust_ext`), both engines
warn and run Python and `publish.py` refuses: rebuild with `uv pip install ./packages/units_rs` after a pull that changes the crate.

If the module is not installed, the build says so once and runs Python. So does a
constructor the port does not read as Python does (`rust_engine.unsupported_reason`): `claimant_assignment="legacy"`,
an ML validator, `MAX_TAX_UNITS_PER_HOUSEHOLD`, an `in_tax_unit` column, columns that are not int64 or float64,
non-string ids.

Threads: the constructor's `num_processes` if given, else cores minus one, capped by `CF_MAX_WORKERS`;
`parallel=False` is one thread. Results come back in household order whatever the thread count.

## Layout

| File | Python counterpart |
|---|---|
| `rust/mt.rs` | CPython's `random.seed(int)` / `random.random()` (MT19937, `init_by_array`, 53-bit float) |
| `rust/deps.rs` | `units/dependencies.py`, `units/claimants.py` (`parent_first`) |
| `rust/hoh.rs` | `units/status/hoh.py` |
| `rust/units.rs` | `TaxUnitConstructor._process_household` and below, `units/income.py` |
| `rust/rake.rs` | `calibration/bounded_raking.py`: fixed-order `Z @ lam`, `A.T @ r`, Gram `A.T @ diag(d) @ Z` and the whole raking solve (`rake_solve`) |
| `rust/lm.rs` | MINPACK `lmder` (qrfac, lmpar, qrsolv) ported, the Levenberg-Marquardt step of the raking solve |
| `rust/taxcalc.rs` | `TaxCalculator.unit_liabilities` and `HawaiiTaxCredits.total_credits_arrays` (see "Tax kernel") |
| `rust/lib.rs` | the PyO3 entry points `build_units` and `unit_liabilities` |

## Tax kernel (`CF_TAX_ENGINE=rust`)

`TaxCalculator.unit_liabilities` (bracket tax with the §235-51(f) capital-gains alternative tax, deductions,
exemptions, and the food/excise, renters, care and renewable-energy credits) in `rust/taxcalc.rs`, same extension,
same optional status: `CF_TAX_ENGINE=python|rust` (default `rust`); with no extension, or one built from
other sources, Python runs and the log says so once. Glue and docs: `tax_modeler/liability/rust_taxcalc.py`.

The boundary is numeric arrays plus a resolved system. `rust_taxcalc.extract(frame)` reads the frame's columns once
(income, status codes, dependents and exemptions with their NaN masks, itemized deduction, capital-gains share, care
inputs, renter exemptions) and serves every system scored on that frame (`unit_liabilities(frame, cfg, arrays=...)`;
`compare_systems` does this). The system is each status's bracket schedule as the calculator caches it (so the cumulative
sums are Python's), standard deductions, the food/excise tables and the care and renters parameters. Rust holds no
statute table. `simulator.systems.system_to_json` is not the boundary: it feeds the browser kernel and refuses the stacked
shortcut, credit scenarios and surcharges, which the forecast path uses.

Output is bit-identical to Python: every operation in Python's order, numpy's NaN rules for `maximum`/`minimum`/`clip`
and `searchsorted` (NaN sorts last), `int()` truncation done in the extraction, `cap_floor`'s `1e-12`, no randomness.
Rows with a non-finite income or tax are the ones Python sends to its scalar credit method; Rust returns their indices
and the glue runs that method on them. Surcharges are not applied, as in Python. The sign of a zero is the one thing not
pinned: numpy chooses it by CPU, so the tests compare it on arm64 only.

Single-threaded for now: a call is about 2 ms on 40,000 units, and the time left is the frame extraction.

## Bounded raking (reproducible weights)

`tax_modeler.calibration.bounded_raking.calibrate` uses this extension when it imports. The three row-sums run in
fixed 256-row chunks combined in index order (so rayon scheduling and thread count cannot change a bit), and the
Levenberg-Marquardt step is a port of MINPACK's `lmder`: scipy's own `lm` step gave different results run to run from
identical residuals and Jacobians on the Mac. Result: the calibrated replicate ratios are bit-identical from run to run.
Without the extension `calibrate` falls back to numpy/BLAS and scipy, with one warning: results then may vary in the
last digits from run to run. The published figures come from the Rust path.

`rake_solve` takes an optional `x0` (start multipliers). The replicate rakes are finished in ratio space
(`calibrate(converge=True)`: an active-set least-squares step on the same fixed-order products), so each replicate's
ratios are its least-squares optimum rather than wherever a capped Levenberg-Marquardt run stopped.

## Quirks mirrored on purpose

Parity first; each of these is a candidate for a separate fix, with the Python engine changed first.

- Four income functions: `dependencies._calculate_income` (PINCP if > 0 else components without DIV; ADJINC is a
  factor when <= 2, else divided by 1e6; <= 0 is 1), `hoh._calculate_income` (components without DIV, only truthy
  values added; ADJINC always / 1e6, 1.0 if not > 0), `income.calculate_person_income` (WAGP, SEMP, INTP, DIV, RETP,
  SSP x 0.85, OIP; ADJINC always / 1e6, 0 means 1e6), `income.extract_person_income_components` (the same ADJINC rule).
  A fixture with `ADJINC = 1.0` therefore gives a unit `income` of about 1e-6 of the wages.
- NaN: `float(x or 0)` lets NaN through; `max(x, 0.1)` keeps a NaN x; `MAR == 1` is false for NaN; NaN PINCP falls
  back to the components; NaN incomes count as 0 in the joint sum; `int()` of NaN or infinity drops the household.
- Ids are person-frame labels (`SERIALNO_SPORDER`, `SPORDER` a float so `..._1.0`) sorted as strings, so `_10` sorts
  before `_2`; the separate-filer seed uses `str(SPORDER)` of each spouse as stored.
- Separate filers: score from income ratio, high/low earner, age, dual earners, non-householder couple, 3+ adults,
  total income; a score of 8+ files separately, 6-7 / 4-5 / 3 draw `random.random()` after
  `random.seed(int(md5(f"{SERIALNO}_{SPORDER1}_{SPORDER2}_mfs_score{score}")[:8], 16))` (the score-3 branch spells
  the tag `mfs_score3`; 6+ boosts the probability by `1 + score / 10`, capped at 0.9).
- Silently dropped households: `WGTP <= 0`, no adult, any exception (the Python engine logs an error and the Rust
  engine reports the same message in `validation_issues`). The first `hh_df` row is used for a duplicated SERIALNO.
- Head-of-household candidates keep the dependents they had when the list was made, so a child can be claimed by two
  units; the two spouses of a separate-filing couple both read their dependents before either unit is made.
- A dependent nobody claimed is appended to the unit that holds its claimant: `num_dependents` and `dependents` change,
  `dependents_details`, `person_weight_sum` and the weights do not.
- `weight_rNN` is numbered by column position among the `WGTPr` columns present, not by the replicate number.
- `_is_unmarried` looks for spouse code 21 only (not 23); HoH's qualifying child tests SCHL >= 16, not SCH; any adult
  is a "parent" of a foster child.
- `secondary_filer_id` exists only on joint units, so its column position depends on whether the first unit is joint.
- `person_weight_sum` is int64 when `PWGTP` is.
- The Python engine reseeds the global `random` module on every separate-filer draw; the Rust engine does not touch it
  (no output depends on that state).

## Tests

`cargo test --manifest-path packages/units_rs/Cargo.toml` (the generator against CPython's values);
`tests/tax_modeler/units/test_rust_engine.py` (fixture, full Hawaii 5-year file, hypothesis households,
`CF_FUZZ_EXAMPLES` sets the volume); `tests/tax_modeler/units/test_units_engine_switch.py` (switch, fallbacks, cache
key); the existing units tests run under both engines (`units_engine` fixture in `tests/tax_modeler/conftest.py`).
The tax kernel: `tests/tax_modeler/test_rust_taxcalc.py` (fixture, hypothesis units with NaN/inf/signed zeros, the full
projected population for every registry and `reforms/*.yaml` system with weighted sums, the simulator's golden,
the switch); `test_cg_alternative`, `test_simulator`, `test_scoring_path_fixes`, `test_determinism` and `test_hi_cdcc*`
run under both engines (`tax_engine` fixture).
`CF_REQUIRE_RUST=1` turns a missing extension into an error instead of deselecting the rust runs (the CI job `rust-engine`).
