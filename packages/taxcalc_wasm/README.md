# taxcalc_wasm: the tax kernel on WebAssembly

`units_rs/rust/taxcalc_core.rs` (the arithmetic of `TaxCalculator.unit_liabilities`, which the Python model's Rust
engine also runs) compiled to `wasm32-unknown-unknown`, with a plain C ABI over linear memory and a JS wrapper that
takes the site's own data (systems and population as `site/assets/simulator/kernel.js` reads them).

**Phase 3a: built, checked and measured; not wired into the site.** Nothing under `site/` imports this, and the
`.wasm` is not under `site/`. No dependencies (no wasm-bindgen, no wasm-opt), not a uv workspace member.

```bash
packages/taxcalc_wasm/build.sh                 # -> packages/taxcalc_wasm/dist/taxcalc.wasm (gitignored)
node --test tests/taxcalc_wasm/*.test.mjs      # parity with kernel.js and golden.json.gz
node packages/taxcalc_wasm/js/bench.mjs        # sizes and timings, JSON
```

`src/lib.rs` documents the ABI and the system buffer layout; `js/taxcalc.mjs` is `prepareSystem`, `unitTax`,
`unitNetTaxes`, `unitTaxes` (before, credits, net, child care, slow rows) and `householdTax`. `js/bench.html` runs the
measurements in a browser.

## How the two kernels' differences are mapped

- **Capital gains.** kernel.js has only the statutory alternative tax (`capital_gains_rate`, or `"ordinary"`). The
  wasm system is always `cg_alt_tax = statute`, `cap = rate / 100` or none; the Rust "stacked" shortcut is not exposed.
  The statute path also runs on units with no gains; with finite inputs it returns the bracket tax exactly (checked).
- **Care credit.** kernel.js takes each unit's expected expenses precomputed (`care_exp_<year>`, which already applies
  the unit's earned-income limit) and multiplies by the probability of paying and the percentage. Rust computes the
  expenses from the unit's children and earned income, columns the site population does not have. For population
  calls the system is built with unlimited caps and a one-point donor table of probability 1, so Rust's
  `pay * (1 * min(min(inf, inf), earned))` is `pay * care_exp` to the bit, with `care_exp` passed as `earned`. A household's own
  spending uses the same system with the probability of paying fixed at 1. A household without own spending uses
  Rust's own expectation (`children`, no earned limit), which is therefore tested against kernel.js's
  `householdCare`. The real Rust care path on a population needs `children` and `earned` columns in
  `population.bin` (a format change; see the plan).
- **Renters credit.** kernel.js takes `rent_ex` (the renters-credit exemptions) from the population and falls back to
  the exemption count; Rust has the same two inputs. The $50, $30,000 and 0.20 are constants in the wrapper
  (kernel.js has them inline too).
- **Food/excise.** Tables are `[ceiling, amount]` rows with a threshold factor; the wrapper scales the ceilings and
  adds the zero amount past the last, as Rust expects.
- **Nothing else differs**, with one exception, below.

## Result

Compared per unit over the whole site population (40,126 units): 206 distinct systems (every golden case's baseline
and reform in every year, plus every preset), 3 scenarios, 618 passes, 4.96e7 comparisons of before-credit tax, credits and net:
**largest difference 0; every unit bit-identical to kernel.js.** Against the Python model's golden values (34,632 per-unit
values, 800 households): largest relative difference 0 (bit-identical). 1.37 million edge-value units (every bracket,
credit and food/excise boundary, each status, 0 to 6 dependents, gains 0 to all, itemized above the standard
deduction, `rent_ex` null/0/n): bit-identical. Revenue with kernel.js's `behave` and sums but wasm tax passes against the
golden figures: 2,760 figures, largest relative difference 1.1e-11 (summation order against numpy, the same noise
kernel.js has; tolerance 1e-6 as in the existing tests).

**One disagreement (a finding, not tuned away): non-finite income.** For an infinite `agi` the statute path computes
`income * share = Infinity * 0 = NaN` and so a NaN tax where kernel.js skips the alternative tax when there are no gains
and returns Infinity; the Rust kernel leaves credits on any non-finite row to its caller (the Python glue runs a scalar
method there), where kernel.js computes credits from the same formulas, and for `agi = -Infinity` that is a finite
number. The wrapper returns NaN for credits and net on those rows so a wrong number cannot pass for a right one. The population decoder's test already asserts every
unit's income is finite; only the household calculator's input could be non-finite, and the page should refuse it.
Also: the wrapper takes dependents 0 to 255 (the kernel's `u8` column).

## Measurements (M-series Mac, Node 24 / Chrome 159, medians)

| | wasm | kernel.js |
|---|---|---|
| raw | 64,076 B | 38,729 B |
| gzip -9 | 24,471 B | 12,203 B |
| brotli | 20,903 B | 10,831 B |
| load (Node, warm engine) | compile 0.13 ms + instantiate 0.04 ms | import 0.62 ms |
| load (Chrome, localhost, cold) | fetch 3 + compile 0.6-5 + instantiate 0.2-3.7 ms | fetch+parse+eval 2-18 ms |
| `unitNetTaxes`, 40,126 units, steady | 1.8 ms (Node), 1.7 ms (Chrome) | 2.65 ms (Node), 3.0 ms (Chrome) |
| first `unitNetTaxes` call | 4.9 ms (Node cold process), 5.0 ms (Chrome) | 7.5 ms (Node), 6.4-7.8 ms (Chrome) |
| `score` as the worker runs it (top_rate_14, all scenarios and years, one distribution year) | n/a | 187 ms (Node), 188-202 ms (Chrome) |
| the 15 `scoreYear` calls, hybrid with wasm tax passes | 109 ms | 163 ms |

- Of a `score` run, 47 passes of `unitNetTaxes` are about **66-78 percent** of the time (47 x 2.65 ms of 187 ms, Node;
  70-78 percent in Chrome). The rest is `behave`, `unitArrays` and the distribution.
- The wasm pass is 1.5-1.8x faster, not an order of magnitude: V8 already JIT-compiles the JS loop to tight code, and
  the Rust per-unit work (binary searches, Python's NaN rules) is not vectorised. Of the 1.8 ms, 1.68 is the kernel;
  copying the four input columns in and the net column out is 0.04 ms.
- Replacing only the tax passes takes the 15-call revenue loop from 163 ms to 109 ms (1.5x), a whole worker run from
  about 187 ms to about 130 ms. Both are below what a user perceives.

## Plan for the switch

1. **Exports that move:** `prepareSystem` (the buffer builder stays a few lines of JS; the arithmetic is Rust),
   `unitTax`, `unitNetTaxes`, `householdTax`'s arithmetic. Once phase 2 has `behave`, `scoreYear`, `distribution` and
   `score` in the same crate, they move too: that is where the time is (66-78 percent tax passes, the rest behavioural
   response and sums), and only then does one run get much faster than today.
   **Stay JS:** spec parsing and validation (`parseSpec`, `resolveSpec`, `creditChanges`, their model-worded errors),
   `decodePopulation` and the format version, `federalEitc`, `plan.js`, `app.js`, the worker's messaging.
2. **Where it loads:** the worker (score) and the main thread (household calculators in `afford.js`, `receipt.js`,
   `app.js` call `householdTax` synchronously today; with wasm they need an awaited init, or stay on JS until a later step).
   `WebAssembly.instantiateStreaming(fetch(url))`, which `loadTaxcalc(url)` already does.
3. **Fallback:** none beyond the existing error message. `worker.js` already requires `DecompressionStream`
   (Chrome 80, Safari 16.4), which is newer than WebAssembly support everywhere that matters; a JS fallback would keep two
   implementations alive, which is what this is meant to end. If wanted anyway, keep kernel.js's tax functions as the
   fallback and keep the parity test (it already does exactly that comparison).
4. **Build and sync:** the `.wasm` is built from Rust source, never edited. Recommended: commit the built artifact
   next to the other generated site assets and let CI rebuild it (`--locked`, a pinned `rust-toolchain.toml` so the
   bytes are reproducible) and fail on any difference from the committed file; Pages then needs no Rust toolchain. The
   alternative, building it in the Pages workflow, avoids committing a binary but puts Rust into the deploy. This step
   already builds it from source in the `rust-engine` job on every run and runs the parity tests, so a source change that
   moves any number fails CI.
5. **Versioning:** site assets have no cache busting today (plain files, relative imports). Name the file by content
   (`taxcalc.<sha8>.wasm`) and have the wrapper's import carry that name, so the JS and the binary can never be paired
   wrongly; `abi_version()` is already checked at load, and `WEB_FORMAT_VERSION` keeps guarding the population format.
   For the Rust care path the population needs `children` and `earned` columns instead of `care_exp_<year>`
   (a format bump, a larger `population.bin.gz`, and the `care_exp` build step in Python goes away).

**Recommendation.** Not for the users' sake: the page already scores in 0.2 s, the tax passes alone would save about
55 ms, and it adds 24 KB gzipped to the download (kernel.js is 12 KB gzipped in all, and only the tax part of it would go). For maintenance it is worth it, but only together with phase 2: then one Rust crate holds the
tax arithmetic and the behavioural response for the Python model and the site, kernel.js shrinks to spec parsing and
UI glue, the care and renters inputs stop being precomputed, and the golden parity burden halves. Switching only the tax
passes keeps two languages for the response and adds a build artifact for nothing. Meanwhile the new CI check
(wasm kernel bit-identical to kernel.js on every system, year and scenario, and to the Python golden file) already
gets most of the maintenance benefit, "the two implementations cannot drift apart", at no cost to the site. Decide on
switching after phase 2 lands, and measure a whole-`score` wasm run then.
