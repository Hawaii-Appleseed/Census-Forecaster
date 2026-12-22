# Census-Forecaster — Claude rules

## Hard rules

- **`SB3125_CD1_FORECAST.md` prose MUST be updated before committing** whenever methodology, parameters, scenario design, behavioral channels, tax treatment, or k-values change: update the relevant methodology sections and add a dated changelog section at the top. **The current result tables are generated** — the "Current results (generated)" block between the `<!-- generated:results -->` markers is written from `runs/` by `python scripts/render_results.py` (run by `publish.py`; `--check` exits 1 if stale). Never hand-edit inside the markers. The dated sections' tables and the Section 10 results table are historical snapshots and stay as written. *(This rule previously named `SB3125_CD2_FORECAST.md`, which has never existed — the single forecast doc is `SB3125_CD1_FORECAST.md` and it covers both CD1 and CD2. Corrected 2026-08-19.)*
- **SB 3125 is law.** It was signed May 21, 2026 as **Act 24, SLH 2026**; the enrolled text is **CD2**, so CD2 results are the ones to cite as "Act 24." Bracket schedules are identical between CD1 and CD2; only the REEC credit model differs.
- **Never hand-edit COR projections.** `DEFAULT_COR_IIT_PROJECTIONS_M` loads from `census_forecaster/data/cor/cor_iit_projections.json`, refreshed by `python -m census_forecaster.scripts.refresh_cor_iit` and wired into the monthly `refresh-data` workflow. COR meets on no fixed cadence, and the constant silently sat on the March 2026 vintage for months before this existed. To pick up a new meeting, run the script — do not retype the table. The literals in `quintile_analysis.py` and `calibration/forward_targets.py` are missing-file fallbacks only (`tests/census_forecaster/test_cor_iit.py` pins both to the file); `forward_targets.py` was a second hand-typed copy stuck on the March 10, 2026 vintage until 2026-10-05.
- **Know which baseline a number uses.** `analyses/forecast_sb3125_static_quintile.py` and `chain/forecast_sb3125_enhanced.py` score **vs Act 46**; `chain/forecast_sb3125_vs_fy26base.py` scores **vs Act 46 frozen at TY2026** (which already banks the TY2024+TY2026 SD steps — it is *not* pre-Act-46); `chain/forecast_act24_vs_pre_act46.py` scores **vs pre-Act-46 (2017) law**, the frame comparable to ITEP's ~$1.4B/yr Act 46 figure. Never compare across these frames without saying which is which.
- **Cadence-aware damping is non-negotiable**: φ=0.92/month for monthly series (CPI), φ=0.85/yr for annual (ACS). Half-lives explicitly documented in `METHODOLOGY.md` §2.3.1. Never copy a φ from one cadence to another.
- **Recency-weighted geometric mean** for trend initialization. Empirically calibrated 90% PIs via backtest, not analytical.
- **Repo-relative paths only** in commits/prompts. Madison's workdir is `~/repos/Census-Forecaster/`.
- **The full suite must pass before committing** — no regressions, no new skips. (The literal count drifts as tests are added; it was 1,955 passed / 3 skipped on 2026-08-07, having been written here as "185/185" long after that stopped being true. Compare against a run on the current HEAD, not a number in this file.) Honolulu County backtest baseline MAPE: 6.76%.

## Shipping a change

1. `python scripts/new_worktree.py <branch>` — never edit the shared main checkout. It copies `runs/` and the gitignored inputs over and builds the worktree's own venv (the main `.venv` imports main's code), with the Rust extension `packages/units_rs` in it (needs cargo; it warns and goes on without).
2. Change the code, run the full suite and `uv run ruff check .` (CI enforces it; `--fix` applies the safe fixes), **commit**. The suite includes `tests/test_headline_figures.py`, which runs chain steps 1 and 5 and the working-family step into a temporary `CF_RUNS_DIR` and compares every published `site/data` file byte for byte (local only, about a minute; `-m "not headline"` skips it in a quick loop). A change that moves a published number fails it until step 3 republishes. CI runs with `CF_SKIP_GUARD=1`: any skipped test not listed in `tests/conftest.py`'s `ALLOWED_SKIPS` fails the run.
3. `python scripts/publish.py` — refuses on uncommitted code (manifests stamp HEAD) and without the `units_rs` extension (its fixed-order sums make the published digits reproducible; `uv pip install ./packages/units_rs`), reruns the chain, imports the runs (refusing any whose manifest cites model code other than HEAD's: the worktree's `runs/` start as main's copies), rebuilds the simulator against the newly imported capital-gains figures, builds every page.
4. `publish.py` has already regenerated the doc's results block; update its prose if methodology changed and commit it; then commit `site/` and `tests/simulator/`.
   Two steps reuse cached work when their inputs are unchanged, keyed by `common.fingerprint.fingerprint` (every workspace package's `src`, the Python/numpy/pandas versions, the step's own inputs): the working-family tax units (`data/artifacts/working_family_units.pkl`) and the simulator's golden fixtures (`--rebuild-golden` forces them). Deleting the `.key` files in `data/artifacts/` forces both. The MID populations (built and projected by step 1, then again by the pre-Act-46 run and the simulator) are shared through `data/artifacts/populations/` (`tax_modeler.scenarios.population_store`), keyed by the same fingerprint of the code (plus `chain/` and `scripts/`) and the calibrated-base pickle; step 1 leaves that pickle untouched when the base comes out the same (`meta["content_key"]`), so the store carries over between runs; `scripts/rerun_models.py` gives each step of a stage `cores // steps` workers unless `CF_MAX_WORKERS` is set. Worker counts everywhere (`tax_modeler.parallel.worker_limit`: `fork_map`, `process_pool`, the tax-unit constructor) are the CPU count, capped by `CF_MAX_WORKERS` and by available memory at fork time divided by `CF_WORKER_MEM_GB` (default 0.7) per worker, never below 1; a memory-limited count is logged once. Results do not depend on the count.
5. Open the PR; `python scripts/land_pr.py <number>` waits for checks, merges, waits for Pages, compares the live files with the merge commit, removes the worktree and local branch.

## Layout

- `chain/` — the five steps behind the published numbers (`scripts/rerun_models.py` STAGES). `analyses/` — every other forecast/report script. `scripts/` — tooling plus `_forecast_common.py` (paths, `--cd` parsing, the tax-unit cache) and `run_scenario.py`. Each chain/analyses script puts `scripts/` on `sys.path` for `_forecast_common`; run them from the repo root.
- A chain step loads the calibrated base with `_forecast_common.open_calibrated()` (an `act24_population.CalibratedBase`, whose `.units()`, `.projected()` and `.gains_factors()` carry the deduction basis and population store) and writes its run with `save_run()`. The MID assumptions are `act24_population.MID_ALPHA` / `MID_TOP_PREMIUM`; the SOI-recalibrated MID path (fy26base, capital gains) is `scenarios.recalibrated_population`. Pick a bill's system with `registry.get_scenario(slug).system`, not an `if cd == ...` ladder.
- Package code must not import `_forecast_common`. The cache key is the exception: `common.fingerprint` (`fingerprint`, `code_closure`, `closure_guard`) lives in the dependency-free `census-common` package, which anything may import. Its `SCRIPT_DIRS` tuple lists the script directories the closure scan reads: edit it when adding one. `CF_REPO_ROOT` overrides the repo root it derives from its own location.
- The tax-unit parquet cache's `.meta.json` sidecar stores `code_key` (`tax_modeler.artifacts.construction_code_key()`: the fingerprint of the import closure of `tax_modeler.base`, about 150 files, so most package edits change it); `git_sha` there is provenance only. `load_or_build_raw_units` rebuilds a cache whose key is not current (about 2.5 min on the mini, under a lock) and logs whether the units came out identical. It loads a stale cache, with a warning, only when `CF_ALLOW_STALE_CACHE=1` (quick iteration; never publish from it) or when PUMS is missing. Until 2026-11-21 it only warned, and the warning fired on every run.

## Companion sync

- **Cost-of-Living-Tracker** (`~/Cost-of-Living-Tracker`, formerly
  Housing-Affordability-Tracker — renamed 2026-08) consumes this package as a
  **pinned git dependency**, not a cherry-pick. Both hashes in its
  `requirements.txt` point at one Census-Forecaster commit
  (`census-common` and `census-forecaster`, each `#subdirectory=packages/...`).
  There is **no vendored copy to re-harmonize**: its `census_forecasting/`
  directory holds only scripts, data, backtests and docs, which `import
  census_forecaster.*` from the installed package.
- So a change here reaches that repo only when someone **bumps the pin**. Per
  its own instruction: update both hashes to the same upstream commit, then
  re-run `pip install -r requirements.txt` and pytest there. Nothing is
  automatic, and an un-bumped pin is not a bug — it is the isolation the pin
  exists to provide.
- *(History: it did vendor the projection module until 2026-04-25, when
  `547b3bb` migrated to the package. The old "last sync commit `d7cbdf4`" noted
  here for years is a commit in **that** repo, not this one — it never resolved
  against Census-Forecaster.)*

## Stack

- Python package, fully-typed dataclasses, scipy/numpy.
- Public API: `project_acs_ensemble`, `AcsObservation`, BLS forecaster.
- pytest for tests.

## Source-of-truth docs

- `METHODOLOGY.md` — math and parameter discipline.
- `SB3125_CD1_FORECAST.md` — Act 24 (SB 3125 CD1/CD2) methodology, scenarios, results.
- `RETITC_REPORT_METHODOLOGY.md` — REEC/RETITC credit pipeline walkthrough.
- `HR1_SNAP_MEDICAID_METHODOLOGY.md` — H.R.1 SNAP/Medicaid work-rule estimate and its site page (`site/hr1-snap-medicaid/`). Not on the chain: `publish.py` does not rerun it; its "Refreshing" section lists which inputs change when and the two commands. SNAP on the population for every poverty run is `benefits.snap.calibrate_snap_receipt` (reported households, draws to the DHS caseload, DHS issuance); districts come from the population-weighted `puma_crosswalk.population_crosswalk` (all 51 House and 25 Senate).
- `GET_INCIDENCE_METHODOLOGY.md` — general excise tax incidence on resident households (`tax_modeler.excise.get_incidence`, `analyses/forecast_get_incidence.py`): first cut, not on the chain or the site; its "What is left out" section says what the figures do not cover.
- `STATE_TAX_BURDEN_METHODOLOGY.md` — every state tax at once by income group (`analyses/state_tax_burden.py`): residents' shares from the IO table, spread by spending or earnings; not on the chain or the site. Where passed-on business taxes land (spending vs income) is the choice that moves it.
- `HAWAII_LEAVERS.md` — who leaves Hawaiʻi vs who arrives (ACS 2020–24 national leavers + IRS SOI migration by AGI class) and its site page (`site/hawaii-leavers/`). Not on the chain; its "Refreshing" paragraph lists the commands. The national ACS zips (3.2 GB) live in the main checkout's `packages/data/raw/pums_2020_2024_us/`, which `new_worktree.py` clones into every worktree.
- `analyses/itep_act163_comparison.py` (docstring) — ITEP's December 2026 estimate of the Act 163 credit sunset (`data/itep/act163_sunset_2027.csv`) against the working-family step at TY2027, and its site page (`site/itep-comparison/`). Not on the chain: rerun it, then `build_site.py --import-runs itep-comparison`, after the working-family figures change (it stops if its published-basis variant no longer reproduces them).
- `STATE_REVENUE_SCOPE.md` — every state tax as one ledger (`packages/state_revenue`): DOTAX collections and the general fund's part by line FY2004 on, each line tiered by how far it can be modelled; the baseline (`state_revenue.baseline`) takes the Council on Revenues' line items for the general fund and the line forecaster elsewhere, per its backtest against the Council (`python -m state_revenue.backtest`); `state_revenue.general_excise` places all of the GET on final purchasers via DBEDT's 2022 input-output table and scores rate changes and exemptions with visitors' part; `state_revenue.excise` scores the transient accommodations tax, fuel, cigarettes and the rental vehicle surcharge on their own bases and statutory rates. Imported by nothing in the chain. `state_revenue.income_timing` turns a tax-year income tax change into fiscal-year cash (46% in the same fiscal year when it reaches withholding; the FY(n+1) = TY(n) convention only fits changes settled on returns). The DOTAX monthly bundle holds every month from July 2013 (`census_forecaster.scripts.backfill_dotax_collections` filled it from the PDF archive; older reports lead with four district columns). Unemployment contributions are modelled on the Department of Labor's series (`state_revenue.unemployment`): DOTAX's own line changed coverage around FY2024, so never forecast it from its history. Its refresh scripts (`state_revenue.scripts.refresh_*`, PDFs read with `pdftotext`) run in the monthly `refresh-data` workflow.
- `STATE_REVENUE_SCOPE.md`, "Monthly tracker" — `state_revenue.tracker` and its page (`site/revenue-tracker/`): fiscal-year-to-date collections of the four major taxes against last year and the Council on Revenues, with a historical band. DOTAX stopped posting the monthly report after December 2025; the series after that is the DOTAX Collections Portal (`state_revenue.scripts.refresh_monthly_portal`, plain-HTTP replay with a Playwright fallback), all preliminary. Compares growth rates only, never gross collections against the Council's general fund levels. Not on the chain; `build_site.py` reads `site/data/revenue-tracker/` and nothing else, and the monthly `refresh-data` workflow refreshes and rebuilds it.
- `fiscal_notes/README.md` — shadow fiscal notes: translates a bill draft's text into an `IncomeTaxSpec` (LLM plus deterministic checks; `python -m fiscal_notes`). Top-level on purpose, outside the cache fingerprint; a person reviews every spec. Bills that change the general excise tax, the transient accommodations tax or the excises take the second path (`python -m fiscal_notes state-run`, `fiscal_notes/state_taxes.py`), scored through `state_revenue`; the hub client routes a bill there when it amends chapter 237, 237D, 243, 244D, 245 or 251 (`fiscal_notes/routing.py`) and posts one combined note when both paths score it.
- `docs/archive/` — finished scoping docs, audits and reviews (e.g. `CBO_COMPONENT_AGING_SCOPE.md`: shipped, `--cbo-aging` is on by default); `docs/archive/README.md` says what each was and when it was superseded.

## Companion docs (in vault)

- `~/.openclaw/workspace/projects/Census-Forecaster.md`
- `~/.openclaw/workspace/tasks/Census-Forecaster.md`
