# Track record: enacted tax changes, estimate against outcome

`analyses/track_record.py` writes `reports/track_record/`. It is not on the chain or the site.

For tax changes Hawaiʻi enacted, it asks what this model's methods would have said using information from
before the change, and scores that against what was collected or claimed. It is a calibration record, so the
leaks and the sample size come first: **the scored rows are few, rows of one act share their errors, and every
score was computed after the outcome was known.** No calibration claim follows from them. The pre-registered
rows (Act 24) are the only ones free of hindsight.

## What counts as ex-ante

- `information_cutoff` is the last data or law vintage the estimate was allowed to use. It is a reference-period
  or meeting cutoff, not proof that the number could have been computed that day.
- `horizon_years` is the target year less the last complete year of information. For the pre-registrations it is
  the tax year less 2026.
- What is scored is a **level**: dollars claimed for a credit under the new law, or collections for a tax under
  the new rate. `implied_effect_model` and `implied_effect_actual` are those levels less the last actual before
  the act, so both include growth that would have happened anyway. No model counterfactual is ever called an actual.
- `leakage` lists every later-vintage input the estimate still used. `none identified` is written out.
- `model_low` and `model_high` are scenario ranges, not probability intervals. Blank where the method emits none.
- `error_pct` is estimate over actual, less one.

## Act 163 (2023): food/excise, dependent care and earned income credits

Population: the 2018-2022 five-year PUMS (2022 dollars), built as `analyses/wfc_targets_backtest.py` builds its
`new` variant, with the projector's base year patched to 2022, the household rake fitted to the IRS TY2022 table,
the by-children EITC reweight and federal claim count on TY2022 counts, and no DOTAX dollar scaling. It is aged
with the CBO component engine to TY2022, TY2023 and TY2024.

Take-up: one factor per credit, DOTAX's TY2022 dollars over the model's TY2022 dollars **under the old law**
(`act163_model.csv`). The new law is then applied and the same factor kept. The shipped factors (TY2023 and
TY2024) are not used, since fitting to them would make the score circular.

- EITC: TY2022 law was 20% and nonrefundable, so the old-law credit is capped at each unit's Hawaiʻi tax before
  credits. The new credit is 40% and refundable. The factor therefore carries the error of that cap, and the
  population who owed no tax has no old-law claimants to learn from. TY2023 combines Act 114 (refundability) and
  Act 163 (the rate) and is one row. The row's `notes` give three alternatives that are not scored.
- The optional poverty-rate scaling of EITC amounts is off (`eitc_poverty_alpha=0`), since it reads ACS data
  through 2024. It changes nothing here: its factor is 1.0 in every county and year of this run.
- Dependent care: spending donors are restricted to CPS ASEC 2022-2023.
- Food/excise: the larger credit's effect on who claims is not modelled.

TY2024 food/excise and care rows are `pending_data` until DOTAX posts the TY2024 Tax Credits Claimed workbook.

Official ex-ante: the only DOTAX estimate in the repo is for HB1049 HD1, a different draft. It is recorded with
that caveat and is a change in revenue, so it is not scored.

Leaks that remain:

1. CBO's February 2026 component growth, which already knows TY2023 and TY2024. No pre-2023 CBO vintage is in the repo.
2. The five-year PUMS, the IRS TY2022 tables and DOTAX's TY2022 claims were all published after TY2023 began.
3. Model structure chosen in 2026 with later data in view: the claimant assignment, the filing-status weights
   (DOTAX TY2022 shares against the 2024 PUMS), the IRS household rake, the food/excise qualification rules and the
   Hawaiʻi-to-CBO growth ratios.
4. TY2024 rows use TY2024 federal EITC parameters (published November 2023).
5. Care credit: the pay rates above $50,000 of AGI are fitted to IRS TY2023 returns.

## Transient accommodations tax: Act 1 (2017 Special Session) and Act 96 (2025)

The scorer path (`fiscal_notes.state_taxes`, `excise.score_tat`) is not used: it moves past effective dates, its
rate schedule already holds the enacted rates, ledger actuals override a passed baseline, and its bases are 2024
vintage. The estimate is built directly:

1. Old-law base: the Council on Revenues' transient accommodations line from a meeting before the Legislature
   passed the act (May 30, 2017; March 12, 2025). That line is the general fund's part, so the collections outside the general
   fund in the last complete fiscal year before the meeting (ledger total less the Council's base column) are
   added and held flat.
2. Times the fiscal year's day-weighted rate over the old rate.
3. Times `state_revenue.excise.score_tat`'s response: room nights move with the price with tax, at elasticities 0,
   -1.0 and -1.5 (`state_revenue.elasticities`, studies from 1988 and 1996). The estimate is -1.0; the range is all
   three.

Targets: FY2018 (half-year) and FY2019 for 2017; FY2026 (half-year) and FY2027 (pending) for 2025. FY2020 on is
not scored for the 2017 act (the pandemic). The FY2026 actual is the monthly series, with January to June 2026
preliminary from the DOTAX Collections Portal. The cruise fare tax in Act 96 is enjoined and left out.

Leaks that remain: the ledger actuals for the last complete year are read at their current vintage, and the method
(which meeting, adding the non-general-fund part flat) was designed in 2026 with the outcome in view.

**What the error means.** It mixes the Council's baseline error with the rate-change score, and one total cannot
separate them: with no behavioral response, the realised old-law base implied by the actual reproduces the actual
exactly, so the static error *is* the baseline error. `cor_tat_error_history.csv` applies the same old-law method
to March and May meetings where no rate changed (leaving out the pandemic), as a measure of how large that error
usually is at each horizon.

## Not scored

- **Act 237 (2021), rental vehicle surcharge**: the Council does not forecast the line, and the pre-act history in
  the ledger is mostly the pandemic. A base built now would be chosen knowing the outcome.
- **Act 46 (2024)**: realised collections are a total, not the act's line, and no TY2024 return statistics are in
  the repo. DOTAX's figures as restated in 2026 are recorded. Scoring needs Individual Income Tax Statistics for
  TY2024 on, and would still test the incidence base rather than observe the counterfactual.
- **Act 95 (2025), cigarettes**: needs FY2027 collections and a pre-May-2025 base.
- A level check of the calibrated population against DOTAX TY2023 exists on the branch `feat/dotax-scorecard`. It
  is left out: it is not a tax change, and its inputs run well past the year it is checked against.

## Act 24 (2026): pre-registration

`act24_registered.csv` holds the published figures (`site/data/act-24/fiscal_by_scenario.csv`, MID with LOW and
HIGH) and DOTAX's estimate by line (`dotax_act24_estimate.csv`), recorded December 22, 2026, after enactment and
before the first tax year it names rows for (TY2027). `register-act24` will not overwrite it.

**Frame: against the Act 46 baseline**, not pre-Act-46 law, and positive is revenue gained. The model's figures
are after behavioral response; DOTAX's are static. An effect against a counterfactual is never observed. What can
be checked later is credit claimed by tax year (renewable energy, capital goods) and returns by AGI class.

## Refreshing

- **DOTAX posts TY2024 Tax Credits Claimed**: run `scripts/parse_dotax_credits_claimed.py` (it updates
  `dotax_credits_claimed.json`), add the year to the workbooks it reads if needed, then
  `uv run python analyses/track_record.py`. The model estimates for TY2024 are already frozen.
- **A fiscal year closes** (FY2027 for Acts 96 and 95): refresh the ledger or the monthly series and rebuild. A
  preliminary actual is replaced when the ledger has the year.
- **Act 163 inputs**: `act163_model.csv` is the frozen model output. Rerunning
  `uv run python analyses/track_record.py act163` (about 5 minutes, needs `packages/data/raw/pums`) after a model
  change re-scores history with a newer model; say so if the file changes, and keep the old figures in git.
- **A new enacted change**: register its estimate before it takes effect. That is the only kind of row that tests
  the model.
