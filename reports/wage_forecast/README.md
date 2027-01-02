# Hawaiʻi wages and income on tax returns, 2024 and 2025

Forecast frozen January 1, 2027, from IRS figures through 2023 and payroll records through 2025. Code:
[`analyses/wage_forecast.py`](../../analyses/wage_forecast.py). Nothing published uses this.

## Forecast

| | 2023, IRS | 2024 | 2025 | 2025, 80% range |
|---|---|---|---|---|
| **Wages, state** | $38.3B | $40.5B | **$42.8B** | $41.9B to $43.8B |
| Honolulu | $28.1B | $29.8B | $31.3B | $30.1B to $32.6B |
| Hawaiʻi County | $4.1B | $4.4B | $4.7B | $4.5B to $4.9B |
| Maui | $4.2B | $4.4B | $4.6B | $4.4B to $4.8B |
| Kauaʻi | $1.8B | $2.0B | $2.1B | $2.0B to $2.2B |
| **Income without capital gains, state** | $55.7B | $58.5B | **$61.2B** | $58.9B to $63.7B |

Wages grow with each area's own payroll total (BLS Quarterly Census of Employment and Wages). The rest of income grows
with U.S. prices. Capital gains are left out: in scoping tests the best method missed by 18% across states and 32% in Hawaiʻi.

## How well it works

Two years ahead, as 2025 is from 2023. Typical (median) miss, target years 2016 to 2023:

| | Payroll method | Held flat | Prices | Recent trend |
|---|---|---|---|---|
| Wages, 50 states and D.C. | **1.0%** | 7.9% | 3.0% | 3.1% |
| Wages, Hawaiʻi | 1.7% | 7.0% | 3.1% | 8.5% |
| Wages, Hawaiʻi's four counties | 1.2% | 8.9% | 5.0% | 8.2% |
| Income without gains, states | 1.8% | 9.5% | 4.1% | 3.8% |
| Income without gains, Hawaiʻi | 2.2% | 7.6% | 3.0% | 2.6% |

- Ranges are the spread of past misses. Judged by other years' misses, the 80% ranges held 77 to 80% of the time across states
  and large counties. **For income in Hawaiʻi's counties they held only 66% of the time two years out: treat those as too narrow.**
- Growing *all* non-gains income with payroll did slightly better across states (1.6%) and worse in Hawaiʻi (2.4%). It gives $62.3B
  for 2025 and is frozen beside the main forecast as `payroll_only_M`, so both get scored.
- Payroll records count jobs where the work is; tax returns count people where they live, and include military and federal pay
  differently. The method relies on growth matching, not levels.
- The history uses payroll figures as revised since. Hawaiʻi has only eight two-year tests.

## The model's wage growth

`cbo_aging.DEFAULT_HAWAII_FACTORS` grows Hawaiʻi wages at 85% of the national rate: 9.2% from 2023 to 2025. Payroll records show
11.9%, about $1.0 billion more wages. Rerunning the published steps with payroll growth for 2024 and 2025 (and the model's own
growth after that) moved little; `published_effect.csv` has the detail:

- Act 24: nothing. It does not use this assumption.
- Capital gains: under 0.1% on the low-end 2027 figures.
- Working family credits: yearly cost of expiration down 1.5% to up 1.8%, in no consistent direction. People pushed into poverty in
  2028, 3,838 against 4,012, well inside the standard error of 512.
- H.R.1: under 1% on people pushed into poverty statewide.

The household file is already in 2024 dollars, so only 2025 growth reaches most estimates. The fix can wait for the next
refresh. The tax simulator and the ITEP comparison were not rerun.

## Scoring it

The IRS usually posts state figures in late February. Refresh `irs_soi_top_income.csv`, run
`python scripts/fetch_wage_forecast_inputs.py --last-irs 2024` once county files are out, then
`python analyses/wage_forecast.py score`. `registered_2027-01.csv` is never overwritten.
