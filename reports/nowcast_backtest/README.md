# Can we estimate a year the Census Bureau has not published yet?

Tested January 1, 2027. Code: [`analyses/nowcast_backtest.py`](../../analyses/nowcast_backtest.py). Nothing published uses this.

**For poverty, no.** Moving last year's household file forward with pay, Social Security and price growth did no better
than assuming poverty stayed where it was. It helped a little with incomes. **Once the Bureau's tables for a year are
out, yes:** reweighting the older file to them gives a usable household file for the totals it was
matched to, before the real one is released, with weaker support for anything finer.

## The test

Nine Hawaiʻi one-year ACS files (2014 to 2023, no 2020) were each moved to the next available year and compared with
the real file for that year. Average miss, statewide, in percentage points for rates and percent for incomes:

| Measure | Nothing changed | Last known pay growth | Actual pay growth | Expected from sampling alone |
|---|---|---|---|---|
| Poverty | 0.96 | 0.99 | 1.07 | 0.61 |
| Child poverty | 1.53 | 1.59 | 1.69 | 1.47 |
| Under twice the poverty line | 0.97 | 0.87 | 0.94 | 0.87 |
| Median household income | 2.4% | 2.3% | 2.7% | 2.3% |
| 20th percentile income | 3.6% | 2.9% | 3.0% | 4.1% |

"Nothing changed" means poverty rates hold and incomes grow with U.S. prices. Much of every miss is sampling: a one-year
Hawaiʻi file has about 6,400 household records, and the noise column is what two perfect surveys would differ by.

2021 was the worst year for actual pay growth: average pay rose partly because low-wage jobs disappeared. Without
2021 the poverty miss is 0.90 against 0.89 for no change, and median income 1.7% against 2.0%. Still not a gain on poverty.

## When the year's tables are out

For 2022 to 2025 the moved file was reweighted to the published one-year tables for each county (income bands, poverty
by age, SNAP, families; Maui and Kauaʻi together). All targets were met. Those measures are right by construction, so the
test is what was *not* matched, against the published figures:

| Statewide, average miss over 4 years | Nothing changed | Reweighted |
|---|---|---|
| Median income (income bands were matched) | 2.6% | 0.8% |
| Under twice the poverty line | 0.62 | 0.41 |
| Under half the poverty line | 0.53 | 0.47 |
| Children under twice the poverty line | 1.80 | **2.12** |

Children just above the poverty line got worse, including a 3-point miss for 2025 (25.1% against a published 28.1%).
Any real use should match that table too. Four years is a small test, and these gains are mostly within sampling error.

## 2025 checks

| Statewide poverty, 2025 | Rate | 90% range |
|---|---|---|
| ACS, published | 9.3% | |
| SAIPE, published | 9.3% | 8.8 to 9.8 |
| CPS ASEC, our tabulation of one year | 8.6% | 6.8 to 10.4 |
| Nothing changed since the 2024 file | 9.8% | |
| Last known pay growth | 9.7% | |

The CPS also gives a one-year supplemental poverty rate of 12.5% (10.4 to 14.6).

## What follows

- **2026: do not build it this way.** No 2026 tables exist until fall 2027, and without them the method adds nothing on poverty.
- **2025: possible now** by reweighting the 2024 file to the 2025 tables, adding the near-poverty table as a target. The real 2025
  household file will replace it; the 2024 one came out in December 2025, so the head start may be short.

## Limits

- Money income and official poverty only. The ACS cannot check taxes, credits or the supplemental measure.
- Nobody gains or loses a job, moves or has a child between years. A method that modeled employment might do better.
- Pay and price figures are today's revised ones, a small advantage a real estimate would not have.
- Poverty ratios are whole numbers in the files; each is spread within its point (fixed seed).
- The five-year 2018-2022 file moved to 2024 is one test, so it decides nothing; it is in `summary.csv`.

## Files

`scores.csv` every estimate against the real file; `summary.csv` average misses; `against_published.csv` 2022 to 2025 against the
published tables; `estimate_2025.csv` 2025 beside the published, SAIPE and CPS figures; `matching.csv` how far the weights moved.
Rebuild with `scripts/fetch_nowcast_inputs.py` (about 50 MB, plus 139 MB for the CPS) and then the analysis, about a minute.
