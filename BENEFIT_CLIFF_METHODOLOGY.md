# Benefit cliff map: method

What a raise does to Hawaiʻi households with an earner, counted across the whole population: how many face a high
marginal effective tax rate, how many sit close to a cliff, and which program makes it. Code:
`analyses/benefit_cliff_map.py`. Outputs: `reports/cliff_map/` (start with `summary.md`). Not on the chain or the
site.

## Population

The population of `analyses/forecast_hr1_snap_medicaid.py`: ACS 2020-24 five-year PUMS, tax units aged to tax year
2027, every SPM resource, SNAP placed by `benefits.snap.calibrate_snap_receipt` (households that report it, plus
eligible households drawn to the DHS caseload, dollars scaled to DHS issuance). The run stops if the PUMS files are
missing.

Both current-law rules come from the package:

- **State income tax** is `calculate_hawaii_tax_for_units` for TY2027, which applies Act 24 of 2026's brackets from the
  `tax_law` export. Each bracket's base amount is in whole dollars, as the act's table states it.
- **School meals** (`benefits.school_lunch`) go to dependents enrolled in kindergarten to grade 12 in the person
  records. Public-school students (PUMS counts charter schools as public) eat free to 300% of poverty under Act 139,
  SLH 2025 (HRS §302A-404(c)), from school year 2026-27
  ([HIDOE, July 2026](https://hawaiipublicschools.org/2026-expanded-free-school-meals/)). Private and home school
  students keep the federal rule (free to 130%, reduced price to 185%). Eligibility uses the 2025 poverty guidelines.
- **What a meal is worth here differs from the package.** This analysis asks what a family gains or loses, so every
  meal Act 139 makes free or keeps free is valued at HIDOE's student lunch price ($2.50 in PreK-8, $2.75 in grades
  9-12, [school years 2025-26 and 2026-27](https://hawaiipublicschools.org/school-services/school-food-services/free-and-reduced-priced-meals-program/)),
  180 days a year. The package values a meal to 185% at the federal reimbursement ($4.87), which would put a fall of
  over $400 a child at 185% where a public-school family pays nothing on either side. Breakfast ($1.10) is also free
  and is not counted.

(Until December 23, 2026 this script gave every dependent of any age a free lunch worth $4.87 to 300% of poverty.
Counting students and valuing at the price moved as-received cliffs within $10,000 from 14,426 households (3.7%) to
11,888 (3.1%), deep cliffs from 7,897 (2.0%) to 5,023 (1.3%), and school meals' share of them as the largest cause
from 52% to 42%. Under full take-up, cliffs within $10,000 went from 54,242 (14.0%) to 51,093 (13.2%).)

## The calculation

One person's pay rises in each household: the tax unit with the highest earnings gets `delta` of gross annual pay, in
$500 steps to $10,000. Households with no earnings are out of scope (counted in `checks.csv`).

- `delta` is gross pay. Federal columns count W-2 wages at 0.87 of PUMS wages (pre-tax deductions), so federal AGI
  and federal earned income rise by 0.87 × `delta`. Hawaiʻi AGI, payroll tax and the benefit income tests take all of
  it. Only `delta` is added to money income (no employer payroll tax).
- Recomputed at every step: federal tax, Hawaiʻi tax, payroll tax, EITC, CTC, the state EITC, food/excise and
  renters credits, and the SNAP, housing, child care, WIC, LIHEAP and school meal formulas. SNAP and housing test the
  household; the others test the tax unit.
- Held at the baseline: who receives SNAP, child care, WIC and LIHEAP; each household's probability of a housing
  subsidy; who claims the EITC and refundable CTC; the scale factors on EITC, the food/excise and renters credits and
  SNAP dollars; itemized deductions; medical, child care and work expenses. Re-ranking or re-imputing any of these at
  a new income would invent cliffs.
- Every change is measured against the same recomputation at a raise of zero. The run checks that this equals the
  baseline's SPM resources for every household, and that no household gains a benefit it did not have.

**METR** over the next $X is 1 − (change in net resources) / X. A **cliff** is a $500 step at which net resources
fall. A **deep cliff** is a fall of $500 or more from the highest point reached so far. The distance is the raise at
which the fall shows; depth is from the step before the fall to the lowest point before recovery (or the end of the
grid). The driver is the benefit or credit that fell most; a tax is named only if no benefit or credit fell. A
"cliff" includes a stretch where several phase-outs and taxes add up to more than 100%, not only an eligibility limit.

A household eligible for housing assistance is split in two, with and without the subsidy, weighted by the take-up
probability, so a threshold count does not use an average household that does not exist.

### Variants

- **`as_received`** (headline): the baseline's recipients.
- **`rules`**: every eligible household takes every program up, credits at formula value, SNAP at the formula with no
  dollar scale, housing for every eligible renter. Housing is rationed, not an entitlement, so this is what the rules
  would do if it were funded for all who qualify.
- **`spread`** (sensitivity): as received, but child care, WIC and LIHEAP recipients drawn at random from the eligible.
  The baseline fills those three caseloads lowest income first, which puts recipients far from the income limits (see
  the recipient income rows in `checks.csv`), so `as_received` understates the cliffs real recipients face. SNAP and
  school meals do not have this problem.
- **`medicaid_valued`**: `as_received` plus the Med-QUEST value below. Not the headline.

## Step size

Which falls count as cliffs depends on the step: at $500 the after-tax raise hides a smaller loss (LIHEAP is $250).
`step_sensitivity.csv` and the summary give $100, $500 and $1,000. Quote **deep cliffs** where one number is needed;
the count of all cliffs is mostly a statement about the step.

## Med-QUEST

Not an SPM resource and not in the METR. Eligibility by `benefits.medicaid_hi_quest` (adults to 138% of poverty,
children to 313%, tax-unit income, FPL of the benefit year), no take-up. `medicaid.csv` counts households and persons
with a member who loses eligibility within each distance. The valued variant adds the module's annual figures
($7,800 adult, $3,840 child, $23,400 aged) for everyone eligible, including people with other insurance who are not
enrolled, so it is an upper bound. The module also moves a person 65 or older from the aged figure to the adult one
above 100% of poverty, which shows as a large cliff with no one losing eligibility (counted in `checks.csv`).

## Geography and uncertainty

County, House and Senate figures apportion each household's PUMA by 2020 population (`geo_frames`). **The ACS
identifies nothing below the PUMA**, so districts inside one PUMA share a rate, and Maui and Kauaʻi counties share
one. Standard errors are ACS successive-difference replication over the 80 household weights: sampling error only,
with nothing for the imputations, the take-up draws, the aging to 2027 or the rules.

Reliability rule, on the coefficient of variation of a share and the unweighted households behind it: over 12%, "use
with caution"; over 40%, or fewer than 30 sample households, "suppressed" (values blank in `geography.csv`; flagged
"unreliable" but shown in `groups.csv`). For an apportioned area the sample is that of every PUMA touching it.

## Cross-check against the affordability page

One parent, two children, $45,000 of pay, TY2027, set against `budget()` in `site/assets/afford/afford.js`
(`tests/tax_modeler/test_benefit_cliff_map.py`):

| Item | Page | This analysis | Why |
|---|---|---|---|
| SNAP, a month | $498.80 | $498.80 | Same FY2027 formula |
| Payroll tax | $3,442.50 | $3,442.50 | 7.65% |
| State tax before credits | $520.80 | $520.40 | The act's table gives a whole-dollar base amount ($482); the page sums the brackets to the cent |
| Federal tax net of refundable credits | −$5,448.53 | −$7,311.54 | This analysis taxes 87% of pay ($39,150); the page, at $39,150, gives −$7,311.54 |
| State tax net of credits | −$1,114.50 | −$1,494.22 | State EITC follows the federal one (+$492.80); the page also has the state care credit ($113.49), which the SPM path does not compute |

The page also has no WIC, LIHEAP, child care subsidy or school meals: it is a budget, not an SPM resource sum.

## What is missing

- No TANF. SSI and public assistance are held at the reported amount, so SSI's 50-cent reduction is not there.
- No SNAP shelter, dependent-care or medical deductions. A reporting household that fails the gross test on annual
  income keeps a size-based average benefit at any income, so it never has a SNAP cliff (count in `checks.csv`).
- WIC and child care count every dependent, with no age test.
- School meals assume every eligible student eats lunch every school day, and count no preschool pupil and no student
  who is not some tax unit's dependent (about 1% of K-12 students). Which private schools take part in the school
  lunch program is not modeled, so all are assumed to. Act 139 says "department school"; the person records cannot
  tell a charter school from a department school, so charter students are treated alike.
- **The school meal counts run well above HIDOE's.** At TY2027 the model has 48,600 public-school students to 130% of
  poverty, 20,500 at 131-185% and 35,300 at 186-300%. HIDOE reported about 11,000 students qualified for reduced
  price in 2024-25 ([HIDOE](https://hawaiipublicschools.org/2025-hidoe-announces-school-meal-price-updates-for-new-school-year/))
  and nearly 12,000 more students free in 2026-27 under the 300% limit
  ([HIDOE](https://hawaiipublicschools.org/2026-expanded-free-school-meals/)): the model has 1.9 and 2.9 times those.
  Likely reasons, none measured here: families have to apply; the model tests the tax unit's income, not the
  household's; and it holds the 2025 poverty guidelines against 2027 incomes (which works the other way). On household
  income the 2020-24 survey itself has 32,400 public K-12 students at 186-300%. Nothing is calibrated to these figures.
- Child care, WIC, LIHEAP and school meals test the tax unit, not the household, which overstates eligibility where
  several units share a home.
- The A+ after-school subsidy (limit raised to 300% of poverty with Act 139) and the state and federal dependent care
  credits are not modeled.
- Taxable Social Security does not rise with the raise (IRC §86), which understates METR where the earner's unit has
  benefits (household count in `checks.csv`).
- Mixed-year benefit tables on TY2027 incomes: SNAP FY2027, most others 2025 (tables and poverty guidelines).
- Medicaid has no take-up and is not in the METR.
- **No marketplace premium credits.** The repo's ACA module is out of date for 2026 on and is not in the poverty path,
  so the step from Med-QUEST to a marketplace plan is the main gap: losing adult eligibility is shown as losing
  coverage, with nothing replacing it and no premium added.
- Payroll tax is a flat 7.65% of earnings with no wage base. Cliffs sit far below the base.
- Program limits other than SNAP, school meals and the tax provisions were taken from the package as they are and not
  re-checked against 2027 rules.
- One earner's raise at a time; no change in hours, and nothing about when a program actually re-tests income.

## Refreshing

`.venv/bin/python analyses/benefit_cliff_map.py` (about two minutes) rewrites `reports/cliff_map/`; per-household rows
go to `runs/cliff_map/` (not committed). Rerun when the PUMS vintage, the SNAP fiscal year tables or caseload, the
benefit modules, or the tax law for the year change. Raising `TAX_YEAR` means checking the school
meal prices and the SNAP fiscal year.
