# All state taxes by income: methodology

`analyses/state_tax_burden.py` writes `runs/state_tax_burden/`. This page answers what share of
income Hawaiʻi resident households pay in state taxes, all of them together, by income group.

## Results (December 23, 2026)

FY2025 collections, 2024 incomes and 2024 law. Each figure is a share of the group's cash income.

| Tax | Lowest 20% | Second 20% | Middle 20% | Fourth 20% | Next 15% | Next 4% | Top 1% | All |
|---|---|---|---|---|---|---|---|---|
| Individual income tax | 0.3% | 3.9% | 4.8% | 5.3% | 5.9% | 7.4% | 8.4% | 5.6% |
| General excise tax | 11.1% | 6.0% | 4.7% | 4.0% | 3.3% | 2.5% | 1.9% | 4.0% |
| County surcharge | 1.4% | 0.7% | 0.6% | 0.5% | 0.4% | 0.3% | 0.2% | 0.5% |
| Transient accommodations | 0.7% | 0.4% | 0.3% | 0.3% | 0.2% | 0.2% | 0.2% | 0.3% |
| Public service company | 0.5% | 0.2% | 0.2% | 0.1% | 0.1% | 0.1% | 0.1% | 0.1% |
| Fuel | 0.4% | 0.2% | 0.2% | 0.2% | 0.1% | 0.1% | 0.0% | 0.1% |
| Cigarette and tobacco | 0.8% | 0.3% | 0.2% | 0.1% | 0.0% | 0.0% | 0.0% | 0.1% |
| Liquor | 0.1% | 0.1% | 0.1% | 0.1% | 0.1% | 0.0% | 0.0% | 0.1% |
| Unemployment contributions | 0.4% | 0.5% | 0.5% | 0.5% | 0.4% | 0.2% | 0.2% | 0.4% |
| **Total** | **15.7%** | **12.5%** | **11.5%** | **11.1%** | **10.5%** | **10.9%** | **11.0%** | **11.2%** |
| Middle household's own share | 15.5% | 12.7% | 11.6% | 11.1% | 10.7% | 10.8% | 11.2% | 11.5% |

**The income tax row is about a quarter too high, so don't quote the totals above the lowest
fifth.** The households come from the poverty and credit work and are not tuned to the
Department of Taxation's totals: their 2023 tax before credits is $3,736M, against the
Department's $2,960M (`income_tax_benchmark.csv`). They hold about half again too many returns
between $75,000 and $300,000 and almost none of the $1M+ tax. The model that is tuned to those
totals (`chain/forecast_cg_rate_options.py`, projected to 2024, measured once and not part of
this script) gives:

| Share of income | Lowest 20% | Second 20% | Middle 20% | Fourth 20% | Next 15% | Next 4% | Top 1% |
|---|---|---|---|---|---|---|---|
| Income tax before credits, this table's households | 2.7% | 4.5% | 5.0% | 5.4% | 6.0% | 7.5% | 8.4% |
| Income tax before credits, tuned model | 2.2% | 3.6% | 3.6% | 3.8% | 4.1% | 4.2% | 8.2% |
| All taxes with the tuned model's income tax | 15.3% | 11.6% | 10.1% | 9.4% | 8.6% | 7.7% | 10.7% |

- **Regressive below the top fifth.** The lowest fifth pays about 40% more of its income than the
  fourth fifth, and about 60% more with the tuned model's income tax. The general excise tax and
  its surcharge drive the gap (12.5% against 4.5%); the income tax narrows it.
- **The top fifth looks flat here, about 11%, only because the income tax is too high.** With the
  tuned model's, the share keeps falling until the top 1%.
- **The near-zero incomes don't drive the lowest fifth.** The middle household's own tax over its
  own income (the last row) agrees with the group's total over its total to within 0.3 points.
- **Credits cancel most of the lowest fifth's income tax:** 2.7% of income before the refundable
  EITC and food/excise credits, 0.3% after.

Until December 23, 2026 the script subtracted the food/excise credit twice ($78M in all), which
put the lowest fifth's income tax below zero and its total at 14.3%.

## What is placed

Of FY2025's $11.46 billion, lines worth $10.03 billion are placed. $7.68 billion falls on
resident households; the rest falls on visitors, on owners outside Hawaiʻi, on government and in
exports. `coverage.csv` lists every line.

| Tax | Collected FY2025 | Residents' share | How it is spread over households |
|---|---|---|---|
| Individual income | $3,288M | own tax ($3,832M, too high) | each household's 2024 tax before credits, less the refundable EITC and food/excise credits at the take-up the working-family step fits |
| General excise | $4,630M | 58.9% | tax in own purchases (`get_incidence`, BEA level); the rest of the residents' share by total spending |
| County surcharge | $565M | 58.9% | same |
| Transient accommodations | $816M | 23.6% | direct part by recreation spending (CEX `ENTRTAIN`); passed-on part by total spending |
| Public service company | $154M | 60.2% | direct part by utilities spending (CEX `UTILS`); passed-on part by total spending |
| Liquor | $50M | 80.2% | direct part by alcohol spending (`ALCBEVG`); passed-on part by total spending |
| Fuel | $168M | 58.5% | residents' own gasoline by `GASFUEL`; businesses' fuel passed on |
| Cigarette and tobacco | $80M | 100% | tobacco spending (`TOBACCO`) |
| Unemployment | $281M | 100% | workers, by earnings up to the $59,100 wage base (two earners on a joint return) |

**Residents' shares** come from the DBEDT 2022 input-output table with investment passed on
(`state_revenue.general_excise.burden_by_purchaser` and `allocate_investment`):

- **TAT and GET** use the table's own tax rows.
- **The other excises** tax only their sectors' output, through `output_rate`:
  - public service company: S29, S30;
  - liquor: S12 (beverages).

  The table has no row for these taxes, so the only assumption is that each is a flat tax on its
  sectors' output.

**Fuel.**
- Highway gallons at the 2024 Hawaiʻi pump price come to $2.17 billion (`fuel_split.csv`).
  Residents bought 41% of it (BEA SAPCE4 line 59), visitors 6% (HTA's gasoline and parking), and
  businesses and government the remaining 53%.
- Residents' own gasoline carries the highway tax of 7.5 cents per pump dollar, and visitors'
  gasoline is left off.
- Every other gallon (businesses' highway fuel, off-highway diesel, aviation, boats) is passed on
  at the GET's residents' share of the part that businesses pass on.

**Spending shapes.**
- The tax in households' own GET purchases is the GET incidence model's.
- Every other spending allocator is the BLS Consumer Expenditure Survey decile curve for that item
  (`SpendingProfile.at`), read at each household's income. `UTILS` was added to the fetch for
  this: BLS publishes no decile series for electricity or gas alone.

## Choices that move the answer

`sensitivity.csv` gives each group's total share under other conventions:

| Convention | Lowest 20% | Second | Middle | Fourth | Next 15% | Next 4% | Top 1% |
|---|---|---|---|---|---|---|---|
| As published | 15.7% | 12.5% | 11.5% | 11.1% | 10.5% | 10.9% | 11.0% |
| Passed-on taxes spread by income, not spending | 12.3% | 11.6% | 11.2% | 11.0% | 10.8% | 11.6% | 12.0% |
| A fifth of tobacco tax paid by visitors | 15.6% | 12.4% | 11.4% | 11.0% | 10.5% | 10.9% | 11.0% |
| Unemployment contributions not placed | 15.3% | 11.9% | 11.0% | 10.6% | 10.1% | 10.7% | 10.8% |

- **Of these, the one that matters is where passed-on business taxes land.**
  - Spending is the standard assumption (ITEP spreads sales taxes paid by businesses by
    consumption): a business tax raises prices.
  - Spreading by income instead means the tax comes out of owners' returns and workers' pay. Under
    that assumption the structure is close to flat, with the lowest fifth at 12.3%.
  - The truth is somewhere between. Spending is the default because the GET is a tax on gross
    receipts that businesses commonly pass on as a line on the bill.
- The other two conventions move a group by about half a point at most.

## Limits

- **Income tax level.** The tax placed on residents ($3,832M, 2024 law) is more than the state
  collected from everyone in FY2025 ($3,288M), nonresidents included. The cause is the
  households, not timing (see the warning under Results). The fix is to take this row from the
  model tuned to the Department's totals.
- **Top incomes.** ACS income is cash income and top-coded. The top 1%'s mean is $879,000, and
  capital gains are missing from the income the shares divide by. Don't read the top 1% as a
  precise figure.
- **Not placed.** Estate ($406M in FY2025, one year's lumpy figure), corporate ($400M), insurance
  premiums, motor and rental vehicle, conveyance, banks and environmental response: $1.42 billion
  in all.
  - Corporate and insurance taxes would add most to the top under the usual owner-borne
    assumption and to everyone under a price assumption.
  - Motor vehicle would add a flat-ish amount per household.
- **Static.** Incomes are 2024's against FY2025 collections. There is no behavioural response, and
  standard errors are not computed. The household weights are the ACS's, so SDR replicates could
  be added the way `forecast_get_incidence` does.
- **ITEP check.** The general excise part's direct component is the GET incidence model, already
  checked against ITEP's *Who Pays?* line (GET_INCIDENCE_METHODOLOGY.md). ITEP's Hawaiʻi page
  timed out from both curl and the browser on November 28, so the all-taxes comparison waits for
  it.
