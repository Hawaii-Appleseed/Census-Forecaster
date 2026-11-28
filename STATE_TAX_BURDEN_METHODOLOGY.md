# All state taxes by income: methodology

`analyses/state_tax_burden.py` writes `runs/state_tax_burden/`. This page answers what share of
income Hawaiʻi resident households pay in state taxes, all of them together, by income group.

## Results (November 28, 2026)

FY2025 collections, 2024 incomes and 2024 law. Each figure is a share of the group's cash income.

| Tax | Lowest 20% | Second 20% | Middle 20% | Fourth 20% | Next 15% | Next 4% | Top 1% | All |
|---|---|---|---|---|---|---|---|---|
| Individual income tax | −1.0% | 3.8% | 4.5% | 5.0% | 5.4% | 6.6% | 7.5% | 5.1% |
| General excise tax | 11.1% | 6.0% | 4.7% | 4.0% | 3.3% | 2.5% | 1.9% | 4.0% |
| County surcharge | 1.4% | 0.7% | 0.6% | 0.5% | 0.4% | 0.3% | 0.2% | 0.5% |
| Transient accommodations | 0.7% | 0.4% | 0.3% | 0.3% | 0.2% | 0.2% | 0.2% | 0.3% |
| Public service company | 0.5% | 0.2% | 0.2% | 0.1% | 0.1% | 0.1% | 0.1% | 0.1% |
| Fuel | 0.4% | 0.2% | 0.2% | 0.2% | 0.1% | 0.1% | 0.0% | 0.1% |
| Cigarette and tobacco | 0.8% | 0.3% | 0.2% | 0.1% | 0.0% | 0.0% | 0.0% | 0.1% |
| Liquor | 0.1% | 0.1% | 0.1% | 0.1% | 0.1% | 0.0% | 0.0% | 0.1% |
| Unemployment contributions | 0.4% | 0.5% | 0.5% | 0.5% | 0.4% | 0.2% | 0.2% | 0.4% |
| **Total** | **14.4%** | **12.3%** | **11.2%** | **10.8%** | **10.0%** | **10.0%** | **10.2%** | **10.7%** |
| Middle household's own share | 14.7% | 12.5% | 11.4% | 10.8% | 10.1% | 9.8% | 10.2% | 11.1% |

- **Regressive below the top fifth.** The lowest fifth pays a third more of its income than the
  fourth fifth. The general excise tax and its surcharge drive the gap (12.5% against 4.5%); the
  income tax narrows it.
- **Flat across the top fifth.** Groups from the 80th percentile up pay about 10%. The income tax
  rises with income about as fast as the sales taxes fall.
- **The near-zero incomes don't drive the lowest fifth.** The middle household's own tax over its
  own income (the last row) agrees with the group's total over its total to within 0.4 points.
- **Income tax below zero at the bottom.** The refundable EITC and food/excise credits pay more
  than the lowest fifth's liability.

## What is placed

Of FY2025's $11.46 billion, lines worth $10.03 billion are placed. $7.34 billion of that falls on
resident households; the rest falls on visitors, on owners outside Hawaiʻi, on government and in
exports. `coverage.csv` lists every line.

| Tax | Collected FY2025 | Residents' share | How it is spread over households |
|---|---|---|---|
| Individual income | $3,288M | own liability ($3,493M) | each household's 2024 liability less the refundable EITC and food/excise credits, at the take-up the working-family step fits |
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
| As published | 14.4% | 12.3% | 11.2% | 10.8% | 10.0% | 10.0% | 10.2% |
| Passed-on taxes spread by income, not spending | 10.9% | 11.4% | 10.9% | 10.7% | 10.3% | 10.7% | 11.2% |
| A fifth of tobacco tax paid by visitors | 14.2% | 12.3% | 11.2% | 10.7% | 10.0% | 10.0% | 10.2% |
| Unemployment contributions not placed | 14.0% | 11.8% | 10.7% | 10.3% | 9.6% | 9.8% | 10.0% |

- **The one choice that matters is where passed-on business taxes land.**
  - Spending is the standard assumption (ITEP spreads sales taxes paid by businesses by
    consumption): a business tax raises prices.
  - Spreading by income instead means the tax comes out of owners' returns and workers' pay. Under
    that assumption the structure is close to flat, with the lowest fifth at 10.9%.
  - The truth is somewhere between. Spending is the default because the GET is a tax on gross
    receipts that businesses commonly pass on as a line on the bill.
- The other two conventions move a group by half a point at most.

## Limits

- **Income tax level.** Placed liability ($3,493M, TY2024) exceeds FY2025 collections ($3,288M).
  Collections net of refunds lag the TY2024 Act 46 cut, and some collections come from
  nonresidents. The share at each income is the model's 2024 law, not cash.
- **Top incomes.** ACS income is cash income and top-coded. The top 1%'s mean is $879,000, and
  capital gains are missing from the income the shares divide by. The top groups' income tax share
  is likely overstated, and their sales tax share understated by less. Read the top 1% as "about
  the same as the rest of the top fifth", not as a precise figure.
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
