# Cuts or taxes, by income: method

When the state needs $100 million, who loses if it cuts services, and who pays if it raises a tax? Code:
`analyses/cuts_or_taxes.py` for an even cut and three taxes, `analyses/named_cuts.py` for named programs and the luxury home
tax. Results: `reports/cuts_or_taxes/` (start with `named_summary.md` and `summary.md`). Not on the chain or the site.

## The answer

People are in fifths by household income adjusted for household size. Cents of each dollar:

| | Lowest fifth | Top fifth | Outside Hawaiʻi's households |
|---|---:|---:|---:|
| Even cut to public schools, UH and Medicaid | 29 | 11 | 3 |
| General excise tax | 7 | 20 | 41 |
| Income tax, every household's up by the same percentage | 1 | 61 | 9 |
| Capital gains taxed as ordinary income | 0 | 73 | 27 |

The lowest fifth loses 4.4 times as much from the cut as it pays when the same money comes from the general excise tax. With
households ranked by income instead, it is 3.3 times.

## Using it

- **Show the income tax and capital gains beside the excise tax, always.** On its own, the first pair of rows reads as a
  case for raising the excise tax.
- **Don't print these fifths beside the tax receipt's.** That page and `STATE_TAX_BURDEN_METHODOLOGY.md` rank households,
  not people, so their lowest fifth is a different set of families.
- **Never publish services minus taxes.** It turns into a claim about who is a net taker, and it depends on spreading
  spending that nobody uses directly.
- **Don't use these tables against an excise tax increase that pays for the credits.** A reader can subtract: the lowest fifth
  gains 53 cents of each dollar of credits and pays 7 cents of each dollar of excise tax. What the tables do show is that capital
  gains would cost them nothing.

## Groups

- **Main ranking:** people, by household income divided by the square root of household size. The
  [Congressional Budget Office](https://www.cbo.gov/interactive/2025-reconciliation-act) (CBO) groups people this way.
- **Check:** households, by household income, as the tax receipt does.
- **Why it matters:** ranked by household income alone, the lowest fifth has 1.8 people per household and the top fifth 3.9,
  so anything used by children looks tilted to the top. Public school students in the top fifth: 11% under the main ranking,
  25% under the check. Every result is given both ways.
- **People outside households** (dorms, nursing homes, prisons) have no household income. They are a column of their own.

## The cut

**What is cut:** the FY2027 general fund operating budget after vetoes, $10,638 million, the same file as the tax receipt.
Pensions, health premiums and debt service ($3,910 million) can't be cut and are left out. Schools, UH and Medicaid are $4,304
million of the $6,728 million that can be.

**Who loses:** the people who use the service, counted at what the service costs. The users come from the Census Bureau's
American Community Survey for Hawaiʻi, 2020–24.

| Service | Users | How the money is spread |
|---|---|---|
| Public schools | public school students, kindergarten to grade 12 | equally per student |
| UH | public college students | equally per student, with undergraduate and graduate students weighted to UH's own counts |
| Medicaid | people who report Medicaid | by what the state pays for children, adults, people with disabilities and people 65 and over |

**Medicaid's state dollars** are MACPAC's FY2023 spending by group times the state's part: 41.61% at the regular FY2027 rate and
10% for the adults the 2014 expansion covers. That is why older members and people with disabilities carry about half of the
state's cost.

**Every line that can be cut** is a second version. Health, other human services and everything else have no users in the survey,
so they are shared by CBO's rule for spending of that kind: half equally per person, half in proportion to income. That
probably understates what the lowest fifth would lose: a little over half of the money is health and human services, such as
mental health care, child welfare and child care subsidies.

## The taxes

- **General excise tax:** `analyses/state_tax_burden.py`. Residents bear 58.9%; the rest falls on visitors, on owners outside
  Hawaiʻi, on government and in exports. Tax that businesses pay and pass on is spread by spending.
- **Income tax:** every household's 2027 tax under Act 24, before credits, raised by the same percentage. Nonresidents pay 8.7%
  of the total (Department of Taxation, tax year 2023).
- **Capital gains taxed as ordinary income:** the published option on the capital gains page, tax year 2027. It raises about
  $181 million a year in all, 27% of it from nonresidents, so it could cover a $100 million gap by itself.

Dollars per household and percent of income use 2024 survey incomes for every row.

## Tests

**The rule, set before the build:** pass if the lowest fifth loses at least twice as much from the cut as from the excise tax in
every reasonable combination of choices, the survey's school count is within 3% of the official one, and its low-income share of
students is within 5 points of the Department of Education's. If not, don't publish.

**It passes.** `reports/cuts_or_taxes/mixes.csv` has all 192 combinations: both rankings, the three services or every line,
special education money spread evenly or to students with a disability, three ways to count UH students, two ways to spread
Medicaid money, two readings of the Medicaid members the survey misses, and two ways to spread passed-on business taxes.

**Extremes** go past what is reasonable, to see what would break it: no UH student in the lowest fifth, no missing Medicaid member
in the lowest fifth, all Medicaid money for people 65 and over spent in nursing homes, and all three at once. They don't decide the
result. Two of the 64 fall below twice, both with all three at once, households ranked and every line cut: 1.92, and a hair under 2
when special education money follows students with a disability.

**Sampling error** is small: 4.4 plus or minus 0.2, a 90% margin from the survey's 80 replicate weights. The 2024 survey alone
gives nearly the same shares.

## Named cuts and the priority bills

Legislatures don't cut evenly. This places four named cuts and the luxury home tax the same way. Cents of each dollar, people
ranked:

| | Lowest fifth | Second | Middle | Fourth | Top fifth | Outside |
|---|---:|---:|---:|---:|---:|---:|
| Food benefits (SNAP), if the state doesn't pay its new share | 62 | 18 | 11 | 4 | 4 | 0 |
| Working families tax credits, if they expire after 2027 | 53 | 22 | 11 | 8 | 7 | 0 |
| Adult dental care in Medicaid | 40 | 21 | 13 | 11 | 8 | 8 |
| General Assistance | 33 | 26 | 10 | 11 | 2 | 17 |
| Even cut to schools, UH and Medicaid | 29 | 23 | 19 | 15 | 11 | 3 |
| General excise tax | 7 | 9 | 11 | 13 | 20 | 41 |
| Luxury home tax (SB 3028 HD2) | 4 | 3 | 3 | 4 | 9 | 77 |
| Income tax, every household up by the same percentage | 1 | 5 | 9 | 14 | 61 | 9 |
| Capital gains taxed as ordinary income | 0 | 0 | 0 | 0 | 73 | 27 |

**What can be said:**

- The named cuts take 33 to 62 cents of each dollar from the lowest fifth. The excise tax takes 7, and capital gains nothing.
- **SNAP and dental lose federal money too.** Each state dollar not paid gives up $5.67 of federal food benefits, so families lose
  $6.67, and $4.16 of that is in the lowest fifth. For dental care it is $1.94 of federal money, and the lowest fifth loses $1.19.
- **The luxury home tax takes about 4 cents. Don't say it takes less than the excise tax.** With people ranked, it does in every
  reading. With households ranked it is 4 cents against 5, and in three of the four readings that gap is inside the survey's
  margin.

### How each row is placed

| Row | Main reading | Second reading |
|---|---|---|
| SNAP | food benefits placed on 2024 households, matched to the state's counts | people whose household reports SNAP, counted equally |
| Tax credits | what each household loses in tax year 2028, $83 million in all, as on the working family credits page | none |
| Adult dental | people 21 and over who report Medicaid, counted equally | the third of members the survey misses are adults who qualify and don't report it |
| General Assistance | adults with a disability and no children at home who report public assistance | adults who would qualify by income and disability |
| Luxury home tax | the change in tax by price band, on people who own and live in homes of that value | how often the seller lives in the home comes from the tax rolls instead of the buyers; and every other owner is a Hawaiʻi household |

**SNAP:** from October 2027 the state pays part of the benefits, 15% at Hawaiʻi's last error rate. It can't lower the benefits
itself. If it doesn't pay, it has to serve fewer people or leave the program, so the row assumes benefits fall in proportion.

**Luxury home tax:** the seller pays it. "Outside" is everyone who doesn't live in the home they sell: second homes, rentals,
companies, people who live elsewhere. When every one of them is counted as a Hawaiʻi household, and spread like the national owners
of $1 million or more in other homes, the lowest fifth's share is 5 cents and the top fifth's 77.

### The rule

It was written after a first look at the main numbers and before the margins and most second readings. A claim has to hold in every
reading, under both rankings, with the 90% sampling margin taken against it:

- **A cut:** the lowest fifth loses at least twice what it would pay of the excise tax.
- **The luxury home tax:** the lowest fifth pays no more than its share of the excise tax. The row is printed either way, because it
  is one of the priority bills; the rule decides what can be said about it.

Four of the five cuts hold in every case. Two things are left out:

- **Child care subsidies** hold in five of six cases. They fail when all the money is treated as Preschool Open Doors and
  households are ranked. That is a fair case: the state pays for Open Doors by itself, the other subsidies are federal, and since
  July 2025 it takes families up to 500% of the poverty guideline. The Department of Human Services knows its families' incomes, and
  that would settle it.
- **Adult mental health care** can't be placed. The state publishes nothing on its clients' incomes, and the survey doesn't ask.

### If someone pushes on the luxury home tax

- **Some low-income people own expensive homes.** In the survey, 11% of the homes worth $2 million or more that owners live in belong
  to the lowest fifth. That is probably too many: the survey has twice as many of these homes as the county tax rolls (19,311
  against 9,806), and nationally the lowest fifth holds about 1% of their value. The tax is due only when a home is sold.
- **It lowers the tax on homes under about $2 million,** by $6 million a year.
- **As drafted, it doesn't help the general fund.** It raises $78 million in fiscal year 2028, but the general fund's part falls from
  $76 million to $49 million; the money goes to housing, Hawaiian home lands and land conservation. The row says who pays, not what
  it would save from being cut.

### The last time

In 2009 and 2010 the state cut most of these:

| Program | What happened |
|---|---|
| General Assistance | the monthly payment, as high as $469 in 2007, was cut to $234 for April through June 2009 ([DHS 2015 report, p. 13](https://humanservices.hawaii.gov/wp-content/uploads/2016/01/2016-DHS-Annual-Report.FINAL_.pdf)); it was $450 from July, $300 from November and $353 from July 2010 ([DHS 2010 report, p. 25](https://files.hawaii.gov/dhs/main/reports/AnnualReports/DHSAnnualReport2010.pdf)) |
| Adult dental | emergencies only from [August 2009](https://archives.starbulletin.com/content/20090726_State_carves_dental_aid_for_adults) until [January 2023](https://www.hiphi.org/dental-coverage-restored-for-adults-with-medicaid/) |
| Mental health | case management was capped and fewer people qualified from [July 2009](https://the.honoluluadvertiser.com/article/2009/Mar/13/ln/hawaii903130373.html); spending fell by [more than $20 million](https://the.honoluluadvertiser.com/article/2010/Feb/18/ln/hawaii2180327.html) |
| Child care subsidies | payments were cut from February 2010, and by June [about 700 fewer families](https://the.honoluluadvertiser.com/article/2010/Jun/02/ln/hawaii6020332.html) had one, leaving about 7,000 |

The governor's December 2026 budget cuts none of these programs, so call the program cuts possible, not proposed. The credits are
different: they end after 2027 unless the Legislature extends them.

## Limits

1. **An even cut is an illustration.** Real cuts fall on particular programs, and the named ones above land harder on the lowest
   fifth.
2. **Cost is not value.** The cut and the excise tax tie if the lowest fifth values these services at 23 cents per dollar of cost
   (30 cents under the check ranking). For Medicaid alone it is 16 cents (18 cents under the check ranking), and the
   [main study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8081392/) puts members' own value at roughly 20 to 48 cents. That is the
   thinnest margin here.
3. **Only users are counted.** State workers who would lose pay, and everyone who gains from other people's schooling and health, are
   not.
4. **Lost federal money is left out.** Each state dollar cut from Medicaid gives up at least $1.40 in federal money, so the
   real loss is larger.
5. **The survey misses a third of Medicaid members.** Scaling up the members it finds changes no share, so what matters is who the
   missing ones are. More people qualify and don't report it (162,000) than are missing (138,000), and 58% of them are in the
   lowest fifth, against 42% of the members who do report it. The main result assumes the missing are like the ones found, which is
   the more cautious of the two readings.
6. **The survey counts a third more public college students than UH enrolls.** It can't say which university they attend, so some
   are probably taking classes from public universities elsewhere. Graduate students are overcounted most, so the main result
   weights undergraduates and graduates to UH's own counts.
7. **UH money is spread equally per student.** The four-year campuses cost about twice as much per student as the community
   colleges, whose students probably have lower incomes. The survey can't tell the campuses apart. The first extreme covers this.
8. **Some students look poor and aren't.** College students living on their own often land in the lowest fifth. Read UH as its own
   row.
9. **Shared homes look richer than they are.** The survey pools everyone's income, so a low-income family living with grandparents can
   land in the middle.
10. **The years don't line up.** Services use 2020–24, the excise tax FY2025 collections and 2024 incomes, the income tax and capital
    gains 2027, the budget FY2027. Shares move slowly, so the comparison holds; the dollars per household are approximate.
11. **General Assistance rests on 237 survey records,** and the survey's question covers every kind of cash aid. The margin on the
    lowest fifth is 8 cents, the widest here. It finds 4,043 people; the state counts about 4,850 a month.
12. **Dental money is counted equally per adult member,** not by who sees a dentist.

## Refreshing

`.venv/bin/python analyses/cuts_or_taxes.py`, then `.venv/bin/python analyses/named_cuts.py`, about 10 seconds each. The second
reads the first's tables. They need the 2020–24 and 2024 survey files in `packages/data/raw/`. Tests fail if the main numbers in
this note stop matching the tables.

| Input | Changes | Where |
|---|---|---|
| General fund budget by program | each budget act, and after vetoes | `data/cuts_or_taxes/general_fund_fy2027.csv`, checksum in `inputs.yaml` |
| Medicaid spending by group | each winter (MACPAC MACStats, Exhibit 21) | `inputs.yaml` |
| Federal match | each November (Federal Register) | `inputs.yaml` |
| UH, school and low-income student counts | each fall or winter | `inputs.yaml`, `state_spending/inputs.yaml` |
| Capital gains and Act 24 | when the published pages are rebuilt | the code and `site/data/capital-gains/` |
| Poverty guideline | each January (Federal Register); match it to the survey's year | `inputs.yaml` |
| SNAP: the state's share | each June, with the payment error rate | `named_inputs.yaml` |
| Child care, General Assistance: children, clients, limits | each December, with the governor's budget | `named_inputs.yaml` |
| Program budgets | each December, when the budget book is added | `state_spending/data/lines.csv` |
| Luxury home tax | when a 2027 bill is introduced: check its brackets and where the money goes | `analyses/forecast_conveyance_sb3028.py` |

Sources with links are in `data/cuts_or_taxes/inputs.yaml` and `named_inputs.yaml`.
