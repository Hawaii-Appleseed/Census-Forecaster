# state_spending: the general fund lines the state's plan leaves flat

The governor's budget plans six years ahead, but most general fund lines repeat the same dollar amount after the first two. This folder tests what would have come closer to the budgets later enacted.

**Result (2026-12-23): stop.** Growing each line with wages, prices and caseload beat the state's flat line, but not a plain 3% a year. A line-by-line baseline is not worth building. What is left is the table below.

It sits outside every workspace package, like `tax_law/`: nothing here moves a published number.

## Today's flat lines

<!-- today -->
The plan holds 152 general fund lines at their FY2029 amount through FY2033: $5.7 billion of $11.8 billion. In millions of dollars:

| | FY2029 and FY2033 in the plan | Added in FY2033 at 2% a year | At 3% | At 4% |
|---|---:|---:|---:|---:|
| School-based budgeting, the main school budget (EDN100) | 1,333 | 110 | 167 | 226 |
| Special education and student support (EDN150) | 588 | 48 | 74 | 100 |
| School support: meals, buses, repairs (EDN400) | 421 | 35 | 53 | 71 |
| UH Mānoa (UOH100) | 335 | 28 | 42 | 57 |
| UH community colleges (UOH800) | 212 | 18 | 27 | 36 |
| Charter schools (EDN600) | 180 | 15 | 23 | 31 |
| Adult mental health, inpatient (HTH430) | 154 | 13 | 19 | 26 |
| Developmental disabilities (HTH501) | 135 | 11 | 17 | 23 |
| Adult mental health, outpatient (HTH420) | 104 | 9 | 13 | 18 |
| Instructional support (EDN200) | 93 | 8 | 12 | 16 |
| General support for self-sufficiency services (HMS903) | 89 | 7 | 11 | 15 |
| UH systemwide support (UOH900) | 71 | 6 | 9 | 12 |
| Child and adolescent mental health (HTH460) | 65 | 5 | 8 | 11 |
| Emergency medical services (HTH730) | 63 | 5 | 8 | 11 |
| Child protective services (HMS301) | 63 | 5 | 8 | 11 |
| The other 137 lines | 1,786 | 147 | 224 | 303 |
| **All flat lines** | **5,692** | **469** | **714** | **967** |
<!-- /today -->

- **Which column to use:** at this distance, four years past the request, 4% would have missed by least in past plans (3.1% to 4.5% a year in the three plans without the December 2020 COVID cut). 3% is the cautious reading; 2% fit no past plan at this distance. These rates were found after the fact.
- **It is not a forecast, and not only the cost of today's services.** Past increases include new programs. As a group, the lines held flat grew about 5% a year (6 to 8% counting the December 2020 plan).
- **Raises:** the plan has a separate, unexplained line, "other expenditures/adjustments", of $155 million in FY2029 and $233 million in FY2033. If it is a reserve for raises, it covers part of this.
- **Not in the table:** Medicaid, debt service, pensions and health premiums, which the plan does grow.

## The test

Five plans (December 2014, 2016, 2018, 2020 and 2022), every general fund line of $1 million or more that the plan held flat, against the budget later in force for the same program. The miss is the dollars off, over the later budgets.

| | Comparisons | Later budgets above the flat line | Miss: flat line | Miss: 3% a year | Miss: wages, prices and caseload |
|---|---:|---:|---:|---:|---:|
| Two years past the request | 648 | 15.7% | 17.6% | 15.2% | 15.6% |
| Four years past | 501 | 27.9% | 25.0% | 18.8% | 20.1% |
| Two years, without the December 2020 plan | 521 | 10.4% | 14.1% | 12.1% | 12.1% |
| Four years, without the December 2020 plan | 372 | 21.1% | 21.1% | 15.1% | 16.0% |

- **Why the rule lost:** it grew lines about 2 to 3% a year, and they rose faster than that. The school enrollment counts made almost no difference. The rule used ten-year average pay growth; raises already signed at the time were not tried.
- **Where the increase came from:** four years out, seven Department of Education and University of Hawaiʻi lines account for 62% of it. The main school budget (EDN100) came in higher in 9 of 9 comparisons.
- **The verdict is the same** in the departments not looked at before, without programs that moved or split, with a five-year window, and with any one plan left out.

The rules were committed before the table of lines existed (9060f24, then 5d49dab) and have not changed. `rules.yaml` has them, `inputs.yaml` the pay, price and enrollment series with their sources, `data/results.json` every score.

## What to know before using it

- **3% was not a blind choice.** It had already done well in education, human services and UH. The rule had not been scored anywhere.
- **"Budget in force" is column 2 of the later book.** In total it matches that year's budget act (within 0.8% in six books; the December 2022 book prints no total to check), but single programs can differ. It leaves out raises passed in their own acts, about $200 million for FY2027. A plan's starting figure also leaves out raises not yet settled, so most of this evens out, except for the December 2022 plan. Using the budget act for FY2027, or adding those raises to it, still gives a stop.
- **Few independent tests:** five plans with overlapping years, one COVID cut and one inflation spike.
- **One automatic match is wrong:** highways administration (TRN595, $1 million) was paired with a health office (HTH595) because the numbers and titles are alike. Leaving it out moves no figure by more than 0.1 point.
- **17 comparisons have no later budget** for the program and are listed, not scored. The largest are statewide collective bargaining ($36 million), the Sheriff ($22 million; its old ID stayed on as an empty line after the move to Law Enforcement) and technology services ($21 million, folded into another program).
- Medicaid (HMS401) was not held flat in any of the five plans, so the Med-QUEST member projections were never used.

## The table of lines

`data/lines.csv`: 1,377 program lines from the biennium budgets of December 2014 to 2026, with eight fiscal years each. The three oldest books are poor scans, so every page was read twice, from the PDF's text and with the Mac's text recognition, and settled by the books' own sums. All 144 department totals match the print to the dollar, and so do the statewide request totals. `how` says what settled each figure; `data/fixes.csv` holds the two places settled by hand.

```
python -m state_spending today            # the table above
python -m state_spending score            # the backtest; --write saves it
```

To add a book, download its volumes to `BOOKS/<year>/<volume>.pdf`, then, on a Mac:

```
uv run --no-project --with pymupdf --with pyobjc-framework-Vision python state_spending/vision.py BOOKS OCR
uv run --no-project --with pymupdf python -m state_spending.books BOOKS OCR CACHE --links LINKS
```

`data/books.csv` has the address and checksum of every volume used. The PDFs are not kept. The next biennium book is due in December 2028.
