# Hawaiʻi benefit cliff map

Households with an earner, ACS 2020-24 population at TY2027. A raise is gross annual pay added to the highest earner, in $500 steps to $10,000. Standard errors are ACS sampling error only. Method and gaps: `BENEFIT_CLIFF_METHODOLOGY.md`. Written by `analyses/benefit_cliff_map.py`.

A cliff is a $500 step at which net resources fall. A deep cliff is a fall of $500 or more from the highest point reached.

## As received (the baseline's recipients)

| Measure | Households (SE) | Share (SE) | Median cliff depth |
|---|---:|---:|---:|
| metr 50plus next 2000 | 17,846 (670) | 4.6% (0.17 pts) |  |
| metr 80plus next 2000 | 1,736 (192) | 0.4% (0.05 pts) |  |
| metr 100plus next 2000 | 487 (122) | 0.1% (0.03 pts) |  |
| metr 50plus next 5000 | 18,418 (682) | 4.8% (0.17 pts) |  |
| metr 80plus next 5000 | 1,798 (183) | 0.5% (0.05 pts) |  |
| metr 100plus next 5000 | 288 (78) | 0.1% (0.02 pts) |  |
| cliff within 1000 | 748 (170) | 0.2% (0.04 pts) | $137 |
| cliff within 2000 | 1,453 (223) | 0.4% (0.06 pts) | $147 |
| cliff within 5000 | 3,887 (386) | 1.0% (0.10 pts) | $147 |
| cliff within 10000 | 7,836 (517) | 2.0% (0.13 pts) | $135 |
| deep cliff within 1000 | 248 (96) | 0.1% (0.02 pts) |  |
| deep cliff within 2000 | 562 (139) | 0.1% (0.04 pts) |  |
| deep cliff within 5000 | 1,224 (208) | 0.3% (0.05 pts) |  |
| deep cliff within 10000 | 2,545 (313) | 0.7% (0.08 pts) |  |

Median METR: next $1,000 34.0%, next $2,000 34.0%, next $5,000 34.0%, next $10,000 34.0%.

## Rules (full take-up among the eligible)

| Measure | Households (SE) | Share (SE) | Median cliff depth |
|---|---:|---:|---:|
| metr 50plus next 2000 | 56,785 (1,384) | 14.7% (0.35 pts) |  |
| metr 80plus next 2000 | 22,036 (920) | 5.7% (0.24 pts) |  |
| metr 100plus next 2000 | 11,292 (611) | 2.9% (0.16 pts) |  |
| metr 50plus next 5000 | 56,211 (1,396) | 14.5% (0.35 pts) |  |
| metr 80plus next 5000 | 24,254 (938) | 6.3% (0.24 pts) |  |
| metr 100plus next 5000 | 14,603 (704) | 3.8% (0.18 pts) |  |
| cliff within 1000 | 12,419 (591) | 3.2% (0.15 pts) | $1,208 |
| cliff within 2000 | 17,041 (689) | 4.4% (0.18 pts) | $1,079 |
| cliff within 5000 | 32,431 (1,008) | 8.4% (0.26 pts) | $495 |
| cliff within 10000 | 51,093 (1,397) | 13.2% (0.35 pts) | $313 |
| deep cliff within 1000 | 2,257 (294) | 0.6% (0.08 pts) |  |
| deep cliff within 2000 | 4,776 (413) | 1.2% (0.11 pts) |  |
| deep cliff within 5000 | 14,071 (672) | 3.6% (0.17 pts) |  |
| deep cliff within 10000 | 24,768 (941) | 6.4% (0.24 pts) |  |

Median METR: next $1,000 34.0%, next $2,000 34.0%, next $5,000 34.0%, next $10,000 34.0%.

## Sensitivity: child care, WIC and LIHEAP recipients spread at random

| Measure | Households (SE) | Share (SE) | Median cliff depth |
|---|---:|---:|---:|
| metr 50plus next 2000 | 18,843 (693) | 4.9% (0.17 pts) |  |
| metr 80plus next 2000 | 2,130 (198) | 0.6% (0.05 pts) |  |
| metr 100plus next 2000 | 770 (127) | 0.2% (0.03 pts) |  |
| metr 50plus next 5000 | 20,256 (725) | 5.2% (0.18 pts) |  |
| metr 80plus next 5000 | 2,514 (228) | 0.7% (0.06 pts) |  |
| metr 100plus next 5000 | 571 (127) | 0.1% (0.03 pts) |  |
| cliff within 1000 | 955 (199) | 0.2% (0.05 pts) | $177 |
| cliff within 2000 | 2,089 (247) | 0.5% (0.06 pts) | $410 |
| cliff within 5000 | 6,069 (470) | 1.6% (0.12 pts) | $412 |
| cliff within 10000 | 11,236 (594) | 2.9% (0.15 pts) | $408 |
| deep cliff within 1000 | 374 (103) | 0.1% (0.03 pts) |  |
| deep cliff within 2000 | 900 (146) | 0.2% (0.04 pts) |  |
| deep cliff within 5000 | 2,639 (340) | 0.7% (0.09 pts) |  |
| deep cliff within 10000 | 5,184 (495) | 1.3% (0.13 pts) |  |

Median METR: next $1,000 34.0%, next $2,000 34.0%, next $5,000 34.0%, next $10,000 34.0%.

## As received, plus Med-QUEST valued at the module's dollars for everyone eligible (labelled variant, not the headline)

| Measure | Households (SE) | Share (SE) | Median cliff depth |
|---|---:|---:|---:|
| metr 50plus next 2000 | 21,878 (663) | 5.7% (0.17 pts) |  |
| metr 80plus next 2000 | 6,331 (390) | 1.6% (0.10 pts) |  |
| metr 100plus next 2000 | 5,127 (389) | 1.3% (0.10 pts) |  |
| metr 50plus next 5000 | 27,919 (777) | 7.2% (0.19 pts) |  |
| metr 80plus next 5000 | 12,778 (545) | 3.3% (0.14 pts) |  |
| metr 100plus next 5000 | 11,413 (542) | 3.0% (0.14 pts) |  |
| cliff within 1000 | 3,360 (330) | 0.9% (0.09 pts) | $7,394 |
| cliff within 2000 | 6,035 (403) | 1.6% (0.10 pts) | $7,394 |
| cliff within 5000 | 14,717 (610) | 3.8% (0.16 pts) | $7,394 |
| cliff within 10000 | 28,114 (891) | 7.3% (0.23 pts) | $7,394 |
| deep cliff within 1000 | 2,860 (320) | 0.7% (0.08 pts) |  |
| deep cliff within 2000 | 5,202 (383) | 1.3% (0.10 pts) |  |
| deep cliff within 5000 | 12,316 (575) | 3.2% (0.15 pts) |  |
| deep cliff within 10000 | 23,910 (842) | 6.2% (0.21 pts) |  |

Median METR: next $1,000 34.0%, next $2,000 34.0%, next $5,000 34.0%, next $10,000 34.0%.

## What drives the nearest cliff (within $5,000)

| Variant | Program | Households (SE) | Share of cliffs | Median depth | Median raise to recover |
|---|---|---:|---:|---:|---:|
| as_received | food_excise_credit | 1,676 (263) | 43.1% | $91 | $4,000 |
| as_received | snap | 1,578 (249) | 40.6% | $1,023 | $5,000 |
| as_received | school_lunch | 363 (157) | 9.3% | $148 | $3,000 |
| as_received | housing | 270 (53) | 6.9% | $17 | $4,000 |
| medicaid_valued | medicaid | 11,062 (543) | 75.2% | $7,479 | $8,000 |
| medicaid_valued | snap | 1,545 (245) | 10.5% | $1,023 | $5,000 |
| medicaid_valued | food_excise_credit | 1,518 (271) | 10.3% | $100 | $4,000 |
| medicaid_valued | school_lunch | 363 (157) | 2.5% | $148 | $3,000 |
| medicaid_valued | housing | 229 (48) | 1.6% | $15 | $3,500 |
| rules | housing | 8,792 (590) | 27.1% | $806 | $4,500 |
| rules | snap | 8,639 (496) | 26.6% | $264 | $4,500 |
| rules | childcare | 3,721 (357) | 11.5% | $8,485 | $7,000 |
| rules | liheap | 3,363 (347) | 10.4% | $114 | $3,000 |
| rules | wic | 2,654 (298) | 8.2% | $1,330 | $6,000 |
| rules | school_lunch | 2,207 (272) | 6.8% | $524 | $3,500 |
| rules | food_excise_credit | 1,877 (301) | 5.8% | $137 | $4,500 |
| rules | hi_renters | 1,178 (243) | 3.6% | $200 | $4,500 |
| spread | wic | 2,026 (269) | 33.4% | $1,157 | $5,500 |
| spread | food_excise_credit | 1,711 (261) | 28.2% | $85 | $4,000 |
| spread | snap | 1,569 (249) | 25.8% | $1,023 | $5,000 |
| spread | school_lunch | 363 (157) | 6.0% | $148 | $3,000 |
| spread | housing | 279 (54) | 4.6% | $20 | $4,000 |
| spread | childcare | 85 (46) | 1.4% | $15,263 | $8,000 |
| spread | liheap | 36 (28) | 0.6% | $28 | $4,500 |

## Med-QUEST eligibility lost (not in the figures above except the labelled variant)

| Raise | Households (SE) | Persons (SE) |
|---|---:|---:|
| $1,000 | 2,405 (298) | 3,167 (425) |
| $2,000 | 4,386 (370) | 5,819 (549) |
| $5,000 | 10,336 (530) | 14,012 (793) |
| $10,000 | 20,665 (784) | 29,291 (1,328) |

## How much the step size matters

A fall smaller than one step's after-tax raise does not show as a cliff, so the count of cliffs depends on the step. Deep cliffs depend on it less.

| Variant | Measure | $100 steps | $500 steps | $1,000 steps |
|---|---|---:|---:|---:|
| as_received | cliff within 2000 | 8,922 | 1,453 | 636 |
| as_received | cliff within 10000 | 42,952 | 7,836 | 3,403 |
| as_received | deep cliff within 2000 | 580 | 562 | 489 |
| as_received | deep cliff within 10000 | 2,891 | 2,545 | 2,389 |
| rules | cliff within 2000 | 25,163 | 17,041 | 13,530 |
| rules | cliff within 10000 | 74,893 | 51,093 | 36,579 |
| rules | deep cliff within 2000 | 4,977 | 4,776 | 4,330 |
| rules | deep cliff within 10000 | 26,089 | 24,768 | 22,978 |

## Checks

| Check | Value |
|---|---:|
| households (sample) | 25,337.000 |
| households, weighted | 492,430.000 |
| households with an earner, weighted | 386,430.000 |
| households with no earner (out of scope), weighted | 106,000.000 |
| largest household gap between raise-0 recomputation and baseline, $ | 0.011 |
| SNAP dollar scale applied to the formula | 0.756 |
| SNAP recipient households, weighted | 78,430.000 |
| SNAP reporters failing the gross test (benefit held flat), weighted | 22,655.000 |
| earner households with Social Security (tax on it not raised), weighted | 100,145.000 |
| as_received: earner households receiving snap, weighted | 51,631.000 |
| as_received: earner households receiving childcare, weighted | 3,007.000 |
| as_received: earner households receiving wic, weighted | 20,074.000 |
| as_received: earner households receiving liheap, weighted | 4,361.000 |
| as_received: earner households receiving housing, weighted expected | 10,296.773 |
| rules: earner households receiving snap, weighted | 63,356.000 |
| rules: earner households receiving childcare, weighted | 62,490.000 |
| rules: earner households receiving wic, weighted | 49,847.000 |
| rules: earner households receiving liheap, weighted | 113,746.000 |
| rules: earner households receiving housing, weighted expected | 44,222.000 |
| spread: earner households receiving snap, weighted | 51,631.000 |
| spread: earner households receiving childcare, weighted | 3,165.000 |
| spread: earner households receiving wic, weighted | 22,718.000 |
| spread: earner households receiving liheap, weighted | 4,719.000 |
| spread: earner households receiving housing, weighted expected | 10,296.773 |
| as_received: median household income of childcare recipients, share of FPL | 1.098 |
| rules: median household income of childcare eligibles, share of FPL | 2.022 |
| as_received: median household income of wic recipients, share of FPL | 1.421 |
| rules: median household income of wic eligibles, share of FPL | 1.692 |
| as_received: median household income of liheap recipients, share of FPL | 3.019 |
| rules: median household income of liheap eligibles, share of FPL | 2.659 |
| Med-QUEST value falls within $10,000 with no one losing eligibility (65+ category switch), weighted | 1,033.000 |
