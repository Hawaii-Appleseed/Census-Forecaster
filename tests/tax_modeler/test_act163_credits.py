"""Act 163 (2023) credit schedules and their December 31, 2027 sunset.

HRS §235-55.75(a) and §235-55.85(b) are "[Repeal and reenactment on
December 31, 2027. L 2023, c 163, §5.]": 40% EITC and the doubled food/excise
table for TY2023-2027, then the pre-Act-163 text again from TY2028.
"""
from __future__ import annotations

import pandas as pd
import pytest
from tax_modeler.credits.hi_eitc import hawaii_eitc_parameters
from tax_modeler.credits.hi_food_excise import compute_hi_food_excise_for_units


@pytest.mark.parametrize("year,rate,refundable", [
    (2022, 0.20, False),   # Act 107 (2017)
    (2023, 0.40, True),    # Act 114 (2022) refundable + Act 163 (2023) 40%
    (2027, 0.40, True),
    (2028, 0.20, True),    # Act 163 repealed; Act 114 text reenacted
    (2031, 0.20, True),
])
def test_hi_eitc_rate_by_year(year, rate, refundable):
    p = hawaii_eitc_parameters(year)
    assert (p.rate_of_federal, p.refundable) == (rate, refundable)


def _unit(income, status="single", deps=0):
    return pd.DataFrame({"income": [income], "filing_status": [status], "num_dependents": [deps]})


@pytest.mark.parametrize("income,status,deps,act163,prior", [
    (4_000, "single", 0, 220, 110),
    (14_999, "single", 0, 220, 85),
    (15_000, "single", 0, 200, 70),        # "$15,000 under $20,000"
    (29_999, "single", 0, 140, 55),
    (35_000, "single", 0, 110, 0),         # prior law ends at $30,000 for singles
    (40_000, "single", 0, 0, 0),
    (35_000, "head_of_household", 1, 2 * 110, 2 * 45),
    (46_000, "married_filing_jointly", 1, 3 * 90, 3 * 35),
    (55_000, "married_filing_jointly", 2, 4 * 70, 0),
    (60_000, "married_filing_jointly", 2, 0, 0),
])
def test_food_excise_statutory_tables(income, status, deps, act163, prior):
    u = _unit(income, status, deps)
    assert compute_hi_food_excise_for_units(u, tax_year=2025)["hi_food_excise_amount"].iloc[0] == act163
    assert compute_hi_food_excise_for_units(u, tax_year=2028)["hi_food_excise_amount"].iloc[0] == prior
    assert compute_hi_food_excise_for_units(u, tax_year=2022)["hi_food_excise_amount"].iloc[0] == prior


def test_food_excise_tests_federal_agi_not_total_income():
    # §235-55.85(g): federal AGI. A retiree with $36,000 of income, $24,000 of it untaxed Social Security,
    # has federal AGI of $12,000 and qualifies at the bottom of the table; on total income, $36,000, the
    # credit was the $30,000-to-$40,000 row's (Act 163) or nothing (prior law).
    u = _unit(36_000).assign(federal_agi=12_000)
    assert compute_hi_food_excise_for_units(u, tax_year=2025)["hi_food_excise_amount"].iloc[0] == 220
    assert compute_hi_food_excise_for_units(u, tax_year=2028)["hi_food_excise_amount"].iloc[0] == 85
    # A frame without federal AGI still scores on ``income``.
    assert compute_hi_food_excise_for_units(_unit(36_000), tax_year=2025)["hi_food_excise_amount"].iloc[0] == 110


@pytest.mark.parametrize("year,expected", [(2022, 3 * 35), (2025, 3 * 90), (2027, 3 * 90), (2028, 3 * 35)])
def test_liability_and_legacy_paths_use_the_statute(year, expected):
    """liability/hawaii.py (hi_low_income_credit) and the legacy
    adjustments/hawaii_credits.py path both route through credits.hi_food_excise."""
    from tax_modeler.adjustments.hawaii_credits import HawaiiTaxCredits
    from tax_modeler.liability.hawaii import NO_ITEMIZING, calculate_hawaii_tax

    unit = {"filing_status": "married_filing_jointly", "income": 46_000, "num_dependents": 1}
    r = calculate_hawaii_tax(unit, tax_year=year, deduction_params=NO_ITEMIZING)
    assert r["hi_low_income_credit"] == expected
    assert r["hi_tax_liability"] == pytest.approx(r["hi_tax_before_credits"] - expected)
    assert HawaiiTaxCredits(year).food_excise_tax_credit(46_000, "married_filing_jointly", 1) == expected


def _people(rows):
    cols = ["person_id", "RELSHIPP", "AGEP", "SCH", "PINCP", "SSP", "SSIP", "PAP", "MIG", "MIGSP"]
    return pd.DataFrame(rows, columns=cols)


def test_qualified_exemption_share_applies_the_statutes_limits():
    from tax_modeler.credits.hi_food_excise import qualified_exemption_share

    persons = _people([
        ("h", 20, 45, 1, 30_000, 0, 0, 0, 1, None),        # householder, here all year
        ("k", 25, 20, 2, 3_000, 0, 0, 0, 1, None),         # her son, 20, in college: a qualifying child
        ("g", 29, 70, 1, 2_000, 18_000, 0, 0, 1, None),    # her father: gross income $2,000, a qualifying relative
        ("r", 34, 30, 1, 2_000, 0, 0, 0, 1, None),         # a roommate: not a relative
        ("m", 20, 40, 1, 25_000, 0, 0, 0, 3, 6),           # moved from California within the year
        ("d", 25, 10, 2, 0, 0, 0, 0, 1, None),             # his child, here all year
    ])
    units = pd.DataFrame({
        "primary_filer_id": ["h", "k", "g", "r", "m"],
        "secondary_filer_id": [None] * 5,
        "dependent_person_ids": [[], [], [], [], ["d"]],
        "filing_status": ["single", "single", "single", "single", "head_of_household"],
        "num_dependents": [0, 0, 0, 0, 1],
    })
    share = qualified_exemption_share(units, persons)
    assert share.tolist() == [1.0, 0.0, 0.0, 1.0, (0.25 + 1.0) / 2]
    priced = compute_hi_food_excise_for_units(
        units.assign(income=[4_000] * 5, food_qualified_share=share), tax_year=2025)["hi_food_excise_amount"]
    assert priced.tolist() == [220, 0, 0, 220, 2 * 220 * (1.25 / 2)]
