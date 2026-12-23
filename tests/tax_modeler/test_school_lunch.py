"""Tests for ``tax_modeler.benefits.school_lunch.compute_school_lunch_for_units``."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest
from tax_modeler.benefits._fpl import hawaii_fpl
from tax_modeler.benefits.school_lunch import (
    compute_school_lunch_for_units,
    hawaii_school_lunch_parameters,
)
from tax_modeler.errors import ConfigError


def _frame(rows):
    return pd.DataFrame(rows)


def test_no_kids_no_lunch():
    df = _frame([{
        "filing_status": "single", "num_dependents": 0, "income": 15_000,
    }])
    out = compute_school_lunch_for_units(df, tax_year=2024)
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(0.0, abs=1e-6)


def test_low_income_with_kids_gets_free_rate():
    """A single mother at $20k income with 2 kids gets free meals × 180 days × 2."""
    df = _frame([{
        "filing_status": "head_of_household", "num_dependents": 2, "income": 20_000,
    }])
    out = compute_school_lunch_for_units(df, tax_year=2024)
    p = hawaii_school_lunch_parameters(2024)
    expected = p.free_rate_per_meal * p.school_days * 2
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(expected, rel=1e-4)


def test_reduced_price_band():
    """A 1-kid family at 150% FPL (between 130% and 185%) gets reduced rate."""
    df = _frame([{
        "filing_status": "head_of_household", "num_dependents": 1, "income": 35_000,
    }])
    out = compute_school_lunch_for_units(df, tax_year=2024)
    p = hawaii_school_lunch_parameters(2024)
    expected_reduced = p.reduced_rate_per_meal * p.school_days * 1
    # Should be reduced, not free.
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(expected_reduced, rel=1e-3)


def test_high_income_no_lunch_resource():
    df = _frame([{
        "filing_status": "single", "num_dependents": 2, "income": 200_000,
    }])
    out = compute_school_lunch_for_units(df, tax_year=2024)
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(0.0, abs=1e-6)


def test_year_specific_rates():
    """TY2022 Hawaii rates differ from TY2024."""
    df = _frame([{
        "filing_status": "head_of_household", "num_dependents": 1, "income": 15_000,
    }])
    out_22 = compute_school_lunch_for_units(df, tax_year=2022)
    out_24 = compute_school_lunch_for_units(df, tax_year=2024)
    assert out_22["school_lunch_amount"].iloc[0] < out_24["school_lunch_amount"].iloc[0]


# --- Act 139, SLH 2025: who eats free in Hawaiʻi ------------------------------------------------

FREE, REDUCED = 4.87 * 180, 4.47 * 180
# (law year, [(multiple of poverty, meal value at that income)])
LIMITS = [
    (2024, [(1.30, FREE), (1.31, REDUCED), (1.85, REDUCED), (1.86, 0.0), (3.00, 0.0)]),
    (2025, [(1.30, FREE), (1.31, REDUCED), (1.85, REDUCED), (1.86, 0.0), (3.00, 0.0)]),
    (2026, [(1.30, FREE), (1.31, FREE), (1.85, FREE), (1.86, 0.0), (3.00, 0.0)]),
    (2027, [(1.86, FREE), (2.99, FREE), (3.00, FREE), (3.01, 0.0)]),
    (2028, [(2.99, FREE), (3.01, 0.0)]),
    (2031, [(2.99, FREE), (3.01, 0.0)]),
]


@pytest.mark.parametrize("status", ["single", "head_of_household", "married_filing_jointly",
                                    "married_filing_separately"])
@pytest.mark.parametrize(("law_year", "points"), LIMITS)
def test_eligibility_at_each_limit(status, law_year, points):
    size = (2 if status == "married_filing_jointly" else 1) + 2
    poverty = hawaii_fpl(2025, household_size=size)
    df = _frame([{"filing_status": status, "num_dependents": 2,
                  # a dollar inside the limit for the values at it, to keep the ratio's rounding out
                  "income": ratio * poverty - 1} for ratio, _ in points])
    out = compute_school_lunch_for_units(df, tax_year=2025, law_year=law_year)
    assert list(out["school_lunch_amount"]) == pytest.approx([2 * value for _, value in points])


def test_the_law_year_defaults_to_the_tax_year():
    for year, ratios in ((2025, (1.30, 1.85)), (2024, (1.30, 1.85))):
        p = hawaii_school_lunch_parameters(year)
        assert (p.free_fpl_ratio, p.reduced_fpl_ratio) == ratios
    later = hawaii_school_lunch_parameters(2025, law_year=2027)
    assert (later.free_fpl_ratio, later.reduced_fpl_ratio) == (3.0, 3.0)
    assert later.free_rate_per_meal == 4.87                  # the latest rates on file, not an invented one


def test_params_and_law_year_together_are_refused():
    with pytest.raises(ConfigError):
        compute_school_lunch_for_units(_frame([{"filing_status": "single", "num_dependents": 1, "income": 1}]),
                                       tax_year=2025, law_year=2027, params=hawaii_school_lunch_parameters(2025))


def test_callers_that_hold_the_rate_year_back_name_the_law_year():
    """A run that models a later year with the 2025 rates must say so, or it gets the old eligibility rule."""
    repo = Path(__file__).resolve().parents[2]
    held = re.compile(r"compute_school_lunch_for_units\([^)]*tax_year=(BENEFIT_YEAR|benefit_year)\b[^)]*\)")
    calls = [(f.name, m.group(0)) for d in ("chain", "analyses", "scripts") for f in (repo / d).rglob("*.py")
             for m in held.finditer(f.read_text(encoding="utf-8"))]
    assert {name for name, _ in calls} == {"benefit_cliff_map.py", "forecast_hr1_snap_medicaid.py",
                                           "forecast_working_family_credits.py"}
    assert [c for c in calls if "law_year=" not in c[1]] == []
