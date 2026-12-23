"""Tests for ``tax_modeler.benefits.school_lunch.compute_school_lunch_for_units``."""
from __future__ import annotations

import logging
import re
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from tax_modeler.benefits._fpl import hawaii_fpl
from tax_modeler.benefits.school_lunch import (
    SCHOOL_COLUMNS,
    compute_school_lunch_for_units,
    count_students,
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


# --- Act 139, SLH 2025, and who is a student ------------------------------------------------------

FREE, REDUCED, PRICE_K8, PRICE_HIGH = 4.87 * 180, 4.47 * 180, 2.50 * 180, 2.75 * 180
RATIOS = (1.29, 1.31, 1.84, 1.86, 2.99, 3.01)
# law year -> value of one meal-year at each of RATIOS, for a public PreK-8, public 9-12 and private student
FEDERAL = (FREE, REDUCED, REDUCED, 0.0, 0.0, 0.0)
PHASE_1 = (FREE, FREE, FREE, 0.0, 0.0, 0.0)
PUBLIC = {
    2024: (FEDERAL, FEDERAL),
    2025: (FEDERAL, FEDERAL),
    2026: (PHASE_1, PHASE_1),
    2027: ((FREE, FREE, FREE, PRICE_K8, PRICE_K8, 0.0), (FREE, FREE, FREE, PRICE_HIGH, PRICE_HIGH, 0.0)),
    2031: ((FREE, FREE, FREE, PRICE_K8, PRICE_K8, 0.0), (FREE, FREE, FREE, PRICE_HIGH, PRICE_HIGH, 0.0)),
}


def _household(status: str, ratio: float, students: tuple[int, int, int]) -> dict:
    n = 3
    size = (2 if status == "married_filing_jointly" else 1) + n
    return {"filing_status": status, "num_dependents": n, "income": ratio * hawaii_fpl(2025, household_size=size),
            **dict(zip(SCHOOL_COLUMNS, students, strict=True))}


@pytest.mark.parametrize("status", ["single", "head_of_household", "married_filing_jointly",
                                    "married_filing_separately"])
@pytest.mark.parametrize("law_year", sorted(PUBLIC))
def test_eligibility_and_value_by_limit_and_school(status, law_year):
    k8, high = PUBLIC[law_year]
    for column, students, expected in ((0, (1, 0, 0), k8), (1, (0, 1, 0), high), (2, (0, 0, 1), FEDERAL)):
        df = _frame([_household(status, ratio, students) for ratio in RATIOS])
        out = compute_school_lunch_for_units(df, tax_year=2025, law_year=law_year)
        assert list(out["school_lunch_amount"]) == pytest.approx(list(expected)), column


def test_valued_at_the_price_there_is_no_step_until_300_percent():
    df = _frame([_household("single", ratio, (1, 1, 1)) for ratio in RATIOS])
    params = replace(hawaii_school_lunch_parameters(2025, law_year=2027), public_free_as_price=True)
    got = list(compute_school_lunch_for_units(df, tax_year=2025, params=params)["school_lunch_amount"])
    public = PRICE_K8 + PRICE_HIGH
    assert got == pytest.approx([public + f for f in FEDERAL[:3]] + [public, public, 0.0])


def _persons() -> pd.DataFrame:
    """One household: the filer, then children by (age, SCH, SCHG)."""
    rows = [(35, 1, None), (3, 2, 1), (5, 2, 2), (13, 2, 10), (14, 2, 11), (18, 2, 14),
            (8, 3, 5), (16, 1, None), (19, 2, 15), (2, None, None)]
    return pd.DataFrame([{"person_id": f"H1_{i}", "SERIALNO": "H1", "SPORDER": i, "AGEP": age, "SCH": sch,
                          "SCHG": grade} for i, (age, sch, grade) in enumerate(rows, start=1)])


def _claiming(ids: list[str], column: str = "dependent_person_ids") -> pd.DataFrame:
    return _frame([{"filing_status": "head_of_household", "num_dependents": len(ids), "income": 20_000,
                    column: ids}])


@pytest.mark.parametrize("column", ["dependent_person_ids", "dependents"])
def test_students_are_dependents_enrolled_in_k_to_12_by_school(column):
    """Preschool, college, a teenager out of school and an infant are not counted."""
    out = count_students(_claiming([f"H1_{i}" for i in range(2, 11)], column), _persons())
    assert [out[c].iloc[0] for c in SCHOOL_COLUMNS] == [2, 2, 1]   # K and 8th; 9th and 12th; private 3rd


def test_only_the_units_own_dependents_are_counted():
    out = count_students(_claiming(["H1_3"]), _persons())
    assert [out[c].iloc[0] for c in SCHOOL_COLUMNS] == [1, 0, 0]


def test_person_ids_are_built_from_serialno_and_sporder():
    out = count_students(_claiming(["H1_3"]), _persons().drop(columns="person_id"))
    assert out[SCHOOL_COLUMNS[0]].iloc[0] == 1


def test_compute_counts_from_persons_and_keeps_the_counts():
    units = _claiming(["H1_2", "H1_3", "H1_7"])          # preschool, kindergarten, private
    out = compute_school_lunch_for_units(units, tax_year=2025, persons=_persons())
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(2 * FREE)
    again = compute_school_lunch_for_units(out, tax_year=2025)
    assert again["school_lunch_amount"].iloc[0] == pytest.approx(2 * FREE)


def test_fallback_without_person_records_counts_school_ages_as_public(caplog):
    units = _frame([{"filing_status": "head_of_household", "num_dependents": 4, "income": 20_000,
                     "dependents_details": [{"age": 4}, {"age": 5}, {"age": 17}, {"age": 18}]}])
    with caplog.at_level(logging.WARNING):
        out = compute_school_lunch_for_units(units, tax_year=2025)
    assert [out[c].iloc[0] for c in SCHOOL_COLUMNS] == [1, 1, 0]
    assert "no person records" in caplog.text


def test_fallback_without_ages_counts_every_dependent():
    df = _frame([{"filing_status": "single", "num_dependents": 2, "income": 20_000}])
    assert compute_school_lunch_for_units(df, tax_year=2025)["school_lunch_amount"].iloc[0] == pytest.approx(2 * FREE)


def test_persons_without_school_fields_fall_back(caplog):
    with caplog.at_level(logging.WARNING):
        out = compute_school_lunch_for_units(_claiming(["H1_3"]), tax_year=2025,
                                             persons=_persons().drop(columns=["SCH", "SCHG"]))
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(FREE)
    assert "cannot count students" in caplog.text


def test_the_law_year_defaults_to_the_tax_year():
    for year in (2024, 2025):
        assert hawaii_school_lunch_parameters(year).public_free_fpl_ratio == 0.0
    later = hawaii_school_lunch_parameters(2025, law_year=2027)
    assert (later.public_free_fpl_ratio, later.free_fpl_ratio, later.reduced_fpl_ratio) == (3.0, 1.30, 1.85)
    assert later.free_rate_per_meal == 4.87                  # the latest rates on file, not an invented one


def test_params_and_law_year_together_are_refused():
    with pytest.raises(ConfigError):
        compute_school_lunch_for_units(_frame([{"filing_status": "single", "num_dependents": 1, "income": 1}]),
                                       tax_year=2025, law_year=2027, params=hawaii_school_lunch_parameters(2025))


def test_forecast_callers_pass_the_persons_and_the_law_year():
    """A run that leaves out ``persons`` counts the wrong children, and one that holds the rate year back without
    ``law_year`` gets the old eligibility rule."""
    repo = Path(__file__).resolve().parents[2]
    call = re.compile(r"compute_school_lunch_for_units\([^)]*\)")
    calls = [(f.name, m.group(0)) for d in ("chain", "analyses", "scripts") for f in (repo / d).rglob("*.py")
             for m in call.finditer(f.read_text(encoding="utf-8"))]
    by_persons = {name for name, c in calls if "persons=persons" in c}
    assert by_persons == {"poverty_impact_report.py", "forecast_hi_eitc_revert_20.py",
                          "forecast_hr1_snap_medicaid.py", "forecast_working_family_credits.py"}
    # the cliff map recounts nothing: its frame carries the baseline's student counts
    assert [name for name, c in calls if "persons=persons" not in c] == ["benefit_cliff_map.py"]
    assert [c for _, c in calls if re.search(r"tax_year=(BENEFIT_YEAR|benefit_year)\b", c)
            and "law_year=" not in c and "params=" not in c] == []
