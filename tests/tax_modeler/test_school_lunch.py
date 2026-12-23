"""Tests for ``tax_modeler.benefits.school_lunch.compute_school_lunch_for_units``."""
from __future__ import annotations

import logging
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tax_modeler.benefits._fpl import hawaii_fpl
from tax_modeler.benefits.school_lunch import (
    NEWLY_FREE_HIGH,
    SCHOOL_BASE_BAND,
    SCHOOL_COLUMNS,
    certification_rates,
    compute_school_lunch_for_units,
    count_students,
    hawaii_school_lunch_parameters,
    school_meal_anchors,
)
from tax_modeler.errors import ConfigError

ALL = {"full_participation": True}          # the eligibility rules alone: every eligible student eats


def _frame(rows):
    return pd.DataFrame(rows)


def test_no_kids_no_lunch():
    df = _frame([{
        "filing_status": "single", "num_dependents": 0, "income": 15_000,
    }])
    out = compute_school_lunch_for_units(df, tax_year=2024, overrides=ALL)
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(0.0, abs=1e-6)


def test_low_income_with_kids_gets_free_rate():
    """A single mother at $20k income with 2 kids gets free meals × 180 days × 2."""
    df = _frame([{
        "filing_status": "head_of_household", "num_dependents": 2, "income": 20_000,
    }])
    out = compute_school_lunch_for_units(df, tax_year=2024, overrides=ALL)
    p = hawaii_school_lunch_parameters(2024)
    expected = p.free_rate_per_meal * p.school_days * 2
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(expected, rel=1e-4)


def test_reduced_price_band():
    """A 1-kid family at 150% FPL (between 130% and 185%) gets reduced rate."""
    df = _frame([{
        "filing_status": "head_of_household", "num_dependents": 1, "income": 35_000,
    }])
    out = compute_school_lunch_for_units(df, tax_year=2024, overrides=ALL)
    p = hawaii_school_lunch_parameters(2024)
    expected_reduced = p.reduced_rate_per_meal * p.school_days * 1
    # Should be reduced, not free.
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(expected_reduced, rel=1e-3)


def test_high_income_no_lunch_resource():
    df = _frame([{
        "filing_status": "single", "num_dependents": 2, "income": 200_000,
    }])
    out = compute_school_lunch_for_units(df, tax_year=2024, overrides=ALL)
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(0.0, abs=1e-6)


def test_year_specific_rates():
    """TY2022 Hawaii rates differ from TY2024."""
    df = _frame([{
        "filing_status": "head_of_household", "num_dependents": 1, "income": 15_000,
    }])
    out_22 = compute_school_lunch_for_units(df, tax_year=2022, overrides=ALL)
    out_24 = compute_school_lunch_for_units(df, tax_year=2024, overrides=ALL)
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
        out = compute_school_lunch_for_units(df, tax_year=2025, law_year=law_year, overrides=ALL)
        assert list(out["school_lunch_amount"]) == pytest.approx(list(expected)), column


def test_valued_at_the_price_there_is_no_step_until_300_percent():
    df = _frame([_household("single", ratio, (1, 1, 1)) for ratio in RATIOS])
    params = replace(hawaii_school_lunch_parameters(2025, law_year=2027), public_free_as_price=True,
                     full_participation=True)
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
    out = compute_school_lunch_for_units(units, tax_year=2025, persons=_persons(), overrides=ALL)
    assert out["school_lunch_amount"].iloc[0] == pytest.approx(2 * FREE)
    again = compute_school_lunch_for_units(out, tax_year=2025, overrides=ALL)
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
    assert compute_school_lunch_for_units(df, tax_year=2025, overrides=ALL)["school_lunch_amount"].iloc[0] == pytest.approx(2 * FREE)


def test_persons_without_school_fields_fall_back(caplog):
    with caplog.at_level(logging.WARNING):
        out = compute_school_lunch_for_units(_claiming(["H1_3"]), tax_year=2025,
                                             persons=_persons().drop(columns=["SCH", "SCHG"]), overrides=ALL)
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


# --- anchored receipt: who is certified, and who eats ----------------------------------------------


def _population(copies: int = 1) -> pd.DataFrame:
    """Single parents with one public PreK-8 student each, in the four income bands, weighted so the bands hold
    the model's TY2027 public-school students."""
    rows = []
    for ratio, students in ((0.8, 48_599), (1.6, 20_508), (2.4, 35_316), (4.0, 70_975)):
        for i in range(400 * copies):
            rows.append({"filer_id": f"{ratio}-{i}", "filing_status": "head_of_household", "num_dependents": 1,
                         "income": ratio * hawaii_fpl(2025, household_size=2), "weight": students / (400 * copies),
                         **dict(zip(SCHOOL_COLUMNS, (1, 0, 0), strict=True))})
    return _frame(rows)


def _run(df: pd.DataFrame, **kw) -> pd.DataFrame:
    return compute_school_lunch_for_units(df, tax_year=2025, law_year=kw.pop("law_year", 2027), **kw)


def test_anchor_reproduces_the_admin_certification_and_lunches():
    a = school_meal_anchors()
    out = _run(_population(copies=10))
    band, w = out[SCHOOL_BASE_BAND].to_numpy(), out["weight"].to_numpy()
    free = out[[f"school_certified_free_{b}" for b in range(4)]].to_numpy()[range(len(out)), band]
    reduced = out[[f"school_certified_any_{b}" for b in range(4)]].to_numpy()[range(len(out)), band] - free
    assert (w * free).sum() == pytest.approx(a.certified_free, rel=0.02)
    assert (w * reduced).sum() == pytest.approx(a.certified_reduced, rel=0.04)
    assert (w * free).sum() * a.free_participation == pytest.approx(a.lunches_a_day("free"), rel=0.02)
    assert (w * reduced).sum() * a.reduced_participation == pytest.approx(a.lunches_a_day("reduced"), rel=0.04)


def test_the_anchors_are_the_published_figures():
    a = school_meal_anchors()
    assert (a.certified_free, a.certified_reduced, a.enrollment) == (63_107, 14_919, 169_308)
    assert (a.meals_free, a.meals_reduced, a.meals_paid) == (11_070_029, 1_272_188, 7_057_968)
    assert a.lunch_share == pytest.approx(14_863_370 / (14_863_370 + 5_017_503))
    assert a.paid_participation < NEWLY_FREE_HIGH < a.free_participation < 1


def test_certification_fills_from_the_lowest_band_at_one_rate_within_a_band():
    free, certified = certification_rates(np.array([100.0, 100.0, 100.0, 100.0]), 150, 75)
    assert list(free) == pytest.approx([1.0, 0.5, 0.0, 0.0])
    assert list(certified) == pytest.approx([1.0, 1.0, 0.25, 0.0])


def test_the_spread_sensitivity_gives_every_band_to_300_percent_the_same_chance():
    free, certified = certification_rates(np.array([100.0, 100.0, 100.0, 100.0]), 150, 75, spread=True)
    assert list(free) == pytest.approx([0.5, 0.5, 0.5, 0.0])
    assert list(certified) == pytest.approx([0.75, 0.75, 0.75, 0.0])
    a = school_meal_anchors()
    out = _run(_population(copies=10), overrides={"spread_certification": True})
    band, w = out[SCHOOL_BASE_BAND].to_numpy(), out["weight"].to_numpy()
    free_n = out[[f"school_certified_free_{b}" for b in range(4)]].to_numpy()[range(len(out)), band]
    assert (w * free_n).sum() == pytest.approx(a.certified_free, rel=0.02)


def test_receipt_is_the_same_on_every_run_and_does_not_move_when_another_household_does():
    first = _run(_population())
    assert list(_run(_population())["school_lunch_amount"]) == list(first["school_lunch_amount"])
    moved = first.copy()
    moved.loc[0, "income"] *= 6
    again = _run(moved)
    assert list(again["school_lunch_amount"].iloc[1:]) == list(first["school_lunch_amount"].iloc[1:])
    assert again["school_lunch_amount"].iloc[0] < first["school_lunch_amount"].iloc[0]


def test_a_rise_in_income_never_adds_certification():
    out = _run(_population())
    for kind in ("free", "any"):
        cols = out[[f"school_certified_{kind}_{b}" for b in range(4)]].to_numpy()
        assert (np.diff(cols, axis=1) <= 0).all()


def test_newly_free_students_take_the_paid_rate_by_default_and_the_reduced_rate_in_the_high_case():
    low, high = _run(_population()), _run(_population(), overrides={"newly_free_participation": NEWLY_FREE_HIGH})
    newly = (low[SCHOOL_BASE_BAND] == 2) & (low["school_certified_any_2"] == 0)
    a = school_meal_anchors()
    assert low.loc[newly, "school_lunch_amount"].iloc[0] == pytest.approx(a.paid_participation * PRICE_K8)
    assert high.loc[newly, "school_lunch_amount"].iloc[0] == pytest.approx(NEWLY_FREE_HIGH * PRICE_K8)
    before = _run(_population(), law_year=2026)
    assert (before.loc[newly, "school_lunch_amount"] == 0).all()


def test_valued_at_the_price_participation_is_held_while_the_meals_stay_free():
    params = replace(hawaii_school_lunch_parameters(2025, law_year=2027), public_free_as_price=True)
    base = compute_school_lunch_for_units(_population(), tax_year=2025, params=params)
    for ratio in (1.31, 1.86, 2.99, 3.01):
        raised = base.assign(income=base["income"].clip(lower=ratio * hawaii_fpl(2025, household_size=2)))
        got = compute_school_lunch_for_units(raised, tax_year=2025, params=params)["school_lunch_amount"]
        low = base[SCHOOL_BASE_BAND] == 0
        expected = base.loc[low, "school_lunch_amount"] if ratio <= 3.0 else 0.0 * base.loc[low, "weight"]
        assert list(got[low]) == pytest.approx(list(expected)), ratio


def test_private_students_have_no_anchored_value():
    df = _population().assign(**dict(zip(SCHOOL_COLUMNS, (0, 0, 1), strict=True)))
    assert (_run(df)["school_lunch_amount"] == 0).all()


def test_without_person_records_the_draw_is_still_made_and_repeats(caplog):
    units = _claiming(["H1_3"]).assign(filer_id="F1").drop(columns="dependent_person_ids")
    with caplog.at_level(logging.WARNING):
        one, two = (_run(units)["school_lunch_amount"].iloc[0] for _ in range(2))
    assert one == two > 0
    assert "no person records" in caplog.text
