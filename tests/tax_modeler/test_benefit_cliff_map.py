"""The cliff map's arithmetic (``analyses/benefit_cliff_map.py``) on hand-built households and the synthetic PUMS."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "analyses"))

import benefit_cliff_map as cliff  # noqa: E402
from tax_modeler.benefits._fpl import hawaii_fpl  # noqa: E402
from tax_modeler.benefits.childcare import compute_childcare_for_units  # noqa: E402
from tax_modeler.benefits.housing import compute_housing_for_units, housing_takeup  # noqa: E402
from tax_modeler.benefits.liheap import compute_liheap_for_units  # noqa: E402
from tax_modeler.benefits.school_lunch import compute_school_lunch_for_units  # noqa: E402
from tax_modeler.benefits.snap import compute_snap_for_units, hawaii_snap_parameters  # noqa: E402
from tax_modeler.benefits.wic import compute_wic_for_units  # noqa: E402
from tax_modeler.credits.eitc import calculate_eitc_for_tax_units  # noqa: E402
from tax_modeler.credits.hi_eitc import compute_hi_eitc_for_units  # noqa: E402
from tax_modeler.credits.hi_renters import renters_credit_for_frame  # noqa: E402
from tax_modeler.liability.federal import (  # noqa: E402
    compute_federal_income_tax_for_units,
    federal_tax_before_credits,
)
from tax_modeler.liability.hawaii import NO_ITEMIZING, calculate_hawaii_tax_for_units  # noqa: E402
from tax_modeler.pipeline import enrich_for_credits  # noqa: E402
from tax_modeler.projection.tax_unit_projector import _recalculate_ctc  # noqa: E402

YEAR = cliff.TAX_YEAR


def household(wages: float, *, adults: int = 1, children: int = 0, receives: bool = True, tenure: str = "renter",
              rent: float = 0.0, housing_prob: float = 0.0) -> pd.DataFrame:
    """One household in one tax unit with ``wages`` of gross pay, as a calibrated baseline would hold it."""
    joint = adults == 2
    status = "married_filing_jointly" if joint else "head_of_household" if children else "single"
    kids = [{"age": 8, "relationship": 25, "citizenship": 1, "months_in_home": 12}] * children
    raw = pd.DataFrame([{
        "hh_id": "H1", "filer_id": "H1_1", "filing_status": status, "income": float(wages),
        "primary_wagp": float(wages), "primary_agep": 35, "secondary_agep": 35 if joint else 0,
        "num_dependents": children, "dependents_details": list(kids), "dependents": [], "weight": 100.0,
        "tenure": tenure, "annual_rent": rent, "county": "Honolulu",
    }])
    u = enrich_for_credits(raw)
    u["hh_n_persons"] = adults + children
    u = calculate_hawaii_tax_for_units(u, tax_year=YEAR, deduction_params=NO_ITEMIZING)
    u = _recalculate_ctc(u, tax_year=YEAR, extrapolate=True)
    u = calculate_eitc_for_tax_units(u, tax_year=YEAR, extrapolate=True)
    u = compute_hi_eitc_for_units(u, tax_year=YEAR)
    u["hi_renters_amount"] = renters_credit_for_frame(u, u["income"].to_numpy(float), takeup=1.0)
    u = compute_federal_income_tax_for_units(u, tax_year=YEAR, extrapolate=True)
    u = compute_snap_for_units(u, params=hawaii_snap_parameters(2027))
    u["snap_recipient_hh"] = receives
    if not receives:
        u["snap_amount"] = 0.0
    for name, fn in (("childcare", compute_childcare_for_units), ("wic", compute_wic_for_units),
                     ("liheap", compute_liheap_for_units)):
        u = fn(u, tax_year=cliff.BENEFIT_YEAR)
        u[f"{name}_receives_imputed"] = receives & (u[f"{name}_amount"] > 0)
        u.loc[~u[f"{name}_receives_imputed"], f"{name}_amount"] = 0.0
    u = compute_school_lunch_for_units(u, tax_year=cliff.BENEFIT_YEAR, law_year=YEAR)
    u = compute_housing_for_units(u, tax_year=cliff.BENEFIT_YEAR)
    u = housing_takeup(u, target_households=housing_prob * u.loc[u["housing_eligible"], "weight"].sum())
    u["spm_money_income"] = u["total_cash_income"]
    return u


def prepared(*args, **kwargs) -> pd.DataFrame:
    return cliff.prepare(household(*args, **kwargs), snap_dollar_scale=1.0)


def step(units: pd.DataFrame, low: float, high: float, variant: str) -> pd.Series:
    """Each component's change between two raises."""
    a = cliff.net_resources(units, low, variants=(variant,))[variant].iloc[0]
    b = cliff.net_resources(units, high, variants=(variant,))[variant].iloc[0]
    return b - a


def just_below(ratio: float, size: int, year: int = cliff.BENEFIT_YEAR) -> float:
    return ratio * hawaii_fpl(year, household_size=size) - 250.0


def test_a_raise_of_zero_reproduces_the_baseline():
    u = prepared(45_000, children=2, rent=18_000, housing_prob=0.4)
    zero = cliff.net_resources(u, 0, variants=("as_received",))["as_received"]
    assert cliff.check_reproduces_baseline(u, zero) < 0.02


def test_recipient_sets_do_not_change_at_any_raise():
    for receives in (True, False):
        u = prepared(20_000, children=2, rent=12_000, housing_prob=0.3, receives=receives)
        frames = cliff.run_grid(u, variants=("as_received", "rules"))   # raises if anyone gains a benefit
        first = cliff.recipient_sets(frames["as_received"][0])
        for f in frames["as_received"]:
            assert all(who <= first[name] for name, who in cliff.recipient_sets(f).items())
        if not receives:
            assert not any(first[name] for name in ("snap", "childcare", "wic", "liheap"))


def test_no_school_lunch_step_at_130_or_185_percent_and_one_at_300():
    """Act 139 made meals free to 300% of poverty; the federal steps at 130% and 185% no longer reach families."""
    for ratio in (1.30, 1.85):
        u = prepared(just_below(ratio, 3), children=2)
        assert step(u, 0, 500, "rules")["school_lunch"] == 0
    u = prepared(just_below(3.0, 3), children=2)
    assert step(u, 0, 500, "rules")["school_lunch"] == pytest.approx(-2 * 4.87 * 180)


def test_liheap_step_at_150_percent():
    u = prepared(just_below(1.50, 1), tenure="owner_no_mortgage")
    assert step(u, 0, 500, "rules")["liheap"] == -250.0


def test_wic_step_at_185_percent():
    u = prepared(just_below(1.85, 3), children=2)
    assert step(u, 0, 500, "rules")["wic"] == -2 * 720.0


def test_snap_gross_limit_at_200_percent_is_a_cliff():
    limit = hawaii_snap_parameters(2027).gross_income_limit_by_size[3] * 12      # FY2027 SNAP guideline, not HHS
    u = prepared(limit - 250, children=2)
    change = step(u, 0, 500, "as_received")
    assert change["snap"] < -1_000
    assert change["net"] < 0


def test_child_care_step_at_250_percent():
    wages = just_below(2.50, 3)
    u = prepared(wages, children=2)
    change = step(u, 0, 500, "rules")
    expected = 2 * 8_000 - 0.10 * (wages - 0.50 * hawaii_fpl(2025, household_size=3))
    assert change["childcare"] == pytest.approx(-expected)
    assert change["net"] < -8_000


def test_a_non_recipient_has_a_cliff_only_under_the_rules():
    u = prepared(just_below(2.50, 3), children=2, receives=False, tenure="owner_no_mortgage")
    frames = cliff.run_grid(u, grid=(0, 500, 1000), variants=("as_received", "rules"))
    results = {v: cliff.household_results(f, grid=(0, 500, 1000)) for v, f in frames.items()}
    assert results["as_received"]["drivers"].iloc[0] == ""
    assert np.isnan(results["as_received"]["distance"].iloc[0])
    assert results["rules"]["distance"].iloc[0] == 500
    assert results["rules"]["driver"].iloc[0] == "childcare"


def test_far_above_every_program_the_metr_is_the_tax_rate():
    u = prepared(200_000, tenure="owner_no_mortgage", receives=False)
    frames = cliff.run_grid(u, grid=(0, 1000), variants=("rules",))
    got = cliff.household_results(frames["rules"], grid=(0, 1000))["metr_1000"].iloc[0]

    federal = np.diff(federal_tax_before_credits([0.87 * 200_000, 0.87 * 201_000], "single", tax_year=YEAR,
                                                 extrapolate=True))[0]
    two = pd.DataFrame({"income": [200_000.0, 201_000.0], "filing_status": "single", "num_dependents": 0})
    state = np.diff(cliff.state_tax_before_credits(two, np.zeros(2)))[0]
    assert state == pytest.approx(82.5)                     # HRS 235-51(c): 8.25% on a single filer at $200,000
    assert federal == pytest.approx(0.24 * 870)             # the 24% bracket on 87 cents of each gross dollar
    assert got == pytest.approx((federal + state + 76.5) / 1000)


def test_snap_and_tax_arithmetic_for_the_affordability_case():
    """One parent, two children, $45,000: the sums ``site/assets/afford/afford.js`` ``budget()`` does, by hand.

    The differences from the page (federal wages at 87% of gross) are explained in the methodology doc.
    """
    u = prepared(45_000, children=2, tenure="owner_no_mortgage")
    f = cliff.net_resources(u, 0, variants=("rules",))["rules"].iloc[0]
    # SNAP, FY2027: maximum for three less 30% of (gross - standard deduction - 20% of earnings), a month.
    assert f["snap"] == pytest.approx(12 * (1307 - 0.3 * (45_000 / 12 - 306 - 0.2 * 45_000 / 12)))
    # State tax before credits, head of household, three exemptions of $1,144 (tax_law, TY2027). The act's table says
    # "$482 plus 5% of the excess over $28,800"; the page sums the brackets to the cent ($520.80).
    assert -f["state_tax"] == pytest.approx(482 + (45_000 - 3_432 - 12_000 - 28_800) * 0.05)
    # Employee payroll tax, 7.65% of pay; the page gets $3,442.50 too.
    assert -f["payroll_tax"] == pytest.approx(3_442.50)
    # Federal tax and refundable credits on 87% of pay; the page on 100%.
    one = pd.DataFrame({"federal_agi": [0.87 * 45_000], "filing_status": ["head_of_household"]})
    before = federal_tax_before_credits(one["federal_agi"], "head_of_household", tax_year=YEAR, extrapolate=True)[0]
    assert -f["federal_tax"] == pytest.approx(max(before - 2 * 2_200, 0.0))


def test_the_highest_earner_gets_the_raise_and_only_the_pay_is_added():
    a = household(30_000)
    b = household(12_000).assign(filer_id="H1_2")
    u = cliff.prepare(pd.concat([a, b], ignore_index=True), snap_dollar_scale=1.0)
    assert list(u["raise_unit"]) == [True, False]
    up = cliff.bump(u, 1_000)
    assert list(up["total_cash_income"] - u["total_cash_income"]) == [1_000.0, 0.0]
    assert list(up["federal_agi"] - u["federal_agi"]) == pytest.approx([870.0, 0.0])


def test_medicaid_counts_people_who_lose_eligibility():
    u = prepared(just_below(1.38, 3), children=2)
    m = cliff.medicaid_results(u, grid=(0, 500))
    assert (m["eligible_0"] - m["eligible_500"]).iloc[0] == 1          # the parent; children stay to 313%
    assert (m["value_0"] - m["value_500"]).iloc[0] == 7_800


def test_a_missing_pums_directory_stops_the_run(tmp_path):
    with pytest.raises(FileNotFoundError):
        cliff.build_population(tmp_path)


def test_the_whole_path_on_the_synthetic_pums(tmp_path, monkeypatch):
    # The renters credit fits its take-up to DOTAX's statewide dollars, which fifty households cannot meet.
    monkeypatch.setattr("tax_modeler.credits.hi_renters.TAKEUP_GUARD", (0.0, 100.0))
    fixtures = REPO / "tests" / "tax_modeler" / "fixtures"
    shutil.copy(fixtures / "synthetic_pums_persons.parquet", tmp_path / "psam_p15.parquet")
    households = pd.read_parquet(fixtures / "synthetic_pums_households.parquet")
    for i in range(1, 81):
        households[f"WGTP{i}"] = households["WGTP"] * (1.05 if i % 2 else 0.95)
    households.to_parquet(tmp_path / "psam_h15.parquet")

    units, persons, base = cliff.build_population(tmp_path)
    units = cliff.prepare(units, snap_dollar_scale=base.dollar_scale)
    traits = cliff.household_traits(units, persons)
    frames = cliff.run_grid(units, grid=(0, 1000, 2000))
    earners = units[units.groupby("hh_id")["raise_unit"].transform("any")]
    assert cliff.check_reproduces_baseline(earners, frames["as_received"][0]) < 1.0
    results = cliff.household_results(frames["as_received"], grid=(0, 1000, 2000))
    # Housing states split a household's weight and add back to it.
    assert results.groupby("hh_id")["state_weight"].sum().to_numpy() == pytest.approx(1.0)
    estimate = cliff.Weights(results, traits).estimate(np.ones(len(results), dtype=bool))
    assert estimate["households"] == pytest.approx(traits.loc[results["hh_id"].unique(), "WGTP"].sum())
    assert estimate["households_se"] > 0
