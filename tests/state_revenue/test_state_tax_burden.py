"""All-taxes burden: residents' shares, the fuel split, the spreading and grouping helpers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from state_revenue import general_excise as ge

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analyses"))
import state_tax_burden as stb  # noqa: E402

pytestmark = pytest.mark.smoke


def test_output_rate_marks_only_the_named_sectors():
    io = ge.load_io()
    t = ge.output_rate(("S29", "S30"), io)
    assert t.sum() == 2 and t[io.index(("S29", "S30"))].tolist() == [1.0, 1.0]


def test_rate_argument_replaces_the_io_tax_row():
    io = ge.load_io()
    a = ge.burden_by_purchaser(io, rate=io.tax_rate("state_get"))
    b = ge.burden_by_purchaser(io)
    assert [round(x.total, 6) for x in a] == [round(x.total, 6) for x in b]


@pytest.mark.parametrize(("kw", "low", "high"), [
    ({}, 0.55, 0.62),                                  # GET with investment passed on: 59%
    ({"tax": "state_tat"}, 0.18, 0.30),                # TAT: mostly visitors
    ({"sectors": ("S29", "S30")}, 0.55, 0.65),         # utilities
    ({"sectors": ("S12",)}, 0.75, 0.85),               # beverages
])
def test_residents_share(kw, low, high):
    total, direct = stb.residents_share(**kw)
    assert low < total < high
    assert 0 < direct < total


def test_fuel_split_adds_up():
    f = stb.fuel_split()
    assert f["residents_share"] + f["visitors_share"] + f["business_share"] == pytest.approx(1.0)
    assert 3.5 < f["price"] < 6.0
    assert 0.05 < f["tax_per_dollar"] < 0.10


def test_spread_hits_the_target_in_proportion():
    w = np.array([1.0, 2.0, 1.0])
    out = stb._spread(100.0, np.array([1.0, 1.0, -5.0]), w)
    assert (out * w).sum() == pytest.approx(100.0)
    assert out[2] == 0 and out[0] == out[1]
    assert stb._spread(5.0, np.zeros(3), w).tolist() == [0.0, 0.0, 0.0]


def test_income_groups_by_weighted_rank():
    income = np.arange(100, dtype=float)
    g = stb.income_groups(income, np.ones(100))
    assert np.bincount(g).tolist() == [20, 20, 20, 20, 15, 4, 1]
    assert g[0] == 0 and g[-1] == len(stb.GROUPS) - 1


def test_median_share_ignores_zero_incomes():
    share = stb._median_share(np.array([10.0, 10.0, 20.0, 99.0]), np.array([100.0, 100.0, 100.0, 0.0]),
                              np.ones(4))
    assert share == pytest.approx(0.10)


def test_the_food_excise_credit_is_subtracted_once():
    # the calculator's own liability is net of the credit: with the credit alone claimed in full, the two agree
    from tax_modeler.liability.hawaii import NO_ITEMIZING, calculate_hawaii_tax_for_units
    units = pd.DataFrame({"filing_status": ["single", "single", "married_jointly"], "income": [12_000.0, 24_000.0, 90_000.0],
                          "earned_income": [12_000.0, 24_000.0, 90_000.0], "num_dependents": [0, 2, 1], "weight": 1.0})
    u = calculate_hawaii_tax_for_units(units, tax_year=2024, deduction_params=NO_ITEMIZING)
    assert u["hi_low_income_credit"].iloc[0] > 0 and u["hi_tax_before_credits"].iloc[0] > 0
    assert stb.net_income_tax(u, u["hi_low_income_credit"]).tolist() == pytest.approx(u["hi_tax_liability"].tolist())
    assert stb.net_income_tax(u, 0.0).tolist() == u["hi_tax_before_credits"].tolist()


def test_income_tax_benchmark_puts_each_unit_in_its_class():
    units = pd.DataFrame({"hi_agi": [-5.0, 0.0, 9_999.0, 10_000.0, 2e6], "weight": [1.0, 2.0, 3.0, 4.0, 5.0],
                          "hi_tax_before_credits": [0.0, 0.0, 1e6, 2e6, 3e6]})
    classes = [{"agi_lo": None, "agi_hi": 0.0, "returns": 7, "tax_before_M": 0.0},
               {"agi_lo": 0.0, "agi_hi": 10_000.0, "returns": 8, "tax_before_M": 2.0},
               {"agi_lo": 10_000.0, "agi_hi": None, "returns": 9, "tax_before_M": 30.0}]
    t = stb.income_tax_benchmark(units, classes)
    assert t["units"].tolist() == [1, 5, 9] and t["tax_before_credits_M"].tolist() == pytest.approx([0.0, 3.0, 23.0])
    assert t["returns_dotax"].tolist() == [7, 8, 9] and t["tax_before_credits_dotax_M"].tolist() == [0.0, 2.0, 30.0]


def test_unplaced_lines_are_ledger_lines():
    from state_revenue import load_ledger
    lines = set(load_ledger("all")[stb.FISCAL_YEAR].lines)
    assert set(stb.NOT_PLACED) <= lines
