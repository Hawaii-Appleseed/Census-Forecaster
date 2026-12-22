"""Policy searches (``tax_modeler.solve``): the scorer is the simulator's, and a search returns what it says."""
from __future__ import annotations

import numpy as np
import pytest
from tax_modeler.errors import ConfigError
from tax_modeler.reform.income_tax_spec import IncomeTaxSpec
from tax_modeler.simulator.presets import current_law_vintages
from tax_modeler.simulator.score import score_spec
from tax_modeler.solve import search
from tax_modeler.solve.levers import JOINT, LEVERS, get_lever
from tax_modeler.solve.scorer import Scorer, YearScore
from test_simulator import _synthetic_population

LAW = {"name": "law", "first_year": 2027}
YEARS = (2027, 2028)


# --- the scorer -------------------------------------------------------------------------------------------------------

@pytest.mark.usefixtures("tax_engine")
@pytest.mark.parametrize("lever,setting", [("capital_gains_rate", 9.0), ("top_rate", 15.0), ("rates_above:350000", 1.0)])
def test_scores_are_the_simulators_exactly(lever, setting):
    pop = _synthetic_population()
    spec = IncomeTaxSpec.from_dict(get_lever(lever).apply(LAW, setting))
    want = {(r["scenario"], r["tax_year"]): (r["static_$M"], r["behavioral_$M"]) for r in score_spec(pop, spec)["revenue"]}
    sc = Scorer(pop)
    for _ in range(2):                                         # the second time from the cached frames
        for s in ("low", "mid", "high"):
            got = sc.score(spec, YEARS, scenario=s)
            assert {y: (v.static, v.behavioral) for y, v in got.items()} == {y: want[s, y] for y in YEARS}


def test_credits_are_added_and_need_a_table():
    pop = _synthetic_population()
    spec = IncomeTaxSpec.from_dict({**LAW, "credits": {"eitc_percent": 50.0}})
    with pytest.raises(ValueError, match="credit_table"):
        Scorer(pop).score(spec, YEARS)
    table = {"years": [2027, 2028], "current_law": {"eitc_percent": {"2027": 40.0, "2028": 20.0},
                                                    "food_excise": {"2027": "act163", "2028": "pre_act163"}},
             "eitc_per_point_$M": {"2027": 2.0, "2028": 3.0},
             "food_excise_$M": {k: {"2027": 0.0, "2028": 0.0} for k in ("act163", "pre_act163")}}
    got = Scorer(pop, table).score(spec, YEARS)
    assert [got[y].net() for y in YEARS] == [-20.0, -90.0]


def test_a_gains_level_moves_gains_and_income_together():
    pop = _synthetic_population()
    base, _ = Scorer(pop)._frame(2027, "mid")
    low, _ = Scorer(pop, gains_level=0.8)._frame(2027, "mid")
    gains = lambda d: d["income"] * d["synthetic_cg_share"]  # noqa: E731
    np.testing.assert_allclose(gains(low), 0.8 * gains(base), rtol=1e-12)
    np.testing.assert_allclose(low["income"] - gains(low), base["income"] - gains(base), rtol=1e-9)     # other income stays


# --- levers -----------------------------------------------------------------------------------------------------------

def _schedule(spec, i, fs=JOINT):
    return IncomeTaxSpec.from_dict(spec).brackets[i][1][fs]


def test_the_top_rate_lever_moves_only_the_top_rate():
    out = LEVERS["top_rate"].apply(LAW, 14.0)
    for i, v in enumerate(current_law_vintages()):
        for fs, rows in v["brackets"].items():
            got = _schedule(out, i, fs)
            assert got[-1] == (rows[-1][0], 14.0)
            assert [list(r) for r in got[:-1]] == rows[:-1]


def test_rates_above_and_the_top_start_keep_act24s_status_shares():
    out = get_lever("rates_above:350000").apply(LAW, 1.0)
    changed = {fs: min(f for (f, r), (_, r0) in zip(_schedule(out, 0, fs), rows, strict=True) if r != r0)
               for fs, rows in current_law_vintages()[0]["brackets"].items()}
    assert changed == {"single": 175_000, "head_of_household": 262_500, JOINT: 350_000}
    out = LEVERS["top_bracket_start"].apply(LAW, 800_000)
    assert [_schedule(out, 1, fs)[-1][0] for fs in ("single", "head_of_household", JOINT)] == [400_000, 600_000, 800_000]


def test_a_reform_starting_in_2028_keeps_the_schedule_then_in_force():
    out = LEVERS["top_rate"].apply({"name": "x", "first_year": 2028}, 14.0)
    assert [v["from"] for v in out["income_tax"]["bracket_vintages"]] == [2028, 2029]


def test_levers_leave_the_rest_of_the_reform_alone():
    spec = {**LAW, "credits": {"eitc_percent": 60.0}, "income_tax": {"capital_gains_rate": 9.0}}
    out = LEVERS["top_rate"].apply(spec, 14.0)
    assert out["credits"]["eitc_percent"] == 60.0 and out["income_tax"]["capital_gains_rate"] == 9.0
    assert LEVERS["capital_gains_rate"].bounds(out) == (9.0, 14.0)
    assert "credits" not in spec["income_tax"] and spec["credits"] == {"eitc_percent": 60.0}


@pytest.mark.parametrize("name", ["nope", "rates_above:", "rates_above:-5", "rates_above:abc"])
def test_unknown_levers_are_refused(name):
    with pytest.raises(ConfigError):
        get_lever(name)


def test_every_far_bound_is_a_valid_reform():
    for lv in [*LEVERS.values(), get_lever("rates_above:350000")]:
        for x in lv.bounds(LAW):
            IncomeTaxSpec.from_dict(lv.apply(LAW, x))


# --- the search, on made-up revenue curves ------------------------------------------------------------------------------

class Curve:
    """A scorer whose revenue is ``f(top rate)`` in every year, ``f(x) + tilt`` in the second."""

    def __init__(self, f, tilt=0.0):
        self.f, self.tilt, self.count = f, tilt, 0

    def score(self, spec, years, *, scenario="mid", params=None):
        self.count += 1
        x = spec.brackets[0][1][JOINT][-1][1]
        return {y: YearScore(0.0, self.f(x) + (self.tilt if y == 2028 else 0.0), 0.0) for y in years}


TOP = LEVERS["top_rate"]


def test_solve_rounds_to_the_side_that_still_reaches_the_goal():
    s = search.solve(Curve(lambda x: 10 * (x - 13)), LAW, TOP, search.Goal(12.3, YEARS))
    assert s.status == search.REACHED and s.exact == pytest.approx(14.23, abs=1e-3)
    assert s.setting == pytest.approx(14.25) and s.value >= 12.3


def test_solve_takes_the_near_side_of_a_peak_and_says_when_nothing_reaches():
    peak = Curve(lambda x: 30 - (x - 16) ** 2 * 30 / 9)           # 0 at 13, 30 at 16, 0 at 19
    s = search.solve(peak, LAW, TOP, search.Goal(20.0, YEARS))
    assert s.status == search.REACHED and s.setting < 16 and s.value >= 20
    s = search.solve(peak, LAW, TOP, search.Goal(40.0, YEARS))
    assert s.status == search.OUT_OF_REACH and s.setting == pytest.approx(16, abs=0.5) and s.value < 40


def test_already_met_and_every_year():
    c = Curve(lambda x: 10 * (x - 13), tilt=-5.0)
    assert search.solve(c, LAW, TOP, search.Goal(-3.0, YEARS)).status == search.ALREADY      # average -2.5
    avg = search.solve(c, LAW, TOP, search.Goal(10.0, YEARS))
    worst = search.solve(c, LAW, TOP, search.Goal(10.0, YEARS, every_year=True))
    assert avg.setting == pytest.approx(14.25) and worst.setting == pytest.approx(14.5)
    assert min(worst.by_year.values()) >= 10.0 - 1e-9


def test_afford_finds_the_furthest_setting_the_money_covers():
    # each point over 13 costs $10M, out of $25M
    s = search.afford(Curve(lambda x: 25 - 10 * (x - 13)), LAW, TOP, search.Goal(0.0, YEARS))
    assert s.status == search.REACHED and s.setting == pytest.approx(15.5) and s.value >= 0


def test_a_solved_reform_scores_what_the_search_reported():
    sc = Scorer(_synthetic_population())
    lever = LEVERS["capital_gains_rate"]
    most = sc.score(IncomeTaxSpec.from_dict(lever.apply(LAW, 13.0)), YEARS)
    goal = search.Goal(0.5 * sum(v.net() for v in most.values()) / 2, YEARS)
    s = search.solve(sc, LAW, lever, goal)
    assert s.status == search.REACHED and 7.25 < s.setting < 13
    again = sc.score(IncomeTaxSpec.from_dict(s.spec), YEARS)
    assert goal.measure(again) == s.value >= goal.amount
    less = sc.score(IncomeTaxSpec.from_dict(lever.apply(LAW, s.setting - lever.step)), YEARS)
    assert goal.measure(less) < goal.amount                              # one step less does not reach it


# --- around a solution ------------------------------------------------------------------------------------------------

def test_harmed_reads_the_bottom_fifths_only():
    rows = [{"group": g, "avg_change_$": a, "pct_pay_more": p}
            for g, a, p in [("Q1", 0, 0), ("Q2", 0, 0.5), ("Q3", 2.0, 0.5), ("Q4", 0.7, 8.6), ("Q5", 900, 40)]]
    assert search.harmed(rows, 40) == [] and search.harmed(rows, 60) == ["Q3"] and search.harmed(rows, 80) == ["Q3", "Q4"]
    with pytest.raises(ValueError):
        search.harmed(rows, 90)


def test_best_leaves_out_beaten_and_unprotected_rows():
    rows = [{"pct_households_pay_more": p, "low_gains_raises_$M": low, "protected": ok}
            for p, low, ok in [(1, 50, True), (2, 40, True), (3, 60, True), (0, 99, False)]]
    assert [r["best"] for r in search.mark_best(rows)] == [True, False, True, False]


def test_menu_rows_all_reach_the_goal():
    pop = _synthetic_population()
    sc, low = Scorer(pop), Scorer(pop, gains_level=0.8)
    gains, top = LEVERS["capital_gains_rate"], LEVERS["top_rate"]
    most = sc.score(IncomeTaxSpec.from_dict(gains.apply(LAW, 13.0)), YEARS)
    goal = search.Goal(0.5 * min(v.net() for v in most.values()), YEARS)
    rows = search.menu(sc, LAW, gains, top, goal, points=4, protect_pct=20, low_gains=low)
    assert rows and any(r["best"] or not r["protected"] for r in rows)
    for r in rows:
        assert goal.measure(sc.score(IncomeTaxSpec.from_dict(r["spec"]), YEARS)) == r["raises_$M"] >= goal.amount


def test_stress_covers_every_case_and_its_middle_is_the_headline():
    pop = _synthetic_population()
    spec = LEVERS["capital_gains_rate"].apply(LAW, 10.0)
    goal = search.Goal(1.0, YEARS)
    rows = search.stress({"base": Scorer(pop), "low": Scorer(pop, gains_level=0.8)}, spec, goal)
    assert len(rows) == 2 * 3 * 3
    mid = next(r for r in rows if (r["gains_level"], r["response"], r["top_incomes"]) == ("base", "mid", "mid"))
    assert mid["raises_$M"] == goal.measure(Scorer(pop).score(IncomeTaxSpec.from_dict(spec), YEARS))


def test_text_changes_names_what_moved():
    a = IncomeTaxSpec.from_dict(LAW)
    b = IncomeTaxSpec.from_dict({**LEVERS["top_rate"].apply(LAW, 14.0), "credits": {"eitc_percent": 50.0}})
    got = search.text_changes(a, b, YEARS)
    assert got == ["TY2027: joint bracket from $1,000,000: 13% -> 14%", "EITC, % of federal: current law -> 50.0"]
    assert search.text_changes(a, a, YEARS) == []
