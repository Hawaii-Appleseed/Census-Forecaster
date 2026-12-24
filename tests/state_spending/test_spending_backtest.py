"""The backtest's arithmetic on made-up books, and the saved result and README against the code."""
from __future__ import annotations

import copy
import json

import pytest

from state_spending import backtest, today
from state_spending.backtest import Line, Rates

RULES, INPUTS = backtest.read("rules.yaml"), backtest.read("inputs.yaml")
YEARS = (2014, 2016, 2018, 2020, 2022, 2024, 2026)


def line(book, program="AGS100", base=10e6, enacted=10e6, out=None, title="OFFICE OF THINGS", payroll=0.5):
    return Line(book, program, title, (enacted, enacted, base, base, *([base if out is None else out] * 4)), payroll)


def books(**kw):
    return {y: {"AGS100": line(y, **kw)} for y in YEARS}


def test_a_line_is_flat_only_when_every_later_year_repeats_the_request():
    assert backtest.held_flat(line(2014), RULES)
    assert backtest.held_flat(line(2014, out=10.019e6), RULES)                      # printed in thousands
    assert not backtest.held_flat(line(2014, out=10.03e6), RULES)
    assert not backtest.held_flat(line(2014, base=0.9e6), RULES)
    one_off = Line(2014, "AGS100", "X", (1e7, 1e7, 1e7, 1e7, 1e7, 1e7, 1e7, 1.1e7), 0.5)
    assert not backtest.held_flat(one_off, RULES)


def test_each_plan_meets_the_budget_two_and_four_years_past_its_request():
    b = books()
    for y in YEARS:                                                                # column 2 holds its own fiscal year
        b[y]["AGS100"] = Line(y, "AGS100", "X", (0, (y + 1) * 1e4, 1e7, 1e7, 1e7, 1e7, 1e7, 1e7), 0.5)
    rows, lost = backtest.compare(b, RULES, INPUTS)
    assert {(c.book, c.years): c.enacted / 1e4 for c in rows} == {
        (p, n): p + 3 + n for p in RULES["plans"] for n in (2, 4) if p + n + 2 in b}
    assert len(rows) == 9 and not lost


def test_a_program_that_moved_is_followed_only_when_there_is_one_like_it():
    old = line(2014, "PSD503", title="SHERIFF")
    there = {"LAW503": line(2018, "LAW503", title="SHERIFF DIVISION"), "HTH503": line(2018, "HTH503", title="LABORATORIES")}
    assert backtest.same_program(old, there, 0.6).program == "LAW503"
    assert backtest.same_program(old, {"HTH503": there["HTH503"]}, 0.6) is None
    twice = there | {"DEF503": line(2018, "DEF503", title="SHERIFFS")}
    assert backtest.same_program(old, twice, 0.6) is None
    assert backtest.same_program(old, there | {"PSD503": old}, 0.6) is old


def test_a_line_with_no_later_budget_is_listed_not_scored():
    b = books()
    del b[2018]["AGS100"]
    b[2020]["AGS100"] = line(2020, enacted=0)
    rows, lost = backtest.compare(b, RULES, INPUTS)
    assert {(x["book"], x["years"]) for x in lost} == {(2014, 2), (2014, 4), (2016, 2)}
    assert not {(c.book, c.years) for c in rows} & {(2014, 2), (2014, 4), (2016, 2)}


def test_rates_use_only_what_was_out_that_december():
    r = Rates.known(2014, INPUTS, 10)
    assert r.wages == pytest.approx((45299 / 34826) ** 0.1 - 1)                     # 2003 to 2013
    assert r.prices == pytest.approx((253.924 / 184.45) ** 0.1 - 1)
    assert r.counts["charter_schools"] == pytest.approx((10435 / 5268) ** 0.1 - 1)     # fall 2004 to fall 2014
    late = copy.deepcopy(INPUTS)
    for k in ("wages", "prices"):
        late[k]["values"] = {y: v for y, v in late[k]["values"].items() if y < 2014}
    for k in ("total", "charter"):
        late["school_enrollment"][k] = {y: v for y, v in late["school_enrollment"][k].items() if y <= 2014}
    assert Rates.known(2014, late, 10) == r


def test_the_rule_weighs_wages_by_payroll_and_adds_caseload_where_there_is_a_count():
    r = Rates(2016, wages=0.04, prices=0.02, counts={"schools_run_by_the_department": -0.01, "charter_schools": 0.05},
              members={2019: 100, 2021: 110, 2023: 120})
    assert r.growth(line(2016, payroll=0.75)) == pytest.approx(0.035)
    assert r.caseload("EDN100", 2, RULES) == pytest.approx(0.99**2)
    assert r.caseload("EDN600", 4, RULES) == pytest.approx(1.05**4)
    assert r.caseload("HMS401", 4, RULES) == pytest.approx(1.2)
    assert r.caseload("AGS100", 4, RULES) == 1


def test_every_plan_has_the_member_projections_it_needs():
    for book in RULES["plans"]:
        for years in RULES["target"]["years_past_request"]:
            assert Rates.known(book, INPUTS, 10).caseload("HMS401", years, RULES) > 0


def test_miss_is_dollars_off_over_dollars_enacted():
    rows, _ = backtest.compare({y: {"AGS100": line(y, enacted=12.5e6)} for y in YEARS}, RULES, INPUTS)
    assert backtest.miss(rows, "flat") == pytest.approx(0.2)
    assert backtest.miss([c for c in rows if c.years == 2], "three_percent") == pytest.approx(1 - 10 * 1.03**2 / 12.5)
    assert backtest.best_rate([c for c in rows if c.years == 2]) == pytest.approx(0.118)      # 1.118 squared is 1.25


@pytest.mark.parametrize(("rule", "passed"), [(0.05, True), (0.0555, False), (0.06, False), (0.09, False)])
def test_a_pass_needs_half_a_point_over_both_in_every_cell(rule, passed):
    good = {"miss": {"flat": 0.10, "three_percent": 0.06, "rule": 0.03}}
    four = {n: copy.deepcopy(good) for n in "abcd"}
    four["c"]["miss"]["rule"] = rule
    v = backtest.verdict(four, RULES)
    assert v["passed"] is passed and v["beats"]["three_percent"]["a"]


def test_the_four_cells_are_the_ones_the_rules_name():
    rows, _ = backtest.compare(books(), RULES, INPUTS)
    four = backtest.cells(rows, RULES)
    assert {k: c["comparisons"] for k, c in four.items()} == {
        "2 years past, all plans": 5, "4 years past, all plans": 4, "2 years past, without December 2020": 4,
        "4 years past, without December 2020": 3}


def test_the_saved_scores_are_what_the_code_gives():
    saved = json.loads((backtest.HERE / "data" / "results.json").read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(backtest.run()))
    assert saved["verdict"]["passed"] is False and not any(saved["passes_another_way"].values())


def test_the_readme_prints_the_code_s_figures():
    readme = (backtest.HERE / "README.md").read_text(encoding="utf-8")
    assert f"<!-- today -->\n{today.page()}\n<!-- /today -->" in readme
    for c in backtest.run()["cells"].values():
        shown = [f"{c['comparisons']}", *(f"{100 * x:.1f}%" for x in (c["above_flat"], *(c["miss"][m] for m in ("flat", "three_percent", "rule"))))]
        assert "| " + " | ".join(shown) + " |" in readme


def test_the_table_adds_up_and_grows_from_the_plan_s_own_figures():
    book, lines, total = today.flat_lines()
    assert (book, round(total)) == (2026, 11_836_911_837)                           # the state's printed FY2029 request
    assert today.added(lines, 0) == 0
    assert today.added(lines, 0.03) == pytest.approx(sum(x.base for x in lines) * 0.12550881)
