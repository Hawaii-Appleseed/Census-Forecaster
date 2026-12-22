"""``python -m fiscal_notes ask`` and ``confirm``, offline: canned model answers, a fake solver scorer and a canned
note scorer. No model, no network, no population."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from fn_canned import PROVENANCE, YEARS, make_res
from tax_modeler.reform.income_tax_spec import IncomeTaxSpec
from tax_modeler.solve.scorer import YearScore

from fiscal_notes import ask, ask_eval
from fiscal_notes import edits as ed
from fiscal_notes import expectations as ex
from fiscal_notes import figures as fg
from fiscal_notes.cli import main
from fiscal_notes.score import build_result

REPO = Path(__file__).resolve().parents[2]
CASES = ask_eval.load_cases()


def edit(op, quote, **kw):
    return {"op": op, "quote": quote, **kw}


def answer(*edits, first_year=None, not_modeled=(), questions=()):
    return json.dumps({"first_year": first_year, "edits": list(edits), "not_modeled": list(not_modeled),
                       "questions": list(questions)})


def checked(text, *edits, override=None, **kw):
    return ed.check(json.loads(answer(*edits, **kw)), text, "t", override)


def schedules(spec, year=2027):
    got = IncomeTaxSpec.from_dict(spec).brackets_for_year(year)
    return {fs: {f: r for f, r in rows} for fs, rows in got.items()}


def top(spec, year=2027):
    return {fs: list(rows.items())[-1] for fs, rows in schedules(spec, year).items()}


# --------------------------------------------------------------------------- figures


@pytest.mark.parametrize("text, kind, values", [
    ("by one percentage point", "percent", [1]),
    ("fifty per cent of the credit", "percent", [50]),
    ("twenty-five per cent", "percent", [25]),
    ("four and one-half per cent", "percent", [4.5]),
    ("half a percentage point", "percent", [0.5]),
    ("one-half of one per cent", "percent", [1]),
    ("a percentage point", "percent", [1]),
    ("from 13 to 14 per cent", "percent", [13, 14]),
    ("10.7% and .5 percent", "percent", [10.7, 0.5]),
    ("$1,000,000 or $1 million or $2.5M or $400k", "dollar", [1e6, 1e6, 2.5e6, 4e5]),
    ("five hundred thousand dollars", "dollar", [5e5]),
    ("$350,000-500,000", "dollar", [350000, 500000]),
])
def test_figures(text, kind, values):
    got = [f.value for f in fg.figures(text) if f.kind == kind]
    if "one-half of one" in text:                 # read as a fraction and the figure it is a fraction of
        assert got
        return
    assert got == values


def test_repealed_figures_are_masked_in_place():
    text = "a tax of [7.25]   per cent and [twenty] fifty per cent"
    masked = fg.mask_repealed(text)
    assert len(masked) == len(text)
    assert [f.value for f in fg.figures(masked)] == [50]


# --------------------------------------------------------------------------- every op


def test_set_top_rate_moves_both_vintages():
    c = checked("The top rate is 14 per cent.", edit("set_top_rate", "14 per cent", rate=14))
    assert c.verdict == "full" and not c.problems
    for year in (2027, 2029):
        assert top(c.spec, year) == {"single": (500000, 14), "head_of_household": (750000, 14),
                                     "married_filing_jointly": (1000000, 14)}
    law = schedules(ed.build([], 2027, "t") | {"income_tax": {"bracket_vintages": ed.current_law()}})
    assert schedules(c.spec)["single"][325000] == law["single"][325000]


@pytest.mark.parametrize("to, extra, quote, raised", [
    ("top", {}, "one point", 1),
    ("top_n", {"n": 3}, "three by one point", 3),
    ("all", {}, "one point", 12),
])
def test_add_points(to, extra, quote, raised):
    c = checked("Raise the top three by one point.", edit("add_points", quote, to=to, points=1, **extra))
    assert not c.problems
    law = {f: r for f, r in ed.current_law()[0]["brackets"]["single"]}
    got = schedules(c.spec)["single"]
    assert sum(got[f] != law[f] for f in law) == raised


def test_add_points_over_splits_a_bracket_and_negative_points():
    c = checked("Lower rates by one point on income over $400,000.",
                edit("add_points", "Lower rates by one point on income over $400,000", to="over", points=-1,
                     floors={"every_filer": 400000}))
    assert not c.problems
    single = schedules(c.spec)["single"]
    assert (single[325000], single[400000], single[500000]) == (11, 10, 12)


def test_income_over_and_up_to():
    text = "Tax $400,000 to $450,000 at 12 per cent, single."
    c = checked(text, edit("income_over", text, floors={"single": 400000}, up_to={"single": 450000}, rate=12))
    assert not c.problems
    single = schedules(c.spec)["single"]
    assert [single[f] for f in (325000, 400000, 450000, 500000)] == [11, 12, 11, 13]
    assert schedules(c.spec)["married_filing_jointly"][800000] == 12
    assert len([a for a in c.assumed if "not stated" in a]) == 4


def test_income_over_replaces_what_is_above():
    text = "14% on income over $400,000 single, $600,000 head of household, $800,000 joint."
    floors = {"single": 400000, "head_of_household": 600000, "married_filing_jointly": 800000}
    c = checked(text, edit("income_over", text, floors=floors, up_to=None, rate=14))
    assert not c.problems and c.assumed == ["No first tax year was read from the text: modeled from 2027."]
    assert top(c.spec)["married_filing_jointly"] == (800000, 14)
    assert 1000000 not in schedules(c.spec)["married_filing_jointly"]


def test_income_over_never_cuts_a_higher_rate_silently():
    text = "9% on income over $100,000 joint."
    c = checked(text, edit("income_over", text, floors={"married_filing_jointly": 100000}, up_to=None, rate=9))
    assert c.verdict == "invalid" and c.spec is None and "where does the 9% bracket end" in c.problems[-1]


def test_capital_gains_eitc_food_sd_exemption():
    text = ("Gains at 9%. The EITC is 30 per cent. Act 163's food credit table ends; use the old one. Deduction "
            "$10,000, $15,000, $20,000. Exemption $1,500.")
    c = checked(text,
                edit("capital_gains_rate", "Gains at 9%", rate=9),
                edit("eitc_percent", "The EITC is 30 per cent", percent=30),
                edit("food_excise", "use the old one", table="pre_act163"),
                edit("standard_deduction", "Deduction $10,000, $15,000, $20,000", single=10000,
                     head_of_household=15000, married_filing_jointly=20000),
                edit("personal_exemption", "Exemption $1,500", amount=1500))
    assert not c.problems
    s = IncomeTaxSpec.from_dict(c.spec)
    assert (s.capital_gains_rate, s.eitc_percent, s.food_excise, s.personal_exemption) == (9, 30, "pre_act163", 1500)
    assert s.standard_deduction["head_of_household"] == 15000 and s.brackets is None


def test_capital_gains_ordinary_and_extend_act163():
    text = "Gains are ordinary income. Act 163 is extended."
    c = checked(text, edit("capital_gains_rate", "Gains are ordinary income", rate="ordinary"),
                edit("extend_act163", "Act 163 is extended", credits=["eitc", "food_excise"]))
    s = IncomeTaxSpec.from_dict(c.spec)
    assert (s.capital_gains_rate, s.eitc_percent, s.food_excise) == ("ordinary", 40, "act163")


@pytest.mark.parametrize("e, key", [
    (edit("set_top_rate", "___", rate="BLANK"), "top bracket rate"),
    (edit("capital_gains_rate", "___", rate="BLANK"), "capital gains rate"),
    (edit("eitc_percent", "___", percent="BLANK"), "EITC"),
    (edit("add_points", "___", to="all", points="BLANK"), "points"),
    (edit("income_over", "___", floors={"every_filer": 2000000}, up_to=None, rate="BLANK"), "income over"),
])
def test_a_blank_is_left_out_of_the_spec(e, key):
    c = checked("___ on income over $2,000,000" if e["op"] == "income_over" else "___", e)
    assert not c.problems
    assert ed.blank_indexes([e]) == [0] and key in ed.blank_name(e)
    spec = IncomeTaxSpec.from_dict(c.spec)
    assert not spec.changes_anything and not spec.changes_credits


# --------------------------------------------------------------------------- assumptions


def test_missing_statuses_follow_act24():
    floors, notes = ed.fill_floors({"married_filing_jointly": 800000})
    assert floors == {"single": 400000, "head_of_household": 600000, "married_filing_jointly": 800000}
    assert len(notes) == 2
    floors, notes = ed.fill_floors({"single": 500000, "married_filing_jointly": 1000000})
    assert floors["head_of_household"] == 750000 and len(notes) == 1
    with pytest.raises(ed.EditError, match="do not agree"):
        ed.fill_floors({"single": 500000, "married_filing_jointly": 800000})


@pytest.mark.parametrize("said, override, year, phrase", [
    (None, None, 2027, "No first tax year"),
    (2025, None, 2027, "starts it in tax year 2025"),
    (2051, None, 2027, "placeholder"),
    (2029, None, 2029, None),
    (2025, 2028, 2028, "set with --first-year"),
])
def test_first_year(said, override, year, phrase):
    got, note = ed.first_year_of(said, override, "after December 31, 2050")
    assert got == year
    assert note is None if phrase is None else phrase in note


# --------------------------------------------------------------------------- every check, on a tampered answer

TEXT = ("Raise the top rate to 14% on income over $400,000 for single filers. This applies after "
        "December 31, 2026.")
FLOORS = {"single": 400000}


def good(**kw):
    return edit("income_over", "Raise the top rate to 14% on income over $400,000 for single filers",
                floors=FLOORS, up_to=None, rate=14, **kw)


def test_the_untampered_answer_passes():
    assert checked(TEXT, good(), first_year=2027).verdict == "full"


@pytest.mark.parametrize("tampered, kwargs, problem", [
    (good() | {"quote": "Raise the top rate to 15%"}, {}, "not verbatim"),
    (good() | {"quote": ""}, {}, "has no quote"),
    (good() | {"rate": 15}, {}, "figure 15% is not in the text"),
    (good() | {"floors": {"single": 450000}}, {}, "figure $450,000 is not in the text"),
    (good() | {"up_to": {"single": 600000}}, {}, "figure $600,000 is not in the text"),
    (edit("set_top_rate", "Raise the top rate to 14% on income over $400,000", rate=14), {}, "no edit uses"),
    (edit("set_top_rate", "Raise the top rate to 14%", rate=14), {}, "the same sentence names $400,000"),
    (good(), {"first_year": 2029}, "not supported by any date"),
    (good(), {"not_modeled": [{"summary": "x", "quote": "nowhere"}]}, "not_modeled 1: quote is not verbatim"),
    (edit("extend_act163", "This applies after", credits=["eitc"]), {}, "neither Act 163"),
    (edit("add_points", "Raise the top rate", to="top_n", n=3, points=14), {}, "number of brackets"),
])
def test_each_check_fails(tampered, kwargs, problem):
    c = checked(TEXT, tampered, **kwargs)
    assert c.verdict == "invalid" and c.spec is None
    assert any(problem in p for p in c.problems), c.problems


@pytest.mark.parametrize("raw", [
    "not json",
    '{"edits": []}',
    answer(edit("flat_tax", "x")),
    answer(edit("set_top_rate", "x", rate=140)),
    answer(edit("add_points", "x", to="top", points=0)),
    answer(edit("income_over", "x", floors={"every_filer": 1, "single": 2}, up_to=None, rate=1)),
    answer(edit("income_over", "x", floors={"single": None}, up_to=None, rate=1)),
    answer(edit("standard_deduction", "x", single=1, head_of_household=2)),
])
def test_shape_and_ranges(raw):
    with pytest.raises(ed.TranslationError):
        ed.parse_edits(raw)


def test_the_same_setting_twice_and_a_spec_the_model_refuses():
    text = "The top rate is 14% in 2027 and 15% in 2029."
    c = checked(text, edit("set_top_rate", "14% in 2027", rate=14), edit("set_top_rate", "15% in 2029", rate=15))
    assert any("changed twice" in p for p in c.problems)
    c = checked("Take 2 points off every rate.", edit("add_points", "2 points", to="all", points=-2))
    assert any("cannot be applied" in p for p in c.problems)


def test_unused_figures_are_a_warning_not_a_problem():
    text = "A top rate of 14%. A 3% surtax on hotels. A $500 credit."
    c = checked(text, edit("set_top_rate", "A top rate of 14%", rate=14),
                not_modeled=[{"summary": "credit", "quote": "A $500 credit"}])
    assert not c.problems and c.warnings == ["3%"]


def test_one_retry_with_the_problems_appended():
    prompts = []

    def runner(prompt):
        prompts.append(prompt)
        return answer(good() | {"rate": 15}) if len(prompts) == 1 else answer(good(), first_year=2027)

    t = ed.translate_edits(TEXT, "t", runner)
    assert t.attempts == 2 and t.result.verdict == "full" and "figure 15%" in prompts[1]


# --------------------------------------------------------------------------- the command


@pytest.fixture(autouse=True)
def _no_chrome(monkeypatch):
    """No test here prints a PDF (test_fiscal_notes_report.py does)."""
    monkeypatch.setenv("CHROME_BIN", "/nonexistent/chrome")


class FakeScorer:
    """Revenue linear in the settings: enough for the solver."""

    def __init__(self):
        self.count = 0

    def score(self, spec, years, *, scenario="mid", params=None):
        self.count += 1
        cg = spec.capital_gains_rate if isinstance(spec.capital_gains_rate, float) else 7.25
        topr = 13.0
        if spec.brackets is not None:
            topr = spec.brackets[0][1]["single"][-1][1]
        eitc = 40.0 if spec.eitc_percent is None else spec.eitc_percent
        v = 25.0 * (cg - 7.25) + 50.0 * (topr - 13.0)
        return {y: YearScore(v, v, -2.0 * (eitc - 40.0)) for y in years}


def fake_loader(population):
    return FakeScorer(), YEARS


def fake_note_scorer(path):
    spec = IncomeTaxSpec.from_dict(yaml.safe_load(Path(path).read_text()))
    return build_result(spec, make_res(), YEARS, 2027, PROVENANCE)


def args(**kw):
    base = {"text_file": None, "bill": None, "draft": "", "year": None, "raise_": None, "set": None,
            "every_year": False, "first_year": None, "name": None, "yes": False, "out": None, "model": "m",
            "population": None, "title": None, "no_pdf": False, "no_stress": False}
    return type("A", (), base | kw)()


def run_ask(tmp_path, text, answers, *, tty=False, reply="n", **kw):
    path = tmp_path / "text.txt"
    path.write_text(text)
    queue = iter(answers if isinstance(answers, list) else [answers, answers])
    return ask.cmd_ask(args(text_file=str(path), out=str(tmp_path / "out"), name="p", **kw),
                       lambda prompt: next(queue), fake_note_scorer, scorer_loader=fake_loader,
                       isatty=lambda: tty, ask_yes=lambda q: reply)


TOP = answer(edit("set_top_rate", "14 per cent", rate=14))
TOP_TEXT = "The top rate is 14 per cent."


def test_off_a_terminal_saves_the_reading_and_scores_nothing(tmp_path, capsys):
    assert run_ask(tmp_path, TOP_TEXT, TOP) == 0
    out = tmp_path / "out"
    assert [p.name for p in out.iterdir()] == ["p.reading.json"]
    shown = capsys.readouterr().out
    assert "python -m fiscal_notes confirm" in shown and "13% -> 14%" in shown and "Not scored" in shown


def test_confirm_scores_without_calling_the_model(tmp_path, capsys):
    run_ask(tmp_path, TOP_TEXT, TOP)
    reading = tmp_path / "out" / "p.reading.json"
    capsys.readouterr()
    assert ask.cmd_confirm(args(reading=str(reading)), fake_note_scorer, scorer_loader=fake_loader) == 0
    shown = capsys.readouterr().out
    assert "MID average a year" in shown and "#plan=" in shown
    assert {p.name for p in reading.parent.iterdir()} == {"p.reading.json", "p.spec.yaml", "p.score.json",
                                                          "p.note.md", "p.report.html",
                                                          "p.run.json", "p.parts.json"}
    note = (reading.parent / "p.note.md").read_text()
    assert "## Assumed" in note and "- **Change**:" in note and "Section None" not in note


@pytest.mark.parametrize("tty, reply, yes, scored", [(True, "y", False, True), (True, "", False, False),
                                                     (False, "n", True, True)])
def test_a_person_says_yes(tmp_path, tty, reply, yes, scored):
    assert run_ask(tmp_path, TOP_TEXT, TOP, tty=tty, reply=reply, yes=yes) == 0
    assert (tmp_path / "out" / "p.note.md").exists() is scored


def test_an_edited_reading_is_refused(tmp_path):
    run_ask(tmp_path, TOP_TEXT, TOP)
    reading = tmp_path / "out" / "p.reading.json"
    d = json.loads(reading.read_text())
    d["response"] = answer(edit("set_top_rate", "14 per cent", rate=19))
    reading.write_text(json.dumps(d))
    assert ask.cmd_confirm(args(reading=str(reading)), fake_note_scorer) == 1
    assert not (reading.parent / "p.note.md").exists()


def test_a_disagreement_scores_nothing_even_with_yes(tmp_path, capsys):
    other = answer(edit("add_points", "14 per cent", to="all", points=14))
    assert run_ask(tmp_path, TOP_TEXT, [TOP, other], yes=True) == 3
    assert not (tmp_path / "out").exists()
    shown = capsys.readouterr().out
    assert "DISAGREE" in shown and "reading 1" in shown and "reading 2" in shown


def test_blanks_on_different_things_disagree(tmp_path):
    a = answer(edit("set_top_rate", "___", rate="BLANK"))
    b = answer(edit("capital_gains_rate", "___", rate="BLANK"))
    assert run_ask(tmp_path, "The rate is ___.", [a, b]) == 3


def test_an_invalid_reading_exits_one_and_removes_a_stale_reading(tmp_path, capsys):
    run_ask(tmp_path, TOP_TEXT, TOP)
    bad = answer(edit("set_top_rate", "14 per cent", rate=15))
    assert run_ask(tmp_path, TOP_TEXT, [bad] * 4, yes=True) == 1
    assert not (tmp_path / "out" / "p.reading.json").exists()


def test_longer_not_modeled_list_and_longer_question_list(tmp_path, capsys):
    a = answer(edit("set_top_rate", "14 per cent", rate=14), questions=["q one"])
    b = answer(edit("set_top_rate", "14 per cent", rate=14), questions=["q two", "q three"],
               not_modeled=[{"summary": "something else", "quote": "The top rate"}])
    assert run_ask(tmp_path, TOP_TEXT, [a, b]) == 0
    shown = capsys.readouterr().out
    assert all(x in shown for x in ("q two", "q three", "something else", "different numbers"))
    assert "q one" not in shown


def test_nothing_modeled_stops_and_points_to_state_run(tmp_path, capsys):
    text = "Section 237-24.3, Hawaii Revised Statutes, is amended to exempt food."
    assert run_ask(tmp_path, text, answer(not_modeled=[{"summary": "GE", "quote": "exempt food"}]), yes=True) == 0
    shown = capsys.readouterr().out
    assert "Nothing in this text can be modeled" in shown and "state-run" in shown
    assert not (tmp_path / "out" / "p.note.md").exists()


CG_BLANK = answer(edit("capital_gains_rate", "___ per cent", rate="BLANK"))
CG_TEXT = "Gains are taxed at ___ per cent."


def test_a_blank_without_a_goal_scores_nothing(tmp_path, capsys):
    assert run_ask(tmp_path, CG_TEXT, CG_BLANK, yes=True) == 0
    shown = capsys.readouterr().out
    assert "--raise" in shown and "#plan=" not in shown
    assert not (tmp_path / "out" / "p.note.md").exists()


def test_raise_solves_the_blank_and_marks_it(tmp_path, capsys):
    assert run_ask(tmp_path, CG_TEXT, CG_BLANK, yes=True, raise_=50.0) == 0
    shown = capsys.readouterr().out
    assert "Solved the capital gains rate: 9.25%" in shown and "#plan=" in shown
    spec = yaml.safe_load((tmp_path / "out" / "p.spec.yaml").read_text())
    assert spec["income_tax"]["capital_gains_rate"] == 9.25
    assert spec["metadata"]["filled_by_us"]["value"] == 9.25
    note = (tmp_path / "out" / "p.note.md").read_text()
    assert "filled by us" in note and "Filled blank" in note


def test_raise_through_confirm(tmp_path):
    run_ask(tmp_path, CG_TEXT, CG_BLANK)
    reading = tmp_path / "out" / "p.reading.json"
    assert ask.cmd_confirm(args(reading=str(reading), raise_=50.0), fake_note_scorer,
                           scorer_loader=fake_loader) == 0
    assert (reading.parent / "p.note.md").exists()


def test_set_fills_the_blank(tmp_path):
    assert run_ask(tmp_path, CG_TEXT, CG_BLANK, yes=True, set=9.0) == 0
    assert yaml.safe_load((tmp_path / "out" / "p.spec.yaml").read_text())["income_tax"]["capital_gains_rate"] == 9.0


def test_out_of_reach_reports_the_best_and_scores_nothing(tmp_path, capsys):
    assert run_ask(tmp_path, CG_TEXT, CG_BLANK, yes=True, raise_=10000.0) == 1
    shown = capsys.readouterr().out
    assert "Out of reach" in shown and "13%" in shown
    assert not (tmp_path / "out" / "p.spec.yaml").exists()


def test_already_met(tmp_path, capsys):
    assert run_ask(tmp_path, CG_TEXT, CG_BLANK, yes=True, raise_=-100.0) == 0
    assert "already met" in capsys.readouterr().out


def test_the_eitc_is_solved_as_what_can_be_afforded(tmp_path, capsys):
    a = answer(edit("eitc_percent", "___ per cent", percent="BLANK"))
    assert run_ask(tmp_path, "The credit is ___ per cent.", a, yes=True, raise_=-40.0) == 0
    assert "60%, the most that stays within -$40.0M" in capsys.readouterr().out


def test_the_solve_includes_every_other_edit(tmp_path):
    a = answer(edit("set_top_rate", "14 per cent", rate=14), edit("capital_gains_rate", "___", rate="BLANK"))
    assert run_ask(tmp_path, "Top 14 per cent; gains ___.", a, yes=True, raise_=100.0) == 0
    spec = yaml.safe_load((tmp_path / "out" / "p.spec.yaml").read_text())
    assert spec["income_tax"]["capital_gains_rate"] == 9.25        # 50 from the top rate, 50 from gains


def test_a_blank_bracket_rate_is_solved_over_the_whole_edit_list(tmp_path):
    a = answer(edit("income_over", "over $2,000,000", floors={"every_filer": 2000000}, up_to=None, rate="BLANK"))
    edits = json.loads(a)["edits"]
    lever = ed.blank_lever(edits, 0, 2027, "p")
    assert lever.bounds({}) == (13.0, 20.0)
    assert top(lever.apply({}, 15.0))["single"] == (2000000, 15)
    points = answer(edit("add_points", "___", to="top", points="BLANK"))
    assert ed.blank_lever(json.loads(points)["edits"], 0, 2027, "p").bounds({}) == (0.0, 7.0)


def test_two_blanks_stop_and_are_named(tmp_path, capsys):
    a = answer(edit("set_top_rate", "___", rate="BLANK"), edit("capital_gains_rate", "___", rate="BLANK"))
    assert run_ask(tmp_path, "___ and ___", a, yes=True) == 0
    shown = capsys.readouterr().out
    assert "2 figures are left blank: the top bracket rate; the capital gains rate" in shown
    assert run_ask(tmp_path, "___ and ___", a, yes=True, raise_=10.0) == 2


def test_raise_with_no_blank_points_to_solve_policy(tmp_path, capsys):
    assert run_ask(tmp_path, TOP_TEXT, TOP, yes=True, raise_=10.0) == 2
    assert "analyses/solve_policy.py" in capsys.readouterr().out
    assert not (tmp_path / "out" / "p.note.md").exists()


NOTHING_WHOLE = json.dumps({"spec": None, "provisions": [], "notes": ""})


def by_path(whole, edits):
    """A runner that answers each path's prompt with its own answer."""
    return lambda prompt: whole if prompt.startswith(ask.tr.prompt_rules()[:200]) else edits


@pytest.mark.parametrize("case", ["2026_HB1147_HD1", "2026_HB1850_HD2"])
def test_a_whole_bill_the_translator_handles_stays_there(case):
    """Neither restates the bracket tables; the edits path models nothing in them."""
    whole = (ex.RESPONSES_DIR / f"{case}.json").read_text()

    def runner(prompt):
        assert prompt.startswith(ask.tr.prompt_rules()[:200]), "the edits path was asked"
        return whole

    readings = ask.read_text(ex.bill_text(case), "x", "x", "m", runner)
    assert [r.path for r in readings] == [ask.TABLES_PATH] * 2 and readings[0].modeled


def test_a_whole_bill_with_a_blank_goes_on_to_the_edits_path():
    text = ex.bill_text("2026_HB476_SD1")
    whole = (ex.RESPONSES_DIR / "2026_HB476_SD1.json").read_text()
    edits = (ask_eval.RESPONSES_DIR / "hb476_sd1.json").read_text()
    readings = ask.read_text(text, "x", "x", "m", by_path(whole, edits))
    assert [r.path for r in readings] == [ask.EDITS_PATH] * 2 and readings[0].blanks == ["the capital gains rate"]
    # nothing there either: the translator's reading is the one shown
    readings = ask.read_text(text, "x", "x", "m", by_path(whole, answer()))
    assert readings[0].path == ask.TABLES_PATH


def test_header_fetch_stdin_and_names(tmp_path, capsys):
    text = "BILL: HB9 SD1 (2026 session)\n\nThe top rate is 14 per cent."
    seen = {}

    def fetcher(year, bill, draft):
        seen.update(year=year, bill=bill, draft=draft)
        return {"text": text, "url": "u"}

    a = args(bill="hb9", draft="sd1", year=2026, out=str(tmp_path / "f"))
    assert ask.cmd_ask(a, by_path(NOTHING_WHOLE, TOP), fake_note_scorer, fetcher, isatty=lambda: False) == 0
    assert seen == {"year": 2026, "bill": "HB9", "draft": "SD1"} and (tmp_path / "f" / "hb9_sd1_2026.reading.json").exists()
    assert "session year 2026" in capsys.readouterr().out
    a = args(text_file="-", out=str(tmp_path / "s"))
    assert ask.cmd_ask(a, lambda p: TOP, stdin=io.StringIO(TOP_TEXT), isatty=lambda: False) == 0
    assert next((tmp_path / "s").iterdir()).name.startswith("pasted_")


def test_bill_tables_go_to_the_translator(tmp_path, capsys):
    case = "2026_SB3125_CD2"
    assert ask.which_path(ex.bill_text(case)) == ask.TABLES_PATH
    assert ask.which_path(ex.bill_text("2026_HB476_SD1")) == ask.EDITS_PATH
    a = args(text_file=str(ex.BILLS_DIR / f"{case}.txt"), out=str(tmp_path / "o"), yes=True)
    assert ask.cmd_ask(a, lambda p: ex.response_text(case), fake_note_scorer, isatty=lambda: False) == 0
    assert "the translator for whole bills" in capsys.readouterr().out
    assert (tmp_path / "o" / "sb3125_cd2_2026.note.md").exists()


def test_a_blank_on_the_tables_path_is_not_solvable(tmp_path, capsys):
    case = "2026_SB3125_CD2"
    d = json.loads(ex.response_text(case))
    next(p for p in d["provisions"] if p["modeled"])["blank"] = True
    a = args(text_file=str(ex.BILLS_DIR / f"{case}.txt"), out=str(tmp_path / "o"), yes=True, raise_=5.0)
    code = ask.cmd_ask(a, lambda p: json.dumps(d), fake_note_scorer, isatty=lambda: False)
    assert code == 2 and "cannot be solved" in capsys.readouterr().out


def test_the_cli_reaches_ask_and_confirm(tmp_path, capsys):
    path = tmp_path / "t.txt"
    path.write_text(TOP_TEXT)
    assert main(["ask", str(path), "--out", str(tmp_path / "o"), "--name", "c"], runner=lambda p: TOP) == 0
    assert main(["confirm", str(tmp_path / "o" / "c.reading.json")], scorer=fake_note_scorer) == 0
    assert main(["ask", str(path), "--raise", "1", "--set", "2"], runner=lambda p: TOP) == 2


# --------------------------------------------------------------------------- the link


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_link_is_the_pages_own_encoding(tmp_path):
    spec = ed.build([edit("income_over", "x", floors={"every_filer": 1000000}, up_to=None, rate=15.5),
                     edit("eitc_percent", "x", percent=40.0)], 2027, "plan_1")
    body = ask.plain_spec(spec | {"label": "Hawaiʻi \"test\" é", "metadata": {"secret": 1}})
    link = ask.simulator_link(body | {"metadata": {"secret": 1}})
    fragment = link[link.index("#") + 1:]
    assets = REPO / "site" / "assets" / "simulator"
    script = tmp_path / "link.mjs"
    script.write_text(f"""
import {{ readFileSync }} from "node:fs";
import {{ encodeSpec, decodeSpec }} from "{(assets / 'plan.js').as_uri()}";
import {{ parseSpec }} from "{(assets / 'kernel.js').as_uri()}";
const meta = JSON.parse(readFileSync("{REPO / 'site/data/tax-simulator/population.json'}", "utf8"));
const spec = decodeSpec("#" + process.argv[2]);
const parsed = parseSpec(spec, meta);
console.log(JSON.stringify({{ spec, again: encodeSpec(spec), eitc: parsed.eitc }}));
""")
    proc = subprocess.run([shutil.which("node"), str(script), fragment], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout)
    assert out["again"] == fragment and out["eitc"] == 40
    assert out["spec"] == body and "metadata" not in out["spec"]


# --------------------------------------------------------------------------- the hand answers, replayed


@pytest.mark.parametrize("name", list(CASES))
def test_recorded_answer_matches_the_hand_answer(name):
    case = CASES[name]
    path = ask_eval.RESPONSES_DIR / f"{name}.json"
    r = ask.make_reading(ask.EDITS_PATH, path.read_text(), ask_eval.case_text(case), name, name, "sonnet")
    outcome, why = ask_eval.classify(case["expect"], [r, r])
    assert outcome == ask_eval.CORRECT, why


def test_classify_counts_a_silent_wrong_plan():
    text = CASES["top_up_one_point"]["text"]
    wrong = ask.make_reading("edits", answer(edit("add_points", "one percentage point", to="all", points=1)),
                             text, "t", "t", "m")
    assert ask_eval.classify(CASES["top_up_one_point"]["expect"], [wrong, wrong])[0] == ask_eval.WRONG
    assert ask_eval.classify({"outcome": "stop"}, [wrong, wrong])[0] == ask_eval.WRONG


@pytest.mark.parametrize("text, points, ok", [
    ("Lower the top rate by one percentage point.", 1, False),
    ("Lower the top rate by one percentage point.", -1, True),
    ("Increase the top rate by one percentage point.", -1, False),
    ("Increase the top rate by one percentage point.", 1, True),
    ("Change the top rate by one percentage point.", 1, True),       # no direction given: nothing to check
])
def test_points_must_go_the_way_the_quote_says(text, points, ok):
    c = checked(text, edit("add_points", text, to="top", points=points))
    assert ok is not any("direction" in p for p in c.problems)


def test_wording_that_ends_the_change_is_flagged():
    q = "Raise the top rate to 14 per cent."
    assert checked(q, edit("set_top_rate", q, rate=14)).end_words == []
    c = checked(f"{q} This Act shall be repealed on December 31, 2029.", edit("set_top_rate", q, rate=14))
    assert c.end_words == ["shall be repealed on"] and not c.problems
