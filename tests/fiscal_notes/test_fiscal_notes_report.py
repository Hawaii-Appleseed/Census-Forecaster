"""The missed-year warning and the report of ``ask`` / ``confirm``, offline: canned answers, fake scorers."""
from __future__ import annotations

import shlex
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml
from fn_canned import PROVENANCE, YEARS, make_res
from tax_modeler.reform.income_tax_spec import IncomeTaxSpec
from tax_modeler.solve.scorer import YearScore
from test_fiscal_notes_ask import CG_BLANK, CG_TEXT, TOP, TOP_TEXT, answer, args, edit, run_ask

from fiscal_notes import ask, report_parts
from fiscal_notes import expectations as ex
from fiscal_notes import goal as gl
from fiscal_notes import report as rp
from fiscal_notes.cli import main
from fiscal_notes.score import build_result

FIRST_CHROME = rp.find_chrome()         # read before any fixture hides it


@pytest.fixture(autouse=True)
def _no_chrome(monkeypatch):
    monkeypatch.setenv("CHROME_BIN", "/nonexistent/chrome")


class YearlyScorer:
    """Gains-rate revenue that differs by year, so an average can meet a goal that some years miss."""

    def __init__(self, shape=(2.0, 0.75, 0.75, 0.75, 0.75), flat=(0.0,) * 5):
        self.shape, self.flat, self.count = dict(zip(YEARS, shape, strict=True)), dict(zip(YEARS, flat, strict=True)), 0

    def score(self, spec, years, *, scenario="mid", params=None):
        self.count += 1
        cg = spec.capital_gains_rate if isinstance(spec.capital_gains_rate, float) else 7.25
        eitc = 40.0 if spec.eitc_percent is None else spec.eitc_percent
        return {y: YearScore(0.0, 25.0 * (cg - 7.25) * self.shape[y] + self.flat[y],
                             -2.0 * (eitc - 40.0) * self.shape[y]) for y in years}


def scored(score_years=None, credits=None, mid=(10.0, 20.0, 30.0, 40.0, 50.0)):
    def scorer(path):
        spec = IncomeTaxSpec.from_dict(yaml.safe_load(Path(path).read_text()))
        return build_result(spec, make_res(mid=mid, credits=credits), YEARS, 2027, PROVENANCE)
    return scorer


class Page(HTMLParser):
    VOID = {"meta", "link", "img", "br", "hr", "input"}

    def __init__(self, text: str):
        super().__init__()
        self.stack, self.tags, self.words, self.h1 = [], [], [], ""
        self.feed(text)
        self.close()
        assert not self.stack, self.stack

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append(tag)

    def handle_endtag(self, tag):
        assert self.stack and self.stack.pop() == tag, tag

    def handle_data(self, data):
        if "h1" in self.stack:
            self.h1 += data
        if "style" not in self.stack:
            self.words.append(data)

    @property
    def text(self) -> str:
        return " ".join(" ".join(self.words).split())


def run(tmp_path, text, reply, *, loader=None, scorer=None, **kw):
    path = tmp_path / "text.txt"
    path.write_text(text)
    code = ask.cmd_ask(args(text_file=str(path), out=str(tmp_path / "out"), name=kw.pop("name", "a_plan"),
                            yes=True, **kw), lambda prompt: reply, scorer or scored(),
                       scorer_loader=loader or (lambda population: (YearlyScorer(), YEARS)))
    return code


def outputs(tmp_path, name="a_plan"):
    page = (tmp_path / "out" / f"{name}.report.html").read_text()
    return Page(page), page, (tmp_path / "out" / f"{name}.note.md").read_text()


# --------------------------------------------------------------------------- the warning


def test_an_average_that_misses_years_is_warned_with_the_every_year_answer(tmp_path, capsys):
    assert run(tmp_path, CG_TEXT, CG_BLANK, raise_=50.0) == 0
    shown = capsys.readouterr().out
    page, _, note = outputs(tmp_path)
    warning = next(line for line in shown.splitlines() if line.startswith("WARNING: ")).removeprefix("WARNING: ")
    assert "falls short of it in 2028 (by $" in warning and "a capital gains rate of 9.95% would meet it" in warning
    assert "--every-year --out" in shown and "python -m fiscal_notes confirm" in shown
    assert warning in note.split("## Revenue")[0]          # the same words, in the note's bottom line
    assert warning in page.text                            # and in the report
    assert "under two settings of the capital gains rate" in page.text


def test_the_command_printed_scores_the_every_year_answer(tmp_path, capsys):
    run(tmp_path, CG_TEXT, CG_BLANK, raise_=50.0, title="Gains plan", no_pdf=True)
    command = next(line for line in capsys.readouterr().out.splitlines() if "--every-year" in line)
    argv = shlex.split(command)[3:]
    assert ask.cmd_confirm(args(reading=argv[1], raise_=float(argv[3]), every_year=True, out=argv[argv.index("--out") + 1],
                                title=argv[argv.index("--title") + 1], no_pdf=True),
                           scored(), scorer_loader=lambda population: (YearlyScorer(), YEARS)) == 0
    other = tmp_path / "out" / "every_year" / "a_plan.spec.yaml"
    assert argv[0] == "confirm" and yaml.safe_load(other.read_text())["income_tax"]["capital_gains_rate"] == 9.95


def test_no_year_missed_means_no_warning(tmp_path, capsys):
    level = lambda population: (YearlyScorer(shape=(1.0,) * 5), YEARS)          # noqa: E731
    assert run(tmp_path, CG_TEXT, CG_BLANK, raise_=50.0, loader=level) == 0
    page, _, note = outputs(tmp_path)
    assert "WARNING" not in capsys.readouterr().out
    assert "falls short" not in note + page.text and "under two settings" not in page.text


def test_no_setting_meets_every_year(tmp_path, capsys):
    stuck = lambda population: (YearlyScorer((10.0, 1.0, 1.0, 1.0, 1.0), (0.0, -500.0, 0, 0, 0)), YEARS)   # noqa: E731
    assert run(tmp_path, CG_TEXT, CG_BLANK, raise_=50.0, loader=stuck) == 0
    shown = capsys.readouterr().out
    page, _, _ = outputs(tmp_path)
    assert "no setting meets it in every year (the closest is a capital gains rate of 13%)" in shown
    assert "To score that answer" not in shown and "Closest in every year: 13%" in page.text


def test_the_eitc_is_warned_and_solved_for_every_year(tmp_path, capsys):
    reply = answer(edit("eitc_percent", "___ per cent", percent="BLANK"))
    assert run(tmp_path, "The credit is ___ per cent.", reply, raise_=-40.0) == 0
    shown = capsys.readouterr().out
    assert "falls short of it in 2027" in shown and "an EITC of 50% of the federal credit would meet it" in shown


def test_opposite_signs_with_no_goal(tmp_path, capsys):
    assert run(tmp_path, TOP_TEXT, TOP, scorer=scored(mid=(100.0, -2.0, 5.0, -3.0, 5.0))) == 0
    shown = capsys.readouterr().out
    page, _, note = outputs(tmp_path)
    words = "The five-year total is a gain of $105.0 million, but the plan loses money in 2028 and 2030."
    assert words in shown and words in note and words in page.text
    assert gl.sentence(gl.unsolved({2027: -10.0, 2028: 1.0})).endswith("brings in money in 2028.")
    assert gl.sentence(gl.unsolved({2027: 10.0, 2028: -0.01})) is None


def test_one_goal_dict_reaches_the_note_and_the_report(tmp_path, monkeypatch):
    seen = []
    real_note, real_report = ask.render_note, rp.render_report

    def note(translation, score):
        seen.append(translation["goal"])
        return real_note(translation, score)

    def report(translation, score, **kw):
        seen.append(kw["goal"])
        return real_report(translation, score, **kw)

    monkeypatch.setattr(ask, "render_note", note)
    monkeypatch.setattr(rp, "render_report", report)
    run(tmp_path, CG_TEXT, CG_BLANK, raise_=50.0)
    assert seen[0] is seen[1]
    assert set(seen[0]) >= {"amount", "every_year", "setting", "by_year", "missed", "alternative"}


def test_a_note_without_a_warning_is_unchanged(tmp_path):
    run(tmp_path, TOP_TEXT, TOP)
    r = ask.load_reading(tmp_path / "out" / "a_plan.reading.json")
    score = scored()(tmp_path / "out" / "a_plan.spec.yaml")
    assert (tmp_path / "out" / "a_plan.note.md").read_text() == ask.render_note(
        ask.note_translation(r, None, None, None), score)


# --------------------------------------------------------------------------- the report's sections


def test_sections_of_a_rate_rise(tmp_path):
    run(tmp_path, TOP_TEXT, TOP)
    page, raw, _ = outputs(tmp_path)
    for title in ("What it changes", "Change in revenue against current law", "Change in income tax by income class",
                  "Revenue by tax year", "About these numbers", "Draft estimate, not reviewed"):
        assert title in page.text
    for absent in ("from income tax and from credits", "under two settings", "How firm", "Read this before",
                   "Not in the estimate", "Open questions", "Filled in by us", "Credits are priced"):
        assert absent not in page.text, absent
    assert "script" not in page.tags and "svg" in page.tags and "data:image/png;base64," in raw
    assert "#plan=" in raw and "—" not in page.text and "MID" not in page.text and "-0.0" not in page.text


def test_credits_only_leaves_out_who_pays_and_says_why(tmp_path):
    reply = answer(edit("eitc_percent", "30 per cent", percent=30))
    credits = [(-10.0, 0.0)] * 5
    run(tmp_path, "The credit is 30 per cent.", reply, scorer=scored(mid=(0.0,) * 5, credits=credits))
    page, _, _ = outputs(tmp_path)
    assert "changes only tax credits" in page.text and "from income tax and from credits" not in page.text
    assert "by income class, tax year 2027 Income class Change" not in page.text
    assert "costs $10.0 million a year" in page.text and "raises" not in page.text


def test_a_cut(tmp_path):
    run(tmp_path, TOP_TEXT, TOP, scorer=scored(mid=(-10.0, -20.0, -30.0, -40.0, -50.0)))
    page, _, _ = outputs(tmp_path)
    assert "costs $30.0 million a year on average" in page.text and "paid by filers at $1 million" not in page.text


def test_stress_cases_shown_skipped_and_failing(tmp_path, capsys, monkeypatch):
    rows = [{"gains_level": "2022", "response": "low", "top_incomes": "mid", "raises_$M": v} for v in (60.0, 40.0)]
    monkeypatch.setattr(report_parts.search, "stress", lambda *a: rows)
    monkeypatch.setattr(report_parts, "gains_scorers", lambda scorer: {})
    run(tmp_path, CG_TEXT, CG_BLANK, raise_=50.0)
    assert "reached in 1 of 2" in capsys.readouterr().out
    assert "in 1 of 2 cases" in outputs(tmp_path)[0].text

    run(tmp_path, CG_TEXT, CG_BLANK, raise_=50.0, no_stress=True)
    assert "How firm" not in outputs(tmp_path)[0].text and "Stress" not in capsys.readouterr().out

    monkeypatch.undo()
    monkeypatch.setenv("CHROME_BIN", "/nonexistent/chrome")
    run(tmp_path, CG_TEXT, CG_BLANK, raise_=50.0)          # the fake scorer has no population
    assert "Stress cases not run" in capsys.readouterr().out and "How firm" not in outputs(tmp_path)[0].text


def test_bill_and_model_text_is_escaped(tmp_path):
    text = 'The top rate is 14 per cent <script>alert("x")</script>.'
    reply = answer(edit("set_top_rate", '14 per cent <script>alert("x")</script>', rate=14),
                   questions=["<img src=x onerror=1>"])
    run(tmp_path, text, reply, title="<b>Bold</b>")
    page, raw, _ = outputs(tmp_path)
    assert "<script" not in raw and "<img src=x" not in raw and "<b>Bold" not in raw
    assert 'alert("x")' in page.text and page.h1 == "<b>Bold</b>"


@pytest.mark.parametrize("title, name, want", [
    (None, "working_families_package", "Proposed tax change"),
    ("Working families package", "working_families_package", "Working families package"),
    ("a_file_name", "plan", "Proposed tax change"),
    (None, "plan", "plan"),
])
def test_the_heading_is_never_a_slug(tmp_path, title, name, want):
    run(tmp_path, TOP_TEXT, TOP, name=name, title=title)
    assert outputs(tmp_path, name)[0].h1 == want


def test_confirm_takes_out_and_title(tmp_path):
    run_ask(tmp_path, CG_TEXT, CG_BLANK)
    reading = tmp_path / "out" / "p.reading.json"
    other = tmp_path / "elsewhere"
    assert ask.cmd_confirm(args(reading=str(reading), out=str(other), title="My plan", set=9.0, no_pdf=True),
                           scored()) == 0
    assert Page((other / "p.report.html").read_text()).h1 == "My plan"
    assert [p.name for p in reading.parent.iterdir()] == ["p.reading.json"]


def test_the_flags_parse(capsys):
    for cmd in ("ask", "confirm"):
        with pytest.raises(SystemExit):
            main([cmd, "--help"])
        shown = capsys.readouterr().out
        assert all(flag in shown for flag in ("--title", "--no-pdf", "--no-stress", "--out"))


def test_bracket_changes_are_one_row_per_threshold():
    rows = report_parts.bracket_rows(["TY2027: joint bracket from $19,200: new, 3.2%",
                                      "TY2027: joint bracket from $1,000,000: removed (was 13%)",
                                      "TY2029: joint bracket from $19,200: 2.5% -> 3.2%"])
    assert rows == [{"change": "Joint rate from $19,200", "current": "no bracket from 2027; 2.5% from 2029",
                     "plan": "3.2%"},
                    {"change": "Joint rate from $1,000,000 (from 2027 only)", "current": "13%", "plan": "removed"}]


def test_a_whole_bill_fills_what_it_changes(tmp_path):
    bill = sorted((Path(__file__).parent / "bills").glob("*2306*"))[0].read_text()
    credits = [(-10.0, -5.0)] * 5
    assert run(tmp_path, bill, ex.response_text("2026_HB2306_HD1"), scorer=scored(credits=credits)) == 0
    page, _, _ = outputs(tmp_path)
    for words in ("What it changes", "Joint rate from $19,200", "State EITC", "Food/excise credit",
                  "Not in the estimate"):
        assert words in page.text, words


# --------------------------------------------------------------------------- the PDF


def test_missing_chrome_keeps_the_html_and_the_exit_code(tmp_path, capsys):
    assert run(tmp_path, TOP_TEXT, TOP) == 0
    shown = capsys.readouterr().out
    lines = [line for line in shown.splitlines() if line.startswith("No PDF: ")]
    assert len(lines) == 1 and (tmp_path / "out" / "a_plan.report.html").exists()
    assert not (tmp_path / "out" / "a_plan.report.pdf").exists()


def test_no_chrome_anywhere(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "find_chrome", lambda: None)
    assert "no Chrome" in rp.write_pdf(tmp_path / "a.html", tmp_path / "a.pdf")


def test_no_pdf_says_nothing_about_chrome(tmp_path, capsys):
    run(tmp_path, TOP_TEXT, TOP, no_pdf=True)
    assert "No PDF" not in capsys.readouterr().out


def test_a_chrome_that_hangs_is_stopped(tmp_path):
    fake = tmp_path / "chrome"
    fake.write_text("#!/bin/sh\nsleep 60\n")
    fake.chmod(0o755)
    page = tmp_path / "a.html"
    page.write_text("x")
    with pytest.MonkeyPatch.context() as m:
        m.setenv("CHROME_BIN", str(fake))
        assert "did not produce one" in rp.write_pdf(page, tmp_path / "a.pdf", timeout=0.5)


@pytest.mark.skipif(FIRST_CHROME is None or not Path(FIRST_CHROME).exists(), reason="no Chrome here")
def test_a_pdf_is_printed(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROME_BIN", FIRST_CHROME)
    page = tmp_path / "a.html"
    page.write_text("<!doctype html><title>t</title><p>Hawaiʻi</p>")
    assert rp.write_pdf(page, tmp_path / "a.pdf") is None
    assert (tmp_path / "a.pdf").read_bytes().startswith(b"%PDF")


def test_current_law_is_cited(tmp_path):
    reply = answer(edit("set_top_rate", "14 per cent", rate=14))
    run(tmp_path, "The top rate is 14 per cent.", reply)
    assert "235-51(a)" in outputs(tmp_path)[0].text
