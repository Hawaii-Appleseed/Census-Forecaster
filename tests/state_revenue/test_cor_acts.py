"""The Council on Revenues' letters: the reader, the page's links, the bundled tables and the Act 24 updater."""
import csv
import functools
import importlib.util
import json
import re
import subprocess
import urllib.error
from datetime import date, datetime
from pathlib import Path

import pytest
from state_revenue import cor_acts
from state_revenue.cor import DATA_PATH
from state_revenue.cor_acts import LetterError, parse_letter
from state_revenue.scripts import refresh_cor_acts as refresh

pytestmark = pytest.mark.smoke
REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "packages/tax_modeler/src/tax_modeler/data/raw"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _letter(*acts, years=range(2027, 2034)):
    table = "\n".join(f"      {y}        ${10_000_000 + 1000 * y:,}        2.5%" for y in years)
    return ("                         September 9, 2026\n\nThe Honorable Governor\n\n"
            f"The Council forecasts General Fund tax revenues:\n\n{table}\n\n"
            + "\n\n".join(f"   •   {a}" for a in acts) + "\n\nSincerely,\n")


def test_reads_totals_and_each_way_of_giving_years():
    got = parse_letter(_letter(
        "Act 24, SLH 2026, amends the brackets. The estimated gain to the General Fund is $145.2 million in\n"
        "       FY 2028, $222.7 million in FY 2029, and $233.5 million in FY 2030.",
        "Act 58, SLH 2024, ends a credit. The estimated loss to the General Fund is $1,010.5 million in FY 2028.",
        "Act 9, SLH 2025, caps a credit. The estimated gain to the General Fund is $10.0 million per year.",
        "Act 163, SLH 2023, widens a credit. The estimated decline to the General Fund is $5.0 million in FY 2028."))
    assert got.letter_date == date(2026, 9, 9)
    assert got.general_fund[2027] == (12_027_000, 2.5) and len(got.general_fund) == 7
    acts = {a.act: a for a in got.acts}
    assert acts["Act 24, SLH 2026"].amounts == {2028: 145.2, 2029: 222.7, 2030: 233.5}
    assert acts["Act 58, SLH 2024"].amounts == {2028: -1010.5}
    assert set(acts["Act 9, SLH 2025"].amounts.values()) == {10.0} and len(acts["Act 9, SLH 2025"].amounts) == 7
    assert acts["Act 163, SLH 2023"].amounts == {2028: -5.0}
    assert not any(a.review for a in got.acts)


@pytest.mark.parametrize("text", [
    "Act 7, SLH 2026, changes filing dates. The effect on the General Fund is indeterminate.",
    "Act 7, SLH 2026, moves money. The estimated gain to the General Fund is $5.0 million once the program starts.",
    "Act 7, SLH 2026, does both. The estimated gain to the General Fund is $5.0 million in FY 2028 and the loss to the "
    "General Fund is $3.0 million in FY 2029.",
])
def test_wording_it_does_not_know_gets_no_number(text):
    act, = parse_letter(_letter(text)).acts
    assert act.amounts == {} and act.review


def test_a_page_that_is_not_a_letter_is_an_error():
    with pytest.raises(LetterError):
        parse_letter("Agenda\nCouncil on Revenues\n")


CUR = "https://files.hawaii.gov/tax/useful/cor/"
OLD = CUR + "archive/"


def test_letter_links_survive_the_pages_broken_html():
    page = (f'<td><a href="{CUR}min.pdf">minutes<a/></td></tr><td><a href="{CUR}2026-09-03 GF-Rpt2-GOV.pdf">General Fund '
            f'Forecast &#8211; <b>September 3, 2026</b></a><br /><a href="{CUR}2026gf09-03_attach_1.pdf">Attachment 1</a>'
            f"<a class='x' href='/tax/2027gf01-06with0109_RptGov.pdf'>General Fund Forecast</a>"
            f'<a href="{CUR}letter7.pdf">General Fund Forecast – March 9, 2027</a>'
            f'<a href="{CUR}2026-09-03-GF-notice.pdf">General Fund Forecast – September 3, 2026</a>'
            f'<a href="{CUR}2026-TPI-Rpt2Gov.pdf">Total Personal Income Forecast – July 30, 2026</a>'
            f'<a href="{CUR}2018gf-Rpt2Gov.pdf">General Fund Forecast – March 13, 2018</a>'
            f'<a href="{CUR}2009gf_Rpt2Gov.pdf">General Fund Forecast – March 2009</a>')
    assert refresh.letter_links([page]) == {
        CUR + "2026-09-03%20GF-Rpt2-GOV.pdf": [date(2026, 9, 3)],
        "https://tax.hawaii.gov/tax/2027gf01-06with0109_RptGov.pdf": [date(2027, 1, 6)],
        CUR + "letter7.pdf": [date(2027, 3, 9)]}


def test_a_mistyped_meeting_date_does_not_lose_the_letter():
    # the text says 2026 for a January 2027 meeting; the file name is right
    assert refresh.meeting_of(date(2027, 1, 8), [date(2026, 1, 6), date(2027, 1, 6)]) == date(2027, 1, 6)
    assert refresh.meeting_of(date(2027, 1, 8), [date(2026, 1, 6)]) == date(2027, 1, 8)


GAIN = "Act 24, SLH 2026, a. The estimated gain to the General Fund is ${} million in FY 2027 and ${} million in FY 2028."


@pytest.fixture
def posted(monkeypatch):
    """Letters by address; ``update`` reads them from here."""
    letters = {}

    def download(url, cache):
        if url not in letters:
            raise LetterError("the address does not return a PDF")
        return url
    monkeypatch.setattr(refresh, "download", download)
    monkeypatch.setattr(refresh, "pdf_text", lambda url: letters[url])
    return letters


def _update(urls, history=(), fund=(), **kw):
    return refresh.update({u: [d] for u, d in urls.items()}, list(history), list(fund), None, **kw)


def test_new_revised_moved_and_unreadable_letters(posted):
    may, sept = date(2026, 5, 21), date(2026, 9, 3)
    posted[CUR + "a.pdf"] = _letter(GAIN.format("1.0", "2.0")).replace("September 9", "May 26")
    posted[CUR + "b.pdf"] = _letter("Act 24, SLH 2026, a. The estimated gain to the General Fund is $3.0 million in FY 2028.")
    history, fund, changes, unread = _update({CUR + "b.pdf": sept, CUR + "a.pdf": may, CUR + "c.pdf": sept})
    assert [c.split(":")[0] for c in changes] == ["new", "new"] and len(unread) == 1
    assert [(r["fiscal_year"], r["amount_M"], r["meeting"]) for r in refresh.current(history)] == [
        ("2027", "1.0", "2026-05-21"), ("2028", "3.0", "2026-09-03")]

    # nothing changed: only the newest letter is read again
    del posted[CUR + "a.pdf"]
    assert _update({CUR + "a.pdf": may, CUR + "b.pdf": sept}, history, fund)[2:] == ([], [])

    # replaced in place, then moved to the archive
    posted[CUR + "b.pdf"] = posted[CUR + "b.pdf"].replace("$3.0", "$4.0")
    history, fund, changes, _ = _update({CUR + "b.pdf": sept}, history, fund)
    assert changes[0].startswith("revised") and refresh.current(history)[1]["amount_M"] == "4.0"
    posted[OLD + "b.pdf"] = posted.pop(CUR + "b.pdf")
    history, fund, changes, _ = _update({OLD + "b.pdf": sept}, history, fund)
    assert changes[0].startswith("moved") and refresh.current(history)[1]["url"] == OLD + "b.pdf" and len(fund) == 14


def test_a_dead_link_is_one_letters_problem_and_a_refusal_is_the_runs(tmp_path, monkeypatch):
    def answer(code):
        def fetch(url):
            raise urllib.error.HTTPError(url, code, "", None, None)
        monkeypatch.setattr(refresh, "_fetch", fetch)
    answer(404)
    history, fund, changes, unread = refresh.update({CUR + "a.pdf": []}, [], [], tmp_path)
    assert (history, fund, changes) == ([], [], []) and "dead" in unread[0]
    answer(429)
    with pytest.raises(urllib.error.HTTPError):
        refresh.update({CUR + "a.pdf": []}, [], [], tmp_path)


def test_a_second_letter_about_one_meeting_counts_and_keeps_the_first(posted):
    sept = date(2026, 9, 3)
    posted[CUR + "a.pdf"] = _letter(GAIN.format("1.0", "2.0"))
    posted[CUR + "b.pdf"] = _letter(GAIN.format("1.0", "5.0")).replace("September 9", "September 30")
    history, fund, _, _ = _update({CUR + "b.pdf": sept, CUR + "a.pdf": sept})
    assert len(history) == 4 and refresh.current(history)[1]["amount_M"] == "5.0"
    assert fund[-1]["letter_date"] == "2026-09-30"


def test_bundled_totals_match_the_line_item_tables():
    lines = {m["meeting"]: m["estimates"] for m in json.loads(DATA_PATH.read_text(encoding="utf-8"))["meetings"]}
    compared = 0
    for r in _rows(cor_acts.GENERAL_FUND):
        # DOTAX's March 2023 attachment repeats January's numbers; the letter has the Council's. Later meetings are not
        # checked: a wrong attachment must not hold a letter back.
        if r["meeting"] == "2023-03-07" or r["meeting"] > "2026-09-03" or r["fiscal_year"] not in lines.get(r["meeting"], {}):
            continue
        assert int(r["total_K"]) == pytest.approx(lines[r["meeting"]][r["fiscal_year"]]["total"], abs=5), r
        compared += 1
    assert compared >= 180


def test_act24_file_matches_the_letter_it_names():
    source = json.loads((RAW / "dotax_act24_source.json").read_text(encoding="utf-8"))
    letter = {int(r["fiscal_year"]): float(r["amount_M"]) for r in _rows(cor_acts.ESTIMATES)
              if r["letter_date"] == datetime.strptime(source["letter_date"], "%B %d, %Y").date().isoformat() and r["act"] == "Act 24, SLH 2026" and r["amount_M"]}
    with (RAW / "dotax_act24_estimate.csv").open(encoding="utf-8", newline="") as f:
        head, *body = csv.reader(f)
    for i, year in enumerate(head[1:], 1):
        assert sum(float(r[i]) for r in body) == pytest.approx(letter[int(year) + 1], abs=0.11)


SLIDES = ("Bracket changes\nNET EFFECT 10.0 20.0 30.0 40.0 50.0\n" + "\n" * 9 + "\f"
          "Credits\nTotal credits (1.0) 2.0 3.0 4.0 5.0 6.0\n")


def test_act24_split_is_found_only_when_it_adds_up():
    act24 = _script("update_act24_state_estimate")
    assert act24.find_split(SLIDES, [9.0, 22.0, 33.0, 44.0, 55.0]) == ([10.0, 20.0, 30.0, 40.0, 50.0], [1, 2])
    assert act24.find_split(SLIDES, [9.5, 22.0, 33.0, 44.0, 55.0]) is None
    two = SLIDES + "\fBracket changes, alternative\nNET EFFECT 10.1 20.0 30.0 40.0 50.0\n"
    assert act24.find_split(two, [9.0, 22.0, 33.0, 44.0, 55.0]) is None      # two answers: a person decides


LINES = {"brackets": [10.0, 20.0], "renewable_energy": [5.0, 5.0], "other_credits": [0.0, 0.0]}
SRC = {"date": "September 3, 2026", "letter_date": "September 9, 2026", "five_year_total_M": 40.0, "letter_page": 2,
       "letter_url": "u", "slides": "18", "slides_url": "s", "slides_date": "September 3, 2026"}


def _years(*amounts, url="new"):
    return [{"amount_M": str(a), "meeting": "2027-01-06", "letter_date": "2027-01-08", "url": url} for a in amounts]


def test_a_new_state_total_does_not_wait_for_the_slides():
    act24 = _script("update_act24_state_estimate")
    lines, src, said, person = act24.plan(LINES, SRC, _years(16.0, 27.5), lambda m: None)
    assert not person and "do not show the split yet" in said
    assert lines == {**LINES, "not_itemized": [1.0, 2.5]}
    assert (src["five_year_total_M"], src["letter_date"], src["slides_date"]) == (43.5, "January 8, 2027", "September 3, 2026")
    # a second new total before any slides, then no change, then the slides
    lines, src, _, _ = act24.plan(lines, src, _years(17.0, 27.5), lambda m: None)
    assert lines["not_itemized"] == [2.0, 2.5]
    assert act24.plan(lines, src, _years(17.0, 27.5), lambda m: None) == (lines, src, "", "")
    act24.find_split = lambda deck, total: ([11.0, 21.0], [7, 9])
    lines, src, said, _ = act24.plan(lines, src, _years(17.0, 27.5), lambda m: ("deck", ""))
    assert lines == {"brackets": [11.0, 21.0], "renewable_energy": [5.0, 5.0], "other_credits": [1.0, 1.5]}
    assert (src["slides"], src["slides_url"], src["slides_date"], src["five_year_total_M"]) == (
        "7 and 9", "deck", "January 6, 2027", 44.5)


def test_a_total_that_looks_like_a_misprint_waits_unless_the_slides_confirm_it():
    act24 = _script("update_act24_state_estimate")
    for odd in (_years(150.0, 25.0), _years(-15.0, 54.0)):
        lines, src, said, person = act24.plan(LINES, SRC, odd, lambda m: None)
        assert (lines, src, said) == (LINES, SRC, "") and "no slides confirm it" in person
    act24.find_split = lambda deck, total: ([100.0, 20.0], [1])
    lines, _, said, person = act24.plan(LINES, SRC, _years(150.0, 25.0), lambda m: ("deck", ""))
    assert not person and act24._sum(lines) == [150.0, 25.0]


def test_a_repeated_estimate_changes_nothing_and_moved_links_are_followed():
    act24 = _script("update_act24_state_estimate")
    assert act24.plan(LINES, SRC, _years(15.0, 25.1), lambda m: pytest.fail("no need for slides")) == (LINES, SRC, "", "")
    same_letter = [{**r, "letter_date": "2026-09-09"} for r in _years(15.0, 25.0, url="archive/u")]
    assert act24.follow_links(SRC, same_letter, "archive/s") == {**SRC, "letter_url": "archive/u", "slides_url": "archive/s"}
    assert act24.follow_links(SRC, _years(15.0, 25.0), None) == SRC


def test_deck_url():
    act24 = _script("update_act24_state_estimate")
    page = "".join(f'<a href="{CUR}{n}">x</a>' for n in (
        "2026-09-03-COR-GF-Presentation-DOTAX.pdf", "2026gf01_07_DOTAX_presentation.pdf", "2026-07-COR-TPI-Presentation.pdf",
        "DOTAX-GF-Slides-March-9-2027.pdf"))
    for day, name in ((date(2026, 9, 3), "2026-09-03-COR"), (date(2026, 1, 7), "2026gf01_07"), (date(2027, 3, 9), "DOTAX-GF")):
        assert act24.deck_url([page], day).rsplit("/", 1)[-1].startswith(name)
    assert act24.deck_url([page], date(2026, 7, 30)) is None and act24.deck_url([page], date(2027, 1, 6)) is None


def test_watch_report():
    watch = _script("cor_watch")
    fund = "letter_date,fiscal_year,total_K\n2026-09-09,2027,10000000\n"
    acts = 'act,part,fiscal_year,amount_M\n"Act 24, SLH 2026",1,2028,145.2\n"Act 5, SLH 2025",1,2028,3.0\n'
    none = "letter_date,act,review\n"
    before = {watch.FUND: fund, watch.CURRENT: acts, watch.ESTIMATES: none}
    after = {watch.FUND: fund + "2027-01-08,2027,10200000\n",
             watch.CURRENT: acts.replace("145.2", "150.2") + '"Act 9, SLH 2026",1,2028,-2.0\n',
             watch.ESTIMATES: none + '2027-01-08,"Act 11, SLH 2026",unclear\n'}
    assert watch.summary(before, after) == [
        "General Fund, FY2027: $10.20 billion (was $10.00 billion)",
        "Changed: Act 24, SLH 2026: $145.2 million to $150.2 million over the years that moved (FY2028 to FY2028)",
        "New: Act 9, SLH 2026: −$2.0 million over FY2028 to FY2028",
        "Wording this could not read, left without a number: Act 11, SLH 2026"]


def test_watch_tries_three_days_then_weekly():
    watch = _script("cor_watch")
    assert watch.due({}, "a", 0)
    rec = {"key": "a", "tries": 2, "last": 1000}
    assert watch.due(rec, "a", 1001) and watch.due({**rec, "tries": 3}, "b", 1001)
    assert not watch.due({**rec, "tries": 3}, "a", 1001 + watch.WEEK - 2) and watch.due({**rec, "tries": 9}, "a", 1000 + watch.WEEK)


def test_watch_uses_the_newest_merged_copy_of_itself(tmp_path, monkeypatch):
    def git(where, *a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *a], cwd=where, check=True,
                       capture_output=True)
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "main")
    source = (REPO / "scripts/cor_watch.py").read_text(encoding="utf-8")

    def merged(text):
        (origin / "cor_watch.py").write_text(text, encoding="utf-8")
        git(origin, "add", ".")
        git(origin, "commit", "-q", "-m", "x")
    merged(source)
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    watch, restarts = _script("cor_watch"), []
    monkeypatch.setattr(watch, "REPO", clone)
    monkeypatch.setattr(watch, "run", functools.partial(watch.run, cwd=clone))
    monkeypatch.setattr(watch, "__file__", str(clone / "cor_watch.py"))
    monkeypatch.setattr(watch.os, "execv", lambda *a: restarts.append(a))
    watch.use_newest()
    assert not restarts                                       # already current
    merged(source + "# fixed\n")
    watch.use_newest()
    watch.use_newest()
    assert len(restarts) == 1 and (clone / "cor_watch.py").read_text(encoding="utf-8").endswith("# fixed\n")
    merged(source + "# fixed again\n")
    (clone / "cor_watch.py").write_text("someone's edit", encoding="utf-8")
    watch.use_newest()                                        # an edit in the way: kept, and the run goes on
    assert (clone / "cor_watch.py").read_text(encoding="utf-8") == "someone's edit"
    git(clone, "checkout", "-q", "-f", "-b", "other")
    watch.use_newest()                                        # another branch: left alone
    assert len(restarts) == 1 and (clone / "cor_watch.py").read_text(encoding="utf-8").endswith("# fixed\n")


def test_watch_one_step_failing_does_not_stop_the_other(tmp_path, monkeypatch):
    watch = _script("cor_watch")
    seen = []

    def step(kind, base, *_):
        seen.append((kind, base))
        if kind == "letter":
            raise watch.Stopped("pretend")
        return base
    monkeypatch.setattr(watch, "STATE", tmp_path / "s.json")
    monkeypatch.setattr(watch, "run", lambda *a, **k: None)
    monkeypatch.setattr(watch, "step", step)
    assert watch.main([]) == 1 and seen == [("letter", "origin/main"), ("act24", "origin/main")]


def test_pages_are_read_once_per_run_and_a_refusal_is_tried_again(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(refresh, "_fetch", lambda url: asked.append(url) or b"<p>x</p>")
    assert refresh.council_pages(tmp_path) == refresh.council_pages(tmp_path) == ["<p>x</p>"] * 2 and len(asked) == 2

    watch = _script("cor_watch")
    answers, slept = [*(watch.Stopped("429") for _ in watch.WAITS), _done(0)], []

    def run(*a, **k):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(watch, "run", run)
    monkeypatch.setattr(watch.time, "sleep", slept.append)
    assert watch.check("HEAD", watch.READ, tmp_path).returncode == 0 and slept == list(watch.WAITS)


def test_new_state_estimate_changes_only_dotax_column(monkeypatch):
    render = _script("render_results")
    from tax_modeler.scenarios import dotax_basis
    doc = (REPO / "SB3125_CD1_FORECAST.md").read_text(encoding="utf-8")
    assert render.with_new_state_estimate(doc) == doc
    lines = dotax_basis.dotax_estimate()
    lines.loc["not_itemized"] = 5.0
    monkeypatch.setattr(dotax_basis, "dotax_estimate", lambda: lines)
    new = render.with_new_state_estimate(doc)
    assert "| Newer total, not yet itemized | $25.0M | $0.0M | $0.0M |" in new
    monkeypatch.undo()
    assert render.with_new_state_estimate(new) == doc


# ---- the check from GitHub's side -----------------------------------------------

def _done(code, out="", err=""):
    return subprocess.CompletedProcess([], code, out, err)


FINE = _done(0, "[act 24] current: $1M over five years")
HISTORY = [{"letter_date": "2026-09-09", "meeting": "2026-09-03", "act": "Act 1, SLH 2026", "review": ""}]


def _problems(letters=None, act24=FINE, history=HISTORY, page="", today=date(2026, 12, 23), age=9.0):
    return _script("cor_status").problems(letters or _done(0), act24, history, page, today, lambda url: age)


def test_status_is_quiet_when_main_is_current_and_gives_the_mini_time():
    assert _problems() == []
    new = _done(10, f"CHANGE new: letter of 2027-01-08 (2027-01-06 meeting) {CUR}x.pdf")
    assert _problems(new, age=1.0) == [] and "Not on main yet: new" in _problems(new)[0]


def test_status_reports_what_needs_a_person():
    assert "could not be read" in _problems(_done(1, "", "ERROR: the page has changed"))[0]
    assert "cannot read" in _problems(_done(0, "UNREAD x: no letter date"))[0]
    assert "no slides confirm" in _problems(act24=_done(11, "NEEDS A PERSON: no slides confirm it"))[0]
    assert "Not on main yet" in _problems(act24=_done(10, "UPDATED: x"))[0]
    pending = _done(0, "[act 24] current: $1M over five years; the slides do not show the split yet")
    assert "have not shown the split" in _problems(act24=pending)[0]
    assert _problems(act24=pending, today=date(2026, 9, 15)) == []
    assert "because of its wording" in _problems(history=[{**HISTORY[0], "review": "unclear"}])[0]
    assert "longer than any gap" in _problems(today=date(2027, 3, 1))[0]
    page = f'<a href="{CUR}2027gf01-06_attach_1.pdf">Attachment 1</a><a href="{CUR}2027gf03-10.pdf">notice</a>'
    assert _problems(page=page, today=date(2027, 1, 10)) == []
    assert "2027-01-06 meeting is posted, but no letter" in _problems(page=page, today=date(2027, 1, 20))[0]


def test_status_reports_before_the_workflow_is_cut_off(monkeypatch):
    status = _script("cor_status")
    slept = []
    monkeypatch.setattr(status.subprocess, "run", lambda *a, **k: _done(1, "", "ERROR: HTTP 429"))
    monkeypatch.setattr(status.time, "sleep", slept.append)
    waits = list(status.WAITS)
    assert [status.ask("", waits, step).returncode for step in ("letters", "act24")] == [1, 1]
    assert slept == list(status.WAITS)                        # both steps refused all day: one set of waits between them
    limit = re.search(r"timeout-minutes: (\d+)", (REPO / ".github/workflows/cor-watch.yml").read_text(encoding="utf-8"))
    assert int(limit[1]) >= sum(status.WAITS) / 60 + 15


def test_status_keeps_one_issue():
    status = _script("cor_status")
    calls, issues = [], []

    def gh(*args):
        calls.append(args[:2])
        return json.dumps(issues) if args[:2] == ("issue", "list") else ""
    assert status.keep_issue([], gh) == "nothing to report" and status.keep_issue(["a"], gh) == "opened"
    issues[:] = [{"number": 1, "state": "OPEN", "body": status.body_of(["a"])}]
    assert status.keep_issue(["a"], gh) == "already reported"
    assert status.keep_issue(["a", "b"], gh) == "updated" and status.keep_issue([], gh) == "closed"
    issues[0]["state"] = "CLOSED"                                       # a person dismissed it
    assert status.keep_issue(["a"], gh) == "already reported" and status.keep_issue(["c"], gh) == "opened"
