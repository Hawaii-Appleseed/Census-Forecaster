"""The Council on Revenues' letters: the reader, the page's links, the bundled tables and the Act 24 updater."""
import csv
import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest
from state_revenue import cor_acts
from state_revenue.cor import DATA_PATH
from state_revenue.cor_acts import LetterError, parse_letter
from state_revenue.scripts.refresh_cor_acts import letter_urls, tables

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


def test_letter_links():
    base = "https://files.hawaii.gov/tax/useful/cor/"
    page = (f'<a href="{base}2026-09-03 GF-Rpt2-GOV.pdf">General Fund Forecast &#8211; <b>September 3, 2026</b></a>'
            f'<a href="{base}2026-09-03-GF-notice.pdf">General Fund Forecast – September 3, 2026</a>'
            f'<a href="{base}2026-TPI-Rpt2Gov.pdf">Total Personal Income Forecast – July 30, 2026</a>'
            f'<a href="{base}2018gf-Rpt2Gov.pdf">General Fund Forecast – March 13, 2018</a>')
    assert letter_urls([page]) == {date(2026, 9, 3): base + "2026-09-03%20GF-Rpt2-GOV.pdf"}


def test_current_table_keeps_the_latest_letter_for_each_year():
    first = parse_letter(_letter("Act 24, SLH 2026, a. The estimated gain to the General Fund is $1.0 million in FY 2027 "
                                 "and $2.0 million in FY 2028."))
    second = parse_letter(_letter("Act 24, SLH 2026, a. The estimated gain to the General Fund is $3.0 million in FY 2028."))
    history, current, fund = tables({date(2026, 5, 21): ("a", first), date(2026, 9, 3): ("b", second)})
    assert len(history) == 3 and len(fund) == 14
    assert [(r["fiscal_year"], r["amount_M"], r["url"]) for r in current] == [(2027, 1.0, "a"), (2028, 3.0, "b")]


def test_bundled_totals_match_the_line_item_tables():
    lines = {m["meeting"]: m["estimates"] for m in json.loads(DATA_PATH.read_text(encoding="utf-8"))["meetings"]}
    compared = 0
    for r in _rows(cor_acts.GENERAL_FUND):
        # DOTAX's March 2023 attachment repeats January's numbers; the letter has the Council's.
        if r["meeting"] == "2023-03-07" or r["fiscal_year"] not in lines.get(r["meeting"], {}):
            continue
        assert int(r["total_K"]) == pytest.approx(lines[r["meeting"]][r["fiscal_year"]]["total"], abs=5), r
        compared += 1
    assert compared >= 180


def test_act24_file_matches_the_letter_it_names():
    source = json.loads((RAW / "dotax_act24_source.json").read_text(encoding="utf-8"))
    letter = {int(r["fiscal_year"]): float(r["amount_M"]) for r in _rows(cor_acts.ESTIMATES)
              if r["url"] == source["letter_url"] and r["act"] == "Act 24, SLH 2026" and r["amount_M"]}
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
    new = act24.updated_lines({"brackets": [1.0], "renewable_energy": [5.0], "other_credits": [0.5]}, [2.0], [7.8])
    assert new == {"brackets": [2.0], "renewable_energy": [5.0], "other_credits": [0.8]}
    assert act24.updated_lines({"brackets": [1.0], "other_credits": [0.5]}, [2.0], [2.1])["other_credits"] == [0.0]


def test_deck_url():
    act24 = _script("update_act24_state_estimate")
    base = "https://files.hawaii.gov/tax/useful/cor/"
    page = "".join(f'<a href="{base}{n}">' for n in (
        "2026-09-03-COR-GF-Presentation-DOTAX.pdf", "2026gf01_07_DOTAX_presentation.pdf", "2026-07-COR-TPI-Presentation.pdf"))
    assert act24.deck_url(page, date(2026, 9, 3)).endswith("2026-09-03-COR-GF-Presentation-DOTAX.pdf")
    assert act24.deck_url(page, date(2026, 1, 7)).endswith("2026gf01_07_DOTAX_presentation.pdf")
    assert act24.deck_url(page, date(2026, 7, 30)) is None


def test_watch_report():
    watch = _script("cor_watch")
    fund = "meeting,fiscal_year,total_K\n2026-09-03,2027,10000000\n"
    acts = 'act,part,fiscal_year,amount_M\n"Act 24, SLH 2026",1,2028,145.2\n"Act 5, SLH 2025",1,2028,3.0\n'
    none = "meeting,act,review\n"
    before = {watch.FUND: fund, watch.CURRENT: acts, watch.ESTIMATES: none}
    after = {watch.FUND: fund + "2027-01-06,2027,10200000\n",
             watch.CURRENT: acts.replace("145.2", "150.2") + '"Act 9, SLH 2026",1,2028,-2.0\n',
             watch.ESTIMATES: none + '2027-01-06,"Act 11, SLH 2026",unclear\n'}
    assert watch.summary(before, after) == [
        "General Fund, FY2027: $10.20 billion (was $10.00 billion)",
        "Changed: Act 24, SLH 2026: $145.2 million to $150.2 million over the years that moved (FY2028 to FY2028)",
        "New: Act 9, SLH 2026: −$2.0 million over FY2028 to FY2028",
        "Wording this could not read, for a person: Act 11, SLH 2026"]


def test_watch_keeps_a_new_comparison_table_only_if_nothing_else_moved():
    watch = _script("cor_watch")
    doc = ("*Generated by a (git `1`)*\n\n**MID**\n\n| 5 |\n\n**Against the Department of Taxation's estimate (five years)** x\n\n"
           "| **Total** | 1 |\n\n**Act 24 against**\n\n| 7 |\n")
    same = watch.outside_dotax_table(doc)
    assert watch.outside_dotax_table(doc.replace("| 1 |", "| 2 |").replace("`1`", "`2`")) == same
    assert watch.outside_dotax_table(doc.replace("| 5 |", "| 6 |")) != same
    assert watch.outside_dotax_table(doc.replace("| 7 |", "| 6 |")) != same
