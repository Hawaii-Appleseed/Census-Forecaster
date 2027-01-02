"""Plain-word lookup, the full tax code and the timeline."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tax_law import LawError, code, find, guidance, load, lookup, overlay, property, quiz, timeline
from tax_law.cli import main
from tax_law.corpus import TEXT, source_text, squash
from tax_law.words import LABELS

QUESTIONS = quiz.questions()


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["ask"][:60])
def test_the_answer_is_in_front_of_the_reader(q):
    out = lookup.answer(q["ask"], q["year"])
    if "property" in q:
        assert property.asked(q["ask"]) == [q["property"]]
    if "guidance" in q:
        assert q["guidance"] in guidance.search(q["ask"])
        out += lookup.text(guidance.documents()[q["guidance"]].name)
    if "record" in q:
        assert q["record"] in find.provisions(q["ask"])[:2]
    if "section" in q:
        assert f"HRS §{q['section']} " in out                        # listed by the search, then read in full
        out = find.section_text(q["section"])
    assert q["shows"] in squash(out)


def test_the_questions_are_well_formed():
    assert len(QUESTIONS) >= 40 and len({q["ask"] for q in QUESTIONS}) == len(QUESTIONS)
    for q in QUESTIONS:
        assert sum(k in q for k in ("record", "section", "property", "guidance")) + (q.get("held") is False) == 1 and q["says"]
        assert q.get("record") is None or q["record"] in LABELS


def test_marking():
    q = {"says": [r"\b20 ?%"], "never": ["40 ?%"]}
    assert quiz.misses(q, "It is 20%.") == []
    assert len(quiz.misses(q, "It is 40%.")) == 2


# --- what the search must not do -------------------------------------------------

@pytest.mark.parametrize("ask", ["conveyance tax rate on a $2 million home", "estate tax exemption", "corporate income tax rate", "zebra"])
def test_nothing_on_record_is_said_plainly(ask):
    assert find.provisions(ask) == []
    assert "Nothing on record" in find.answer(ask, 2027)


def test_the_verb_get_is_not_the_tax():
    assert "excise" not in find._question("how do I get a refund")
    assert "excise" in find._question("is rent subject to GET")


def test_a_change_after_the_year_asked_is_shown():
    assert "FROM 2028: 20%" in find.answer("EITC", 2027)
    assert "FROM" not in find.answer("EITC", 2028).split("## Statute")[0]


def test_an_earlier_sessions_law():
    assert "11% over $400,000" in find.answer("income tax brackets", 2027, as_of=2023)


def test_no_record_is_not_no_law():
    assert find.said("transient_accommodations.cruise_fare_rate", 2024, None) == "no record for these years"
    assert find.said("general_excise.county_surcharge.highest_rate", 2031, None) == "not in law"


# --- the code --------------------------------------------------------------------

def test_the_code_is_whole_and_agrees_with_the_records_texts():
    assert len(code.sections()) == 751 and {s.chapter for s in code.sections().values()} == set(code.CHAPTERS)
    for path in (TEXT / "hrs").glob("*.txt"):
        if path.stem in code.sections():
            assert squash(code.section(path.stem).text) == source_text(f"hrs/{path.name}")


def test_every_act_on_record_from_2026_is_in_the_list_of_changes():
    changed = {(a.act, n) for a in code.amendments() if a.year == 2026 for n in a.sections}
    for r in load().records:
        if r.session == 2026 and r.act and code.base(r.section) in code.sections():
            assert (int(r.act.split("c ")[1].split(",")[0]), code.base(r.section)) in changed, r.id


def test_a_section_an_act_changed_says_so():
    out = find.section_text("HRS §235-51(a)")
    assert "CHANGED SINCE by Act 24 of 2026" in out and "13.00%" in out.split("--- Act 24")[1]
    assert "CHANGED SINCE" not in find.section_text("247-2")
    assert "adds a new section to chapter 235" in find.section_text("235-7")


def test_a_word_in_a_section():
    out = find.section_text("237-24.3", "food")
    assert "food coupons" in out and "hospital" not in out


def test_a_section_not_held():
    with pytest.raises(LawError, match="231 to 257"):
        code.section("383-1")
    assert main(["text", "383-1"]) == 2


def test_the_list_of_acts():
    listing = ("HB0389 HD1 SD1 (SSCR 3101)         014 2026   RELATING TO DRONES.\n" + " " * 45 + "Effective: May 19, 2026\n\n"
               "SB3125 SD1 HD1 CD2 (SENATE FLOOR   024 2026   RELATING TO INCOME TAX.\n"
               + "AMENDMENT 8)".ljust(45) + "Effective: This Act shall take effect upon its approval (May\n" + "OR FLOOR".ljust(45) + "21, 2026).\n\n"
               + "HB2099                            008 2026   RELATING TO VACANCIES.\n")
    assert code.act_rows(listing, 2026) == [
        (14, "HB389", "SD1", "May 19, 2026"),
        (24, "SB3125", "CD2", "This Act shall take effect upon its approval (May 21, 2026)."),
        (8, "HB2099", "", "")]


# --- the skill and the page ------------------------------------------------------

def test_the_skill_names_commands_that_exist(capsys):
    text = (quiz.ROOT / ".claude/skills/tax-law/SKILL.md").read_text(encoding="utf-8")
    head = yaml.safe_load(text.split("---")[1])
    assert head["name"] == "tax-law" and len(head["description"]) <= 1024
    assert main(["find", "solar", "credit", "--year", "2028"]) == 0
    assert "FROM 2030: not in law" in capsys.readouterr().out


def test_the_timeline_covers_every_provision_and_year():
    rows = timeline.rows()
    assert [r["id"] for r in rows] == list(LABELS)
    for r in rows:
        assert sum(c["to"] - c["from"] + 1 for c in r["cells"]) == timeline.LAST - timeline.FIRST + 1, r["id"]
    eitc = next(r for r in rows if r["id"] == "credits.eitc.percent")["cells"]
    assert [(c["from"], c["short"], c["why"]) for c in eitc] == [(2024, "40%", ""), (2028, "20%", "lapse")]
    solar = next(r for r in rows if r["id"] == "credits.renewable_energy")["cells"]
    assert (solar[-1]["from"], solar[-1]["none"], solar[-1]["why"]) == (2030, True, "act")
    assert "{{" not in timeline.page()


# --- a bill over the timeline ----------------------------------------------------

RESPONSES = quiz.ROOT / "tests" / "fiscal_notes"


def _bill(folder: str, name: str) -> dict:
    from tax_law.cli import _plan

    return _plan(str(RESPONSES / folder / f"{name}.json"))


def test_a_bill_on_the_timeline():
    laid = timeline.bill_rows(_bill("responses", "2026_HB2306_HD1"))
    assert set(laid) == {"income_tax.brackets", "credits.eitc.percent", "credits.food_excise.table"}
    eitc = laid["credits.eitc.percent"]
    assert [(c["from"], c["to"], c["same"]) for c in eitc] == [(2024, 2027, True), (2028, timeline.LAST, False)]
    assert eitc[1]["lines"] == ["20% -> 40%"]
    for cells in laid.values():
        assert sum(c["to"] - c["from"] + 1 for c in cells) == timeline.LAST - timeline.FIRST + 1


def test_an_enacted_bill_changes_nothing_in_todays_law_and_something_in_the_law_before_it():
    act24 = _bill("responses", "2026_SB3125_CD2")
    assert timeline.bill_rows(act24) == {}
    assert "changes nothing" in timeline.page(act24)
    assert set(timeline.bill_rows(act24, as_of=2025)) == {"income_tax.brackets"}


def test_a_state_tax_bill_on_the_timeline():
    hotel = timeline.bill_rows(_bill("responses_state", "2026_HB604_Introduced"))["transient_accommodations.rate"]
    assert [(c["from"], c.get("lines")) for c in hotel] == [(2024, None), (2026, ["11% -> 12%"]), (2031, ["10% -> 11%"])]
    liquor = timeline.bill_rows(_bill("responses_state", "2026_HB1991_Introduced"))["liquor.tax_dollars_per_gallon"]
    assert liquor[1]["short"].startswith("From 2026-07-01: ") and not liquor[2]["short"].startswith("From")
    assert "General excise tax on groceries: taxed -&gt; exempt" in timeline.page(_bill("responses_state", "2026_HB1585_Introduced"))


def test_highway_diesel_is_the_whole_tax_in_a_plan_and_an_addition_in_the_statute():
    new = overlay.lay_state({"effective": "2028-01-01", "fuel": {"cents_per_gallon": {"diesel_highway": 20}}}, [2028])[0].proposed.value
    assert (new["diesel_off_highway"], new["diesel_highway_additional"], new["gasoline"]) == (1, 19, 16)


def test_every_setting_of_a_state_plan_reaches_a_record():
    spec = {"effective": "2028-01-01", "general_excise": {"rates": {"retailing": 5, "other_rentals": 5}}, "transient_accommodations": {"rate": 12},
            "cigarettes": {"cents_per_cigarette": 20}, "fuel": {"cents_per_gallon": {"gasoline": 20}, "dollars_per_barrel": 2},
            "liquor": {"dollars_per_gallon": {"beer": 1}}, "rental_vehicle": {"dollars_per_day": 9}}
    from fiscal_notes import state_taxes

    assert set(overlay.STATE_BLOCKS) == set(state_taxes.BLOCKS) and overlay.is_state(state_taxes.validate_spec(spec))
    assert len(overlay.lay_state(spec, [2028])) == 8


def test_a_plan_with_no_name_is_named_by_its_file():
    from tax_law.cli import _plan

    here = Path(__file__).parents[1] / "fiscal_notes"
    assert _plan(str(here / "responses_state/2026_HB604_Introduced.json"))["label"] == "HB 604 Introduced (2026)"
    page = timeline.page(_plan(str(here / "responses_state/2026_HB604_Introduced.json")))
    assert "<b>HB 604 Introduced (2026)</b> is laid over" in page


def test_a_file_that_is_no_plan(tmp_path, capsys):
    (tmp_path / "x.yaml").write_text("just words")
    assert main(["timeline", "--bill", str(tmp_path / "x.yaml"), "-o", str(tmp_path / "y.html")]) == 2
    assert "cannot lay" in capsys.readouterr().err and not (tmp_path / "y.html").exists()


# --- the hub's copy ----------------------------------------------------------------

def test_the_hub_export(tmp_path):
    from tax_law import hub

    with pytest.raises(FileNotFoundError):
        hub.write(tmp_path)
    (tmp_path / "functions/api").mkdir(parents=True)
    (tmp_path / "functions/api/mcp.js").write_text("")
    stale = tmp_path / "data/tax-law/sections/235-999.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    names = {str(p.relative_to(tmp_path)) for p in hub.write(tmp_path)}
    assert {"data/tax-law/records.json", "data/tax-law/index/w-e.json", "data/tax-law/sections/235-55.75.json", "dev/fixtures/taxlaw_golden.json"} <= names
    assert not stale.exists()
    # a request there has 10 ms of CPU, and reading these is most of it
    assert max(p.stat().st_size for p in (tmp_path / "data").rglob("*.json")) < 120_000
    for p in hub.records()["provisions"]:
        assert (p["runs"][0]["from"], p["runs"][-1]["to"]) == (2018, hub.LAST)
