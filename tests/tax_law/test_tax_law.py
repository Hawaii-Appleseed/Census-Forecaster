"""The tax law records: against their texts, against the model, and the lookup."""
from __future__ import annotations

import dataclasses

import pytest

from tax_law import LATEST_SESSION, Corpus, LawError, load, model_check, tables
from tax_law import corpus as corpus_mod
from tax_law.cli import main

CORPUS = load()


@pytest.fixture(scope="module")
def comparisons():
    return model_check.compare()


# --- the records -------------------------------------------------------------

def test_every_record_is_in_its_text():
    assert CORPUS.problems() == []


def test_the_model_holds_the_law(comparisons):
    """Every current-law number in the model and on the published simulator and receipt equals its record."""
    assert [str(c) for c in comparisons if not c.ok] == []


def test_every_scored_record_is_compared(comparisons):
    scored = {r.id for r in CORPUS.records if r.model == "scored"}
    assert scored == {c.id for c in comparisons} | set(model_check.NOT_COMPARED)
    assert not {c.id for c in comparisons} & set(model_check.NOT_COMPARED)


def test_the_model_check_sees_a_wrong_number(monkeypatch):
    """The error that started this: $1,200 per exemption."""
    from tax_modeler.liability import hawaii

    monkeypatch.setattr(hawaii, "PERSONAL_EXEMPTION", 1_200.0)
    wrong = [c for c in model_check.compare([2027]) if not c.ok]
    assert [(c.where, c.id) for c in wrong] == [("liability.hawaii", "income_tax.personal_exemption")]


# --- the checks catch what they should ---------------------------------------

def _broken(rid, first_year, **changes):
    r = next(r for r in CORPUS.records if (r.id, r.first_year) == (rid, first_year))
    return Corpus((dataclasses.replace(r, **changes),)).problems()


def test_a_value_the_quote_does_not_state():
    assert any("1200 is not in the quoted text" in p for p in _broken("income_tax.personal_exemption", 2018, value=1200))
    # a figure that is only part of a longer one is not stated
    assert _broken("income_tax.personal_exemption", 2018, value=144)


def test_a_quote_that_is_not_in_the_text():
    e = ({"source": "hrs/235-54.txt", "quote": "multiply that number by $1,200"},)
    assert any("quote is not in" in p for p in _broken("income_tax.personal_exemption", 2018, evidence=e, value=1200))


def test_a_bracket_that_differs_from_its_table():
    r = next(r for r in CORPUS.records if r.id == "income_tax.brackets" and r.session == 2026)
    value = {k: [list(x) for x in v] for k, v in r.value.items()}
    value["single"][-1][1] = 14
    assert _broken("income_tax.brackets", 2027, value=value, table=r.table)


def test_a_table_with_a_row_missing_is_refused():
    text = corpus_mod.source_text("acts/2026_act024.txt")
    row = "Over $38,400 but $643.00 plus 5.00% of not over $48,000 excess over $38,400"
    assert row in text
    with pytest.raises(ValueError, match="gap"):
        tables.brackets(text.replace(row, "", 1), "married_filing_jointly", 2026)


@pytest.mark.parametrize("change, message", [
    ({"model": "maybe"}, "model is one of"), ({"evidence": []}, "no evidence"), ({"to": 2017}, "ends before"),
    ({"session": LATEST_SESSION + 1}, "LATEST_SESSION"), ({"rate": 3}, "unknown fields"),
])
def test_malformed_records_are_refused(change, message):
    raw = {"id": "x", "section": "235-1", "session": 2020, "from": 2020, "value": 1, "model": "scored",
           "evidence": [{"source": "hrs/235-54.txt", "quote": "x"}]}
    with pytest.raises(LawError, match=message):
        corpus_mod._record(raw | change)


def test_two_records_the_lookup_could_not_choose_between():
    with pytest.raises(LawError, match="could not choose"):
        Corpus((CORPUS.records[0], CORPUS.records[0]))


# --- the lookup --------------------------------------------------------------

@pytest.mark.parametrize("year, percent, refundable", [(2022, 20, False), (2023, 40, True), (2027, 40, True),
                                                       (2028, 20, True), (2031, 20, True)])
def test_act_163_ends_and_the_earlier_law_returns(year, percent, refundable):
    law = CORPUS.at(year)
    assert (law["credits.eitc.percent"], law["credits.eitc.refundable"]) == (percent, refundable)


def test_the_credits_after_2027_are_those_before_act_163():
    a, b = CORPUS.at(2022), CORPUS.at(2028)
    for rid in ("credits.food_excise.table", "credits.care.expense_limits"):
        assert a[rid] == b[rid] != CORPUS.at(2025)[rid]


@pytest.mark.parametrize("year", range(2027, 2032))
def test_act_24_against_the_law_before_it(year):
    """Before the 2026 session the law was Act 46, as the model's own Act 46 system has it; Act 24 changed the brackets."""
    from tax_modeler.config.tax_system_config import TaxCalculator, TaxSystemRegistry

    before, now = CORPUS.at(year, as_of=2025), CORPUS.at(year)
    act46 = model_check._plain(model_check._system(TaxSystemRegistry.get_act46_system(year), TaxCalculator()))
    assert {k: model_check._plain(before[k]) for k in act46} == act46
    changed = {rid for rid, a, b in CORPUS.changes(before, now) if "scored" in {r.model for r in (a, b) if r}}
    assert changed == {"income_tax.brackets"}


@pytest.mark.parametrize("rid, last, before_2026", [
    ("credits.renewable_energy", 2029, True), ("credits.capital_goods", 2027, True), ("credits.renewable_fuels", 2028, True),
    ("credits.technology_infrastructure", 2027, True), ("credits.research", 2028, True), ("credits.ship_repair", 2026, False)])
def test_credits_that_end(rid, last, before_2026):
    """Act 24 of 2026 ends five credits; the ship repair credit always had an end. Before Act 24 the five went on."""
    assert CORPUS.at(last)[rid] is not None
    after = CORPUS.at(last + 1)
    assert rid not in after or after[rid] is None
    old = CORPUS.at(last + 1, as_of=2025)
    assert (rid in old and old[rid] is not None) == before_2026


@pytest.mark.parametrize("year, as_of, rate", [(2025, 2026, 10.25), (2026, 2024, 10.25), (2026, 2026, 11), (2030, 2026, 11),
                                               (2031, 2026, 10), (2031, 2024, 9.25)])
def test_the_hotel_tax_rate(year, as_of, rate):
    """Act 96 raised the rate under the temporary point as well, so 2031 goes to 10%, not back to 9.25%."""
    assert CORPUS.at(year, as_of)["transient_accommodations.rate"] == rate


@pytest.mark.parametrize("year, cents, dollars", [(2022, 16, 5.5), (2025, 16, 7), (2026, 18, 7.5), (2027, 18, 8), (2033, 18, 8)])
def test_the_cigarette_tax_and_the_rental_surcharge(year, cents, dollars):
    law = CORPUS.at(year)
    assert (law["tobacco.cigarette_tax_cents"], law["rental_vehicle.surcharge_dollars_per_day"]) == (cents, dollars)


def test_a_yearly_step_must_reach_its_value():
    rid = "rental_vehicle.surcharge_dollars_per_day"
    assert any("7 is not 5 plus 0.5 a year" in p for p in _broken(rid, 2026, value=7))
    assert any("0.75 is not in the quoted text" in p for p in _broken(
        rid, 2022, value=5.75, steps={"base": 5, "step": 0.75, "first": 2022}))


def test_the_check_sees_the_old_excise_rates(monkeypatch):
    """What it found: 16 cents a cigarette and $7 a day, both after the law had moved on."""
    from state_revenue import excise

    monkeypatch.setitem(excise.SCHEDULES, "cigarettes", excise.SCHEDULES["cigarettes"][:1])
    monkeypatch.setitem(excise.SCHEDULES, "rental_vehicle", excise.SCHEDULES["rental_vehicle"][:4])
    assert {(c.id, c.law, c.model) for c in model_check.compare([2027]) if not c.ok} == {
        ("tobacco.cigarette_tax_cents", 18.0, 16.0), ("rental_vehicle.surcharge_dollars_per_day", 8.0, 7.0)}


def test_the_county_surcharge_ends_with_2030():
    rid = "general_excise.county_surcharge.highest_rate"
    assert CORPUS.at(2030)[rid] == 0.5 and rid not in CORPUS.at(2031)


def test_the_check_sees_the_wrong_state_rates(monkeypatch):
    """The two it found: 9.25% on hotels after 2030, and a county surcharge with no end."""
    import datetime as dt

    from state_revenue import excise, general_excise

    steps = excise.SCHEDULES["transient_accommodations"]
    monkeypatch.setitem(excise.SCHEDULES, "transient_accommodations", (*steps[:-1], (steps[-1][0], 0.0925)))
    monkeypatch.setattr(general_excise, "COUNTY_RATE_ENDS", dt.date.max)
    assert {(c.id, c.law, c.model) for c in model_check.compare([2030, 2031]) if not c.ok} == {
        ("transient_accommodations.rate", 10.0, 9.25), ("general_excise.county_surcharge.highest_rate", None, 0.5)}


def test_lookups_outside_the_corpus_are_refused():
    for args in ((2017,), (2027, 2027), (2027, 2010)):
        with pytest.raises(LawError):
            CORPUS.at(*args)
    with pytest.raises(LawError, match="no provision"):
        CORPUS.at(2027)["income_tax.wealth"]


# --- the command line --------------------------------------------------------

def test_cli(capsys):
    assert main(["show", "2028", "eitc.percent"]) == 0
    assert capsys.readouterr().out.startswith("credits.eitc.percent: 20\n    HRS §235-55.75(a)")
    assert main(["diff", "2027", "2028"]) == 0
    out = capsys.readouterr().out
    assert "credits.eitc.percent" in out and "personal_exemption" not in out
    assert main(["show", "2027", "brackets"]) == 0
    assert "1,000,000: 13" in capsys.readouterr().out
    assert main(["show", "1999"]) == 2
    assert main(["check"]) == 0
    assert "0 differ" in capsys.readouterr().out


def test_cli_bill(tmp_path, capsys):
    plan = tmp_path / "x.spec.yaml"
    plan.write_text("name: x\nfirst_year: 2027\ncredits:\n  eitc_percent: 40\n")
    assert main(["bill", str(plan)]) == 0
    out = capsys.readouterr().out
    assert "TY2028-2031: 20% -> 40%" in out and "L 2017, c 107" in out and "TY2027" not in out
    plan.write_text("name: x\nfirst_year: 2027\n")
    assert main(["bill", str(plan)]) == 0
    assert capsys.readouterr().out == "no change to the law\n"
    plan.write_text("name: x\nfirst_year: 1999\n")
    assert main(["bill", str(plan)]) == 2
