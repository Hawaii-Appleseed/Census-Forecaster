"""A bill laid over the law, on the recorded translations of real bills."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fiscal_notes import law as fiscal_law
from fiscal_notes.translator import prompt_rules
from tax_law import LawError, load, model_check, overlay, words

FIXTURES = Path(__file__).resolve().parents[1] / "fiscal_notes"
CORPUS = load()
YEARS = range(2027, 2032)


def answer(case: str) -> dict:
    return json.loads((FIXTURES / "responses" / f"{case}.json").read_text())


def plan(case: str) -> dict | None:
    spec = answer(case)["spec"]
    return spec and {"name": "x", **spec}


PLANS = {p.stem: plan(p.stem) for p in sorted((FIXTURES / "responses").glob("*.json")) if plan(p.stem)}


def one(**settings) -> list[overlay.Change]:
    return overlay.lay({"name": "x", "first_year": 2027, **settings})


# --- against bills and against the model -----------------------------------------------------------

def test_act_24_over_the_law_before_it_is_current_law():
    """SB 3125 CD2 became Act 24. Act 35 of the same session changed the other two provisions."""
    for year in YEARS:
        proposed = overlay.propose(plan("2026_SB3125_CD2"), CORPUS.at(year, as_of=2025))
        changed = {rid for rid, _, _ in CORPUS.changes(proposed, CORPUS.at(year))}
        assert {rid for rid in changed if not rid.startswith("general_excise.")} == {
            "conformity.internal_revenue_code_as_of"}


def test_act_24_over_current_law_changes_nothing():
    assert overlay.lay(plan("2026_SB3125_CD2")) == []
    assert {c.id for c in overlay.lay(plan("2026_SB3125_CD2"), as_of=2025)} == {"income_tax.brackets"}


def test_hb2306_changes_what_its_translation_says():
    said = {overlay.provision_of(k) for p in answer("2026_HB2306_HD1")["provisions"] for k in p["spec_keys"]}
    laid = overlay.lay(plan("2026_HB2306_HD1"))
    assert {c.id for c in laid} == said == {"income_tax.brackets", "credits.eitc.percent", "credits.food_excise.table"}
    assert {(c.first_year, c.last_year) for c in laid if c.id.startswith("credits.")} == {(2028, 2031)}


@pytest.mark.parametrize("case", PLANS)
def test_the_proposed_law_is_what_the_model_scores(case):
    from tax_modeler.config.tax_system_config import TaxCalculator
    from tax_modeler.reform.income_tax_spec import IncomeTaxSpec

    spec, calc = IncomeTaxSpec.from_dict(PLANS[case]), TaxCalculator()
    for year in YEARS:
        scored = model_check._plain(model_check._system(spec.system_for(year), calc))
        if scored["income_tax.capital_gains.alternative_rate"] is None:
            scored["income_tax.capital_gains.alternative_rate"] = overlay.ORDINARY
        proposed = overlay.propose(PLANS[case], CORPUS.at(year))
        assert {rid: model_check._plain(proposed[rid]) for rid in scored} == scored


def test_every_plan_setting_has_a_provision():
    from tax_modeler.reform import income_tax_spec as s

    keys = {f"income_tax.{k}" for k in s._INCOME_TAX_KEYS} | {f"credits.{k}" for k in s._CREDITS_KEYS}
    assert set(overlay.SPEC_IDS) == keys
    assert set(words.LABELS) == {r.id for r in CORPUS.records} >= set(overlay.SPEC_IDS.values())


# --- years ----------------------------------------------------------------------------------------

def test_a_flat_deduction_against_one_that_rises():
    """$20,000 joint equals the law in 2030 and is below it in 2031."""
    laid = one(income_tax={"standard_deduction": {"single": 10000, "head_of_household": 15000,
                                                  "married_filing_jointly": 20000}})
    assert [(c.first_year, c.last_year) for c in laid] == [(2027, 2027), (2028, 2029), (2031, 2031)]


def test_nothing_changes_before_the_first_year():
    assert [(c.first_year, c.last_year) for c in overlay.lay(
        {"name": "x", "first_year": 2029, "income_tax": {"personal_exemption": 2000}})] == [(2029, 2031)]


def test_the_food_excise_tables():
    assert [(c.first_year, c.last_year) for c in one(credits={"food_excise": "act163"})] == [(2028, 2031)]
    assert [(c.first_year, c.last_year) for c in one(credits={"food_excise": "pre_act163"})] == [(2027, 2027)]


def test_like_changes_across_a_step_in_the_law_are_one_line():
    law = [CORPUS.at(y)["income_tax.brackets"] for y in (2027, 2029)]
    assert law[0] != law[1]
    raised = [{s: [*rows[:-1], [rows[-1][0], 14]] for s, rows in b.items()} for b in law]
    laid = one(income_tax={"bracket_vintages": [{"from": y, "brackets": b}
                                                for y, b in zip((2027, 2029), raised, strict=True)]})
    assert len(laid) == 2
    [(_, _, lines)] = overlay.described(laid)
    assert lines == ["TY2027-2031, single: over $500,000 13% -> 14%",
                     "TY2027-2031, head of household: over $750,000 13% -> 14%",
                     "TY2027-2031, joint: over $1,000,000 13% -> 14%"]


def test_rate_changes_between_different_brackets():
    old, new = [[0, 1], [100, 2], [200, 3]], [[0, 1], [50, 2], [200, 3], [300, 4]]
    assert words.rate_changes(old, new) == [(50, 100, 1, 2), (300, None, 3, 4)]
    assert words.rate_changes([[0, 1]], [[0, 2], [100, 2]]) == [(0, None, 1, 2)]


# --- what the words of a bill touch ---------------------------------------------------------------

@pytest.mark.parametrize("text, ids", [
    ('Section 235-51, Hawaii Revised Statutes, is amended by amending subsections (a), (b), and (c) to read: "x 235-54 x"',
     {"income_tax.brackets"}),
    ('Section 235-51, Hawaii Revised Statutes, is amended by amending subsection (f) to read: "x"',
     {"income_tax.capital_gains.alternative_rate"}),
    ('Act 163 is amended to read: "sections 235-55.6(c) and 235-55.85(b)"',
     {"credits.care.expense_limits", "credits.food_excise.table"}),
    ("section 235-55.7", {"credits.renters", "credits.renters.multiple_at_65",
                          "credits.qualified_exemption.months_in_state_over"}),
    ("Section 235-110.9 is repealed. Section 235-5 is not 235-51.5.", set()),
])
def test_touched(text, ids):
    assert overlay.touched(text) == ids


def test_unscored_law_of_hb2306():
    a, text = answer("2026_HB2306_HD1"), (FIXTURES / "bills" / "2026_HB2306_HD1.txt").read_text()
    ids = fiscal_law.unscored(a["provisions"], text, a["spec"])
    assert {"credits.care.expense_limits", "credits.care.percent_of_expenses"} <= set(ids)
    assert not {"income_tax.brackets", "credits.eitc.percent", "credits.food_excise.table"} & set(ids)
    lines = fiscal_law.standing(ids)
    assert any("TY2028-2031: $2,400" in ln for ln in lines) and any("TY2027: $10,000" in ln for ln in lines)


def test_standing_refuses_an_unknown_provision():
    with pytest.raises(LawError):
        overlay.standing(["income_tax.wealth"])


# --- the prompt -----------------------------------------------------------------------------------

def test_the_prompt_states_current_law_from_the_records():
    rules = prompt_rules()
    assert "{{" not in rules
    assert "(EITC at 40% of federal, the larger food/excise table) end after tax year 2027; the EITC then reverts to 20%" in rules


def test_the_state_tax_prompt_states_current_law_from_the_records():
    from fiscal_notes.state_taxes import build_prompt

    rules = build_prompt("SECTION 1.")
    assert "{{" not in rules
    for said in ("in cents (current law in 2027: 18)", "(current law in 2027: 1.05)", "per day (current law in 2027: 8)"):
        assert said in rules


def test_the_edit_checks_know_current_law():
    from fiscal_notes import edits

    assert edits._current_values({"op": "eitc_percent", "percent": 30}) == {("percent", 20.0), ("percent", 40.0)}
    assert edits._current_values({"op": "capital_gains_rate", "rate": 9}) == {("percent", 7.25)}
    assert edits._current_values({"op": "personal_exemption", "amount": 2000}) == {("dollar", 1144.0)}
    assert ("dollar", 24000.0) in edits._current_values({"op": "standard_deduction"})


def test_sections_of_other_taxes_are_read_only_when_asked():
    text = 'Section 237D-2, Hawaii Revised Statutes, is amended by amending subsection (e) to read: "(e) section 235-51"'
    assert overlay.touched(text) == set()
    assert overlay.touched(text, overlay.STATE_TAXES) == {"transient_accommodations.rate"}
