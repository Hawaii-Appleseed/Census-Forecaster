"""``calculate_hawaii_tax`` applies current law's brackets in every tax year.

The other checks here compared ``TaxCalculator``'s tables and the deductions with the records, never the brackets
``projection.hawaii_tax_real`` applies, so it kept Act 46's TY2027 schedule after Act 24 replaced it. This compares what
the calculator charges a filer, so no table it reads can drift from the records unseen.
"""
from __future__ import annotations

import pandas as pd
import pytest
from tax_modeler.config.tax_system_config import TaxCalculator, TaxSystemRegistry
from tax_modeler.liability.hawaii import NO_ITEMIZING, calculate_hawaii_tax_for_units
from tax_modeler.projection import hawaii_tax_real

from tax_law import load, model_check

CORPUS = load()
STATUSES = {"single": "single", "married_filing_separately": "single",
            "married_filing_jointly": "married_filing_jointly", "head_of_household": "head_of_household"}


def _by_the_record(taxable: float, schedule) -> float:
    """Tax on ``taxable`` under a record's ``[[floor, percent], ...]``."""
    ceilings = [floor for floor, _ in schedule[1:]] + [float("inf")]
    return sum(max(min(taxable, top) - floor, 0.0) * rate / 100
               for (floor, rate), top in zip(schedule, ceilings, strict=True))


@pytest.mark.parametrize("year", model_check.YEARS)
def test_the_calculator_charges_the_law_of_the_year(year):
    law = CORPUS.at(year)
    rows, expected = [], []
    for status, law_status in STATUSES.items():
        schedule = law["income_tax.brackets"][law_status]
        deduction = law["income_tax.standard_deduction"][law_status]
        exemptions = (2 if status == "married_filing_jointly" else 1) * law["income_tax.personal_exemption"]
        for floor, _ in schedule:
            for taxable in (floor - 100, floor + 100, floor + 2_000):
                if taxable <= 0:
                    continue
                rows.append({"filing_status": status, "num_dependents": 0, "income": taxable + deduction + exemptions})
                expected.append(_by_the_record(taxable, schedule))
    got = calculate_hawaii_tax_for_units(pd.DataFrame(rows), tax_year=year,
                                         deduction_params=NO_ITEMIZING)["hi_tax_before_credits"].to_numpy()
    # the statute states each bracket's base amount in whole dollars
    assert got == pytest.approx(expected, abs=0.51)


@pytest.mark.parametrize(("year", "scenario", "bracket_year"), [
    (2025, "", 2025), (2027, "sb3125_cd2", 2027), (2029, "sb3125_cd2", 2029)])
def test_base_amounts_are_the_bill_tables(year, scenario, bracket_year):
    """The whole-dollar base amounts equal those of the CSV rows typed from the acts' tables."""
    calc = TaxCalculator()
    for status in hawaii_tax_real.ALL_FILING_STATUSES:
        table = calc.get_brackets(bracket_year, status, scenario=scenario or None)
        schedule = hawaii_tax_real._load_brackets()[(bracket_year, status)]
        assert [row[3] for row in schedule] == list(table["base_tax"])
        assert [row[0] for row in schedule] == list(table["income_min"])


def test_act_46_remains_the_named_baseline():
    """Act 24 is scored against Act 46, which must stay what ``get_act46_system`` gives."""
    calc = TaxCalculator()
    act46 = calc.brackets_for(TaxSystemRegistry.get_act46_system(2027), "Single_Married_Separate")
    assert list(act46["rate"])[:3] == [1.4, 3.2, 5.5]
    assert [r * 100 for _, _, r, _, _ in hawaii_tax_real._load_brackets()[(2027, "Single_Married_Separate")][:3]] == (
        pytest.approx([1.4, 2.5, 5.0]))


def test_the_model_check_sees_a_stale_bracket_in_the_calculator(monkeypatch):
    stale = dict(hawaii_tax_real._load_brackets())
    for key in [k for k in stale if k[0] == 2027]:
        lo, hi, _rate, base_tax, base_income = stale[key][1]
        stale[key] = [stale[key][0], (lo, hi, 0.032, base_tax, base_income), *stale[key][2:]]
    monkeypatch.setattr(hawaii_tax_real, "_load_brackets", lambda: stale)
    wrong = [c for c in model_check.compare([2027]) if not c.ok]
    assert [(c.where, c.id) for c in wrong] == [("hawaii_tax_real", "income_tax.brackets")]
