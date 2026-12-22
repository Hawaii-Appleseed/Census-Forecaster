"""The model's copy of current law: written from the records, and what the model uses."""
from __future__ import annotations

import json

import pytest
from tax_modeler import current_law
from tax_modeler.errors import ConfigError

from tax_law import export, load, model_check
from tax_law.cli import main


def test_the_file_is_what_the_records_say():
    assert export.is_current(), "run `python -m tax_law export`"


@pytest.mark.parametrize("year", model_check.YEARS)
def test_every_scored_value_reads_back(year):
    law = load().at(year)
    for rid, r in law.records.items():
        if r.model == "scored" and rid.startswith(export.EXPORTED):
            assert model_check._plain(_thaw(current_law.value(rid, year))) == model_check._plain(r.value), (rid, year)


def _thaw(v):
    if isinstance(v, tuple):
        return [_thaw(x) for x in v]
    return {k: _thaw(x) for k, x in v.items()} if hasattr(v, "items") else v


def test_years_outside_the_records_and_no_year():
    eitc = "credits.eitc.percent"
    assert [current_law.value(eitc, y) for y in (2010, 2022, 2023, 2027, 2028, 2060, None)] == [20, 20, 40, 40, 20, 20, 40]
    assert current_law.years_of(eitc, 2025) == (2023, 2027) and current_law.years_of(eitc, 2040) == (2028, None)


def test_the_law_cannot_be_changed_by_a_caller():
    with pytest.raises(TypeError):
        current_law.value("income_tax.brackets")["single"] = ()
    with pytest.raises(ConfigError, match="no current law"):
        current_law.value("income_tax.wealth")


def test_percentages_are_the_decimals_a_person_writes():
    assert [current_law.as_fraction(p) for p in (7.25, 7.2, 1.4, 40, 11)] == [0.0725, 0.072, 0.014, 0.4, 0.11]


def test_check_reports_a_file_that_was_edited(tmp_path, monkeypatch, capsys):
    edited = tmp_path / "current_law.json"
    edited.write_text(export.text().replace("1144", "1200"))
    monkeypatch.setattr(export, "PATH", edited)
    monkeypatch.setattr(model_check, "compare", lambda: [])
    assert main(["check"]) == 1
    assert "tax_law export" in capsys.readouterr().out
    assert main(["export"]) == 0
    assert main(["check"]) == 0


def test_only_the_income_tax_is_exported():
    """The state tax rates stay out of the file, so a change to them does not rebuild the income tax model's results."""
    assert all(rid.startswith(export.EXPORTED) for rid in json.loads(export.text())["provisions"])
