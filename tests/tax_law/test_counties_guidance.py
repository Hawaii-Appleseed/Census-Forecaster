"""County property tax and the tax department's guidance: the texts, the figures, and what an answer must not do."""
from __future__ import annotations

import re

import pytest

from tax_law import LawError, find, gather, guidance, lookup, property
from tax_law.cli import main

# --- county property tax -----------------------------------------------------------

def test_every_county_figure_is_in_its_text():
    assert property.problems() == []


def test_all_four_chapters_are_held():
    held = [property.county_of(n) for n in property.sections()]
    assert {c: held.count(c) for c in property.COUNTIES} == {"honolulu": 130, "maui": 158, "kauai": 113, "hawaii": 120}
    assert all(s.text for s in property.sections().values() if s.status == "in force")


@pytest.mark.parametrize("year", property.rate_years())
def test_no_row_of_the_rate_report_is_lost(year):
    text = (property.FOLDER / f"rates_{year}.txt").read_text(encoding="utf-8")
    assert f"JULY 1, {year} TO JUNE 30, {year + 1}" in text
    rows = re.findall(r"(?:\d+\.\d\d|\s-)$", text, re.M)
    assert len(property.rates(year)) == len(rows) and {r.county for r in property.rates(year)} == set(property.COUNTIES)


def test_rates_read_by_eye_from_the_reports():
    def rate(year, county, label):
        return next(r.dollars for r in property.rates(year) if r.county == county and r.label.startswith(label))

    assert rate(2026, "honolulu", "Residential A Tier 2") == 11.40
    assert rate(2026, "maui", "Owner-Occupied Tier 3") == 5.00 and rate(2025, "maui", "Owner-Occupied Tier 3") == 5.75
    assert rate(2026, "kauai", "Vacation Rental Tier 3") == 12.20
    assert rate(2026, "hawaii", "Residential Tier 3") == 17.00
    assert rate(2026, "honolulu", "Public Service") is None


def test_maui_rates_match_the_countys_own_ordinance():
    said = property.source_text("county/maui_ordinance_6018.txt")
    for r in property.rates(2026):
        if r.county == "maui" and r.label.startswith(("Owner-Occupied", "NonOwner", "TVR", "Hotel", "Time Share", "Apartment")):
            assert re.search(rf"\b{r.dollars:.2f}\b", said), r


def test_rates_are_never_carried_into_a_year_they_were_not_set_for():
    out = property.answer("Maui property tax rates", 2027)
    assert "rates for tax year 2027: NOT HELD" in out and "Do not carry these forward" in out
    assert "NOT HELD" not in property.answer("Maui property tax rates", 2026)
    assert "not held before tax year 2024" in property.answer("Maui property tax rates", 2020)
    with pytest.raises(LawError):
        property.rates(2027)


def test_a_later_exemption_is_not_given_for_this_year():
    now = property.answer("Honolulu home exemption", 2026)
    assert "Home exemption: $120,000" in now and "FROM tax year 2027: $140,000" in now
    assert "$120,000" not in property.answer("Honolulu home exemption", 2027)


def test_a_question_names_its_county_or_gets_all_four():
    assert property.asked("property tax on O\u02bbahu") == ["honolulu"]
    assert property.asked("Hawai\u02bbi County property tax") == ["hawaii"]
    assert property.asked("property tax in Hawaii") == list(property.COUNTIES)
    assert property.asked("MCC 3.48.450") == ["maui"]


@pytest.mark.parametrize("ask", ["conveyance tax rate on a $2 million home", "renters credit", "is GET charged on rent for real property", "EITC"])
def test_state_questions_get_no_property_tax_answer(ask):
    assert property.answer(ask, 2026) == ""


# --- guidance ------------------------------------------------------------------------

def test_the_guidance_is_whole():
    kinds = [d.kind for d in guidance.documents().values()]
    assert {k: kinds.count(k) for k in guidance.KINDS} == {"tir": 184, "announcement": 492, "letter": 76, "rule": 361}
    assert all(len(d.text) > 150 and d.url.startswith("http") for d in guidance.documents().values())


def test_a_replaced_release_says_so():
    assert "REPLACED, per the department: superseded by TIR 2026-05" in guidance.answer("TIR 2024-02")
    assert "REPLACED" not in guidance.answer("TIR 2026-05")


@pytest.mark.parametrize(("ask", "key"), [
    ("third party rent collector filing", "tir 2026-05"), ("solar credit 2026 change", "tir 2026-02"),
    ("film credit guidance", "tir 2026-03"), ("residency rules for income tax", "rule 18-235-1.02"), ("guidance on 237-24.3", "tir 2025-02")])
def test_the_right_document_is_found(ask, key):
    assert key in guidance.search(ask)


def test_words_no_document_uses_are_named():
    assert guidance.search("zebra") == [] and guidance.answer("zebra") == ""
    assert "No document held uses: bitcoin" in guidance.answer("are bitcoin gains taxable")


def test_a_section_lists_the_guidance_that_names_it():
    assert "TIR 2025-02" in lookup.text("237-24.3")
    assert "Tax department guidance" not in lookup.text("237-24.3", "food")


# --- the commands ----------------------------------------------------------------------

@pytest.mark.parametrize(("number", "words"), [
    (["8-10.3"], "ROH \u00a78-10.3"), (["MCC", "3.48.450"], "Maui"), (["5A-11.4"], "$220,000"), (["19-71"], "HCC \u00a719-71"),
    (["TIR", "2026-05"], "Third Party Rent Collectors"), (["18-237-13-03"], "as of December 31, 2025"), (["235-51"], "HRS \u00a7235-51")])
def test_text_reads_each_kind(number, words, capsys):
    assert main(["text", *number]) == 0
    assert words in capsys.readouterr().out


def test_what_is_now_held_is_no_longer_called_missing():
    out = lookup.answer("property tax guidance and federal law", 2026)
    assert "Federal law is not held here" in out and "which are not held here" not in out and "rules are not held here" not in out
    assert "which are not held here" in find.answer("property tax", 2026)               # the hub's copy still lacks it


# --- turning saved pages into texts ------------------------------------------------------

def test_a_contents_list_does_not_hide_the_section():
    raw = "@@ https://x/1\n\u00a7 5A-1.1\nDefinitions.\n\u00a7 5A-1.2\nDuties.\n\u00a7 5A-1.1\nDefinitions.\n(a) \nThe words.\n\u00a7 5A-1.2\nDuties.\nMore words here.\nBy using eCode360 you agree"
    assert [(n, h, t) for n, h, _, t in gather.kauai(raw)] == [("5A-1.1", "Definitions", "(a) The words."), ("5A-1.2", "Duties", "More words here.")]


def test_page_headings_leave_hawaii_countys_sections():
    raw = ("   Section 19-1.    Purpose.\n   Section 19-1.    Purpose.\n   The first line\n[page 2]\nREAL PROPERTY TAXES      \u00a7 19-1\n"
           "SUPP. 18 (7-2025)          19-50\n   and the second.\n")
    assert gather.hawaii(raw)[0][3] == "The first line\nand the second."
