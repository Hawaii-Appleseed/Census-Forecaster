"""Who gains from a plan's credits, by household fifth: the split in the score, and its words in the note, the
report and the public page. Offline: a canned split, fake scorers."""
from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import fn_canned as c
import pytest
from tax_modeler.simulator.credits import credit_changes
from test_fiscal_notes_public import STRESS, bundle, made_plan, page_of, reads_well, report

from fiscal_notes import public
from fiscal_notes import report as rp
from fiscal_notes import report_parts as parts
from fiscal_notes.note import FIFTHS_UNAVAILABLE, render_note
from fiscal_notes.score import build_result, credits_by_fifth, score_spec_file

YEARS = (2027, 2028, 2029)
GROUPS = ["Lowest 20%", "Second 20%", "Middle 20%", "Fourth 20%", "Top 20%"]
SHARES = [0.35, 0.25, 0.18, 0.12, 0.10]
PER_POINT, ACT163, PRIOR = 2.0, 60.0, 20.0          # $M a year, all households


def table(years=YEARS):
    return {"years": list(years),
            "current_law": {"eitc_percent": {str(y): 40.0 if y <= 2027 else 20.0 for y in years},
                            "food_excise": {str(y): "act163" if y <= 2027 else "pre_act163" for y in years}},
            "eitc_per_point_$M": {str(y): PER_POINT for y in years},
            "food_excise_$M": {"act163": {str(y): ACT163 for y in years},
                               "pre_act163": {str(y): PRIOR for y in years}}}


def write_split(folder, years=YEARS, scale=1.0, shares=SHARES):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "credit_by_fifth.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tax_year", "group", "households", "income_lo", "income_hi", "eitc_expanded_$M",
                    "eitc_reverted_$M", "food_expanded_$M", "food_reverted_$M"])
        for y in years:
            for i, (g, s) in enumerate(zip(GROUPS, shares, strict=True)):
                w.writerow([y, g, 100_000.0, i * 40_000.0, i * 40_000.0 + 39_999.0,
                            PER_POINT * 40 * s * scale, PER_POINT * 20 * s, ACT163 * s, PRIOR * s])
    return folder


def spec(eitc=40.0, food="act163", first_year=2027):
    return SimpleNamespace(eitc_percent=eitc, food_excise=food, first_year=first_year, changes_credits=True)


def test_the_year_is_the_first_the_credits_change_and_the_fifths_add_to_the_total(tmp_path):
    split = credits_by_fifth(spec(), table(), write_split(tmp_path))
    assert split["year"] == 2028 and split["positive_means"] == "households gain"    # 2027 is current law
    total = credit_changes(40.0, "act163", 2027, table())[1]                        # revenue: negative
    for key in ("eitc_$M", "food_excise_$M", "total_$M"):
        assert sum(r[key] for r in split["rows"]) == pytest.approx(-total[key]) and -total[key] > 0
    low = split["rows"][0]
    assert low["total_$M"] == pytest.approx(0.35 * 80.0)
    assert low["average"] == pytest.approx(low["total_$M"] * 1e6 / 100_000)
    assert credits_by_fifth(spec(first_year=2029), table(), tmp_path)["year"] == 2029


def test_a_smaller_credit_is_negative_and_a_mix_keeps_each_sign(tmp_path):
    write_split(tmp_path)
    smaller = credits_by_fifth(spec(eitc=10.0, food=None), table(), tmp_path)
    assert smaller["year"] == 2027
    assert smaller["rows"][0]["total_$M"] == pytest.approx(-30 * PER_POINT * 0.35)
    mixed = credits_by_fifth(spec(eitc=10.0, food="act163"), table(), tmp_path)
    assert mixed["year"] == 2027 and mixed["rows"][0]["food_excise_$M"] == 0.0
    later = credits_by_fifth(spec(eitc=10.0, food="act163", first_year=2028), table(), tmp_path)
    assert later["rows"][0]["eitc_$M"] < 0 < later["rows"][0]["food_excise_$M"]


def test_no_split_without_a_matching_run(tmp_path):
    assert credits_by_fifth(spec(), table(), tmp_path) is None                              # no file
    assert credits_by_fifth(spec(), table(), write_split(tmp_path, scale=1.001)) is None    # another run
    assert credits_by_fifth(spec(), table(), write_split(tmp_path, years=(2027, 2028))) is None
    (tmp_path / "credit_by_fifth.csv").write_text("tax_year,group\n2028,x\n")
    assert credits_by_fifth(spec(), table(), tmp_path) is None
    write_split(tmp_path)
    assert credits_by_fifth(spec(eitc=None, food=None), table(), tmp_path) is None          # nothing changes


def test_score_spec_file_adds_the_split(tmp_path, monkeypatch):
    from tax_modeler.simulator import population, score

    monkeypatch.setenv("CF_RUNS_DIR", str(tmp_path / "runs"))
    pop = tmp_path / "pop"
    pop.mkdir()
    (pop / "population.npz").write_bytes(b"")
    (pop / "credits.json").write_text(json.dumps(table(c.YEARS)))
    path = tmp_path / "s.spec.yaml"
    path.write_text("name: s_2027\nfirst_year: 2027\ncredits:\n  eitc_percent: 40\n  food_excise: act163\n")
    monkeypatch.setattr(population.Population, "load", lambda d: SimpleNamespace(years=c.YEARS, meta={}))
    credits = [(0.0, 0.0)] + [(-40.0, -40.0)] * 4
    monkeypatch.setattr(score, "score_spec", lambda *a, **k: c.make_res(credits=credits))
    got = score_spec_file(path, population_dir=pop)
    assert got["credits"]["by_fifth"] is None and set(got["five_year"]["credits"]) == {"eitc", "food_excise", "total"}
    write_split(tmp_path / "runs" / "working_family_credits", years=c.YEARS)
    assert score_spec_file(path, population_dir=pop)["credits"]["by_fifth"]["year"] == 2028


# --------------------------------------------------------------------------- the note and the report


def scored(split):
    """A credits-only score, with ``split`` (``...``: the field is absent)."""
    s = build_result(c._spec({"first_year": 2027, "credits": {"eitc_percent": 40}}),
                     c.make_res(mid=(0.0,) * 5, credits=[(0.0, 0.0)] + [(-40.0, 0.0)] * 4), c.YEARS, 2027,
                     c.PROVENANCE)
    if split is not ...:
        s["credits"]["by_fifth"] = split
    return s


def split_of(*totals):
    return {"year": 2028, "positive_means": "households gain",
            "rows": [{"group": g, "households": 100_000.0, "income_lo": i * 40_000.0,
                      "income_hi": i * 40_000.0 + 39_999.0, "eitc_$M": v, "food_excise_$M": 0.0, "total_$M": v,
                      "average": v * 10.0} for i, (g, v) in enumerate(zip(GROUPS, totals, strict=True))]}


def both(score):
    note = render_note(c.hb2306_translation(), score)
    page = rp.render_report(c.hb2306_translation(), score, goal=None, stress=None, link="https://x.example")
    return note, page


@pytest.mark.parametrize("totals, title, lead", [
    ((35, 25, 18, 12, 10), "Who would gain from the credits",
     "would get 35% of the added credit dollars in tax year 2028, about $350 a household on average"),
    ((-35, -25, -18, -12, -10), "Who would lose from the credits",
     "would bear 35% of the lost credit dollars in tax year 2028, about $350 less a household on average"),
    ((8, 2, -1, -4, -6), "The credits by household income",
     "would gain $8.0 million from the credits, about $80 a household on average. Some fifths would gain")])
def test_words_for_larger_smaller_and_mixed(totals, title, lead):
    note, page = both(scored(split_of(*totals)))
    for text in (note, page):
        assert title in text and lead in text
        assert "income classes of tax filers" in text and "Not everyone who qualifies" in text and "several tax filers" in " ".join(text.split())
        assert "Up to $39,999" in text and "$160,000 and up" in text
    assert "The credits by household income are shown below" in page


def test_a_missing_split_is_said_and_an_old_score_is_as_before():
    note, page = both(scored(None))
    assert FIFTHS_UNAVAILABLE in note and "not available for this estimate" in page
    assert "shown below" not in page
    old_note, old_page = both(scored(...))
    for text in (old_note, old_page):
        assert "household income" not in text and "household fifth" not in text
    assert "tables cover income tax alone.</p>" in old_page


# --------------------------------------------------------------------------- what is public, and the page


def with_split(tmp_path, monkeypatch, split):
    """The plan of a report whose score carries ``split``."""
    monkeypatch.setattr(parts, "stress_cases", lambda solved: STRESS)
    got = bundle(report(tmp_path))
    got.score["credits"] = {"total": dict.fromkeys(map(str, got.score["years"]), -40.0),
                            "eitc": {}, "food_excise": {}, "by_fifth": split}
    return public.plan_data(got, public.load_settings(got.run_path), approved_on="2026-12-22")


def test_the_allowlist_names_each_field(tmp_path, monkeypatch):
    split = split_of(35, 25, 18, 12, 10)
    split["extra"] = split["rows"][0]["extra"] = "ZZLEAKZZ"
    plan = with_split(tmp_path, monkeypatch, split)
    files = public.public_files(plan)
    assert not any("ZZLEAKZZ" in t for t in files.values())
    assert set(plan["credits_by_fifth"]) == {"year", "rows"}
    assert set(plan["credits_by_fifth"]["rows"][0]) == {
        "group", "households", "income_lo", "income_hi", "eitc_gain_$M", "food_excise_gain_$M",
        "total_gain_$M", "average_gain"}
    rows = list(csv.DictReader(files["credits_by_fifth.csv"].splitlines()))
    assert len(rows) == 5 and rows[0]["total_gain_millions"] == "35" and rows[0]["tax_year"] == "2028"


def test_a_plan_from_an_old_score_has_neither_field_nor_file(tmp_path, monkeypatch):
    plan = made_plan(tmp_path, monkeypatch)
    assert "credits_by_fifth" not in plan and "credits_by_fifth.csv" not in public.public_files(plan)
    text, _ = page_of(tmp_path, plan)
    assert "credits_by_fifth" not in text and "Household fifth" not in text


@pytest.mark.parametrize("totals, heading, words", [
    ((35, 25, 18, 12, 10), "Who Would Gain From the Credits", "would get 35 percent of the added credit dollars"),
    ((-35, -25, -18, -12, -10), "Who Would Lose From the Credits", "would bear 35 percent of the lost credit"),
    ((8, 2, -1, -4, -6), "The Credits by Household Income", "would gain $8.0 million in 2028, about $80")])
def test_the_public_page(tmp_path, monkeypatch, totals, heading, words):
    plan = with_split(tmp_path, monkeypatch, split_of(*totals))
    for row in plan["distribution"]["rows"]:
        row.update({"total_bracket_$M": 9.0, "pct_pay_less": 0.0, "pct_pay_more": 30.0})
    plan["credits"] = [{"year": y, "income_tax": 58.0, "credits": -40.0} for y in plan["years"]]
    text, _ = page_of(tmp_path, plan)
    reads_well(text)
    for said in (heading, words, "THE LOWEST FIFTH", "cannot be added row by row", "several tax filers", "Not everyone who qualifies",
                 "Figure 3.", "Table 5.", "$160,000 and up", "credits_by_fifth.csv",
                 "the next section shows them"):
        assert said in text, said
    assert "families who gain or lose from them, are not" not in text
    assert text.index('id="who-pays"') < text.index('id="credits-by-income"')


def test_the_public_page_of_a_credits_only_plan_and_of_a_missing_split(tmp_path, monkeypatch):
    plan = with_split(tmp_path, monkeypatch, split_of(35, 25, 18, 12, 10))
    for row in plan["distribution"]["rows"]:
        row.update({"total_bracket_$M": 0.0, "pct_pay_less": 0.0, "pct_pay_more": 0.0})
    text, _ = page_of(tmp_path, plan)
    reads_well(text)
    assert "The next section shows the credits by household income" in text and "Figure 2." in text
    assert "cannot be added row by row" not in text
    text, _ = page_of(tmp_path, {**plan, "credits_by_fifth": None})
    assert "split of the credits by household income is not available" in text
    assert "next section shows" not in text and "credits_by_fifth.csv" not in text
