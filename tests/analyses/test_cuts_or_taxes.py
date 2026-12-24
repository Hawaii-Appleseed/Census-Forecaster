"""``analyses/cuts_or_taxes.py``: each rule on hand-built frames, and the committed tables (CI has no survey files)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("cuts_or_taxes", REPO / "analyses" / "cuts_or_taxes.py")
ct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ct)

OUT = REPO / "reports" / "cuts_or_taxes"
SHARES = [*[f"share_{i}" for i in range(1, 6)], "share_outside"]


def _committed():
    return {n: pd.read_csv(OUT / f"{n}.csv") for n in ("table", "mixes", "checks", "budget", "facts")}


def test_budget_adds_up_to_the_tax_receipt():
    budget = pd.read_csv(ct.DATA / "general_fund_fy2027.csv")
    spending = json.loads((REPO / "site/data/tax-receipt/receipt.json").read_text())["spending"]
    inputs = yaml.safe_load((ct.DATA / "inputs.yaml").read_text())
    assert budget["amount"].sum() == spending["total"]
    assert inputs["budget"]["source_sha256"] == spending["source_sha256"]
    assert set(budget["treatment"]) == set(ct.BUDGET_LABELS)
    assert budget.groupby("treatment")["amount"].sum().sum() == budget["amount"].sum()


def test_fifths_and_the_two_rankings():
    # ten single people with incomes 10..100, then the check on equal fifths under both rankings
    income = np.arange(1, 11) * 10_000.0
    ones = np.ones(10)
    for ranking in ct.RANKINGS:
        g = ct.ranking_groups(income, ones, ones, ranking)
        assert np.bincount(g).tolist() == [2, 2, 2, 2, 2]
    # a family of nine on $36,500 among 100 single people on $1,000 to $100,000: second fifth of the households,
    # lowest fifth of the people once its income is divided by the square root of nine
    income = np.append(np.arange(1, 101) * 1_000.0, 36_500.0)
    persons = np.append(np.ones(100), 9.0)
    weight = np.ones(101)
    by_household = ct.ranking_groups(income, persons, weight, "households")
    by_person = ct.ranking_groups(income, persons, weight, "people")
    assert by_household[-1] == 1 and by_person[-1] == 0
    # each fifth holds a fifth of the households, or of the 109 people
    assert (np.bincount(by_household) / 101).tolist() == pytest.approx([0.2] * 5, abs=0.01)
    assert (np.bincount(by_person, weights=persons) / 109).tolist() == pytest.approx([0.2] * 5, abs=0.01)
    with pytest.raises(ValueError, match="unknown ranking"):
        ct.ranking_groups(income, persons, weight, "families")


def test_share_sums_to_one_and_keeps_people_outside_households():
    g = ct.person_groups(np.array([0, 1, -1, 1]), np.array([0, 4]))
    assert g.tolist() == [0, 4, ct.OUTSIDE, 4]
    s = ct.share(np.array([True, True, True, False]), np.array([1.0, 2.0, 1.0, 50.0]), g)
    assert s.tolist() == pytest.approx([0.25, 0, 0, 0, 0.5, 0.25])
    assert s.sum() == pytest.approx(1)


def _guideline_percent(persons, households=None):
    base = dict(RELSHIPP=20, PINCP=0.0, ADJINC=1_000_000, POVPIP=300.0, hix=0)
    homes = households or [dict(NPF=4.0, FINCP=35_880.0, ADJINC=1_000_000)]
    guideline = yaml.safe_load((ct.DATA / "inputs.yaml").read_text())["poverty_guideline"]
    return ct.guideline_percent(pd.DataFrame([{**base, **r} for r in persons]), pd.DataFrame(homes),
                                guideline).tolist()


def test_guideline_percent_of_a_family_of_four():
    # $17,310 for one person and $6,190 for each more: $35,880 for four
    assert _guideline_percent([dict(), dict(RELSHIPP=25, PINCP=np.nan)]) == pytest.approx([100, 100])


def test_the_guideline_is_the_models_own():
    from tax_modeler.benefits._fpl import hawaii_fpl

    g = yaml.safe_load((ct.DATA / "inputs.yaml").read_text())["poverty_guideline"]
    assert [g["first"], g["first"] + g["each_more"]] == [hawaii_fpl(g["year"], household_size=n) for n in (1, 2)]


def test_guideline_percent_counts_partners_and_roommates_alone():
    assert _guideline_percent([dict(RELSHIPP=34, PINCP=17_310.0), dict(RELSHIPP=22, PINCP=34_620.0)]) == \
        pytest.approx([100, 200])


def test_guideline_percent_of_a_person_living_alone_and_outside_households():
    homes = [dict(NPF=np.nan, FINCP=np.nan, ADJINC=1_000_000)]
    assert _guideline_percent([dict(PINCP=17_310.0), dict(PINCP=8_655.0, RELSHIPP=38, hix=-1)], homes) == \
        pytest.approx([100, 50])


def test_guideline_percent_applies_the_adjustment_and_keeps_missing():
    homes = [dict(NPF=4.0, FINCP=35_880.0, ADJINC=1_100_000)]
    out = _guideline_percent([dict(), dict(RELSHIPP=34, PINCP=17_310.0, ADJINC=1_200_000), dict(POVPIP=np.nan)],
                             homes)
    assert out[:2] == pytest.approx([110, 120]) and np.isnan(out[2])


def test_medicaid_state_dollars_by_group():
    inputs = yaml.safe_load((ct.DATA / "inputs.yaml").read_text())["medicaid"]
    child, disabled = 18.1 * (1 - 0.5839), 17.9 * (1 - 0.5839)
    adult, aged = 35.0 * (1 - 0.90) + 9.5 * (1 - 0.5839), 19.5 * (1 - 0.5839)
    total = child + disabled + adult + aged
    assert ct.medicaid_dollars(inputs) == pytest.approx(
        {"child": child / total, "disabled": disabled / total, "adult": adult / total, "aged": aged / total})


def _persons(rows):
    base = dict(SCH=1, SCHG=np.nan, DIS=2, HINS4=2, SSIP=0, AGEP=30, pct_of_guideline=900, RELSHIPP=25, TYPEHUGQ=1,
                w=1.0, g=0)
    df = pd.DataFrame([{**base, **r} for r in rows])
    return df, df["w"].to_numpy(float), df["g"].to_numpy(int)


def test_school_options():
    p, w, g = _persons([
        dict(SCH=2, SCHG=2, g=0), dict(SCH=2, SCHG=14, DIS=1, g=1), dict(SCH=2, SCHG=5, g=1, w=2),
        dict(SCH=3, SCHG=5, g=4),     # private
        dict(SCH=2, SCHG=1, g=4),     # preschool
        dict(SCH=2, SCHG=15, g=4),    # college
    ])
    s = ct.school_shares(p, w, g, 0.2)
    assert s["equal"].tolist() == pytest.approx([0.25, 0.75, 0, 0, 0, 0])
    assert s["special_education"].tolist() == pytest.approx([0.2, 0.8, 0, 0, 0, 0])


def test_uh_options():
    p, w, g = _persons([
        dict(SCH=2, SCHG=15, RELSHIPP=34, g=0),                   # roommate
        dict(SCH=2, SCHG=15, g=4),
        dict(SCH=2, SCHG=15, TYPEHUGQ=3, g=ct.OUTSIDE, w=2),      # dorm
        dict(SCH=2, SCHG=16, g=4),
        dict(SCH=3, SCHG=15, g=2),                                # private
    ])
    u = ct.uh_shares(p, w, g, undergraduates=30, graduates=10)
    assert u["uh_counts"].tolist() == pytest.approx([0.1875, 0, 0, 0, 0.4375, 0.375])
    assert u["survey_counts"].tolist() == pytest.approx([0.2, 0, 0, 0, 0.4, 0.4])
    assert u["not_dorms_or_roommates"].tolist() == pytest.approx([0, 0, 0, 0, 1, 0])


def test_medicaid_options():
    p, w, g = _persons([
        dict(HINS4=1, AGEP=5, g=0), dict(HINS4=1, AGEP=18, g=2),
        dict(HINS4=1, AGEP=40, DIS=1, g=1), dict(HINS4=1, AGEP=19, g=0),
        dict(HINS4=1, AGEP=65, g=0), dict(HINS4=1, AGEP=70, g=ct.OUTSIDE),
        dict(AGEP=5, pct_of_guideline=300, g=4),                  # qualifies, does not report
        dict(AGEP=30, pct_of_guideline=138, g=3),
        dict(AGEP=30, pct_of_guideline=139, g=4),                 # over the limit
        dict(AGEP=50, SSIP=100, pct_of_guideline=50, g=2),        # disabled by SSI
        dict(AGEP=80, pct_of_guideline=100, g=1),
        dict(AGEP=30, pct_of_guideline=np.nan, g=4),
    ])
    dollars = {"child": 0.4, "disabled": 0.3, "adult": 0.2, "aged": 0.1}
    limits = {"child": 313, "adult": 138, "disabled": 138, "aged": 100}
    m = ct.medicaid_shares(p, w, g, dollars, limits, found=0.5)
    like = np.array([0.45, 0.3, 0.2, 0, 0, 0.05])
    missed = np.array([0, 0.1, 0.3, 0.2, 0.4, 0])
    assert m["state_dollars", "like_reported"].tolist() == pytest.approx(like.tolist())
    assert m["state_dollars", "eligible"].tolist() == pytest.approx((0.5 * like + 0.5 * missed).tolist())
    heads = np.array([3, 1, 1, 0, 0, 1]) / 6
    assert m["per_member", "like_reported"].tolist() == pytest.approx(heads.tolist())
    assert m["per_member", "eligible"].tolist() == pytest.approx(
        (0.5 * heads + 0.5 * np.array([0, 1, 1, 1, 1, 0]) / 4).tolist())
    assert ct.aged_outside(p, w, g, dollars).tolist() == pytest.approx([0.4, 0.3, 0.2, 0, 0, 0.1])


def test_other_spending_follows_the_cbo_rule():
    # three people in households (two in the lowest fifth) and one outside; a loss counts as no income
    s = ct.other_shares(np.ones(4), np.array([0, 0, 4, ct.OUTSIDE]), income=np.array([-50.0, 100.0, 300.0]),
                        household_weight=np.array([1.0, 1.0, 1.0]), household_group=np.array([0, 0, 4]))
    assert s.tolist() == pytest.approx([0.25 + 0.125, 0, 0, 0, 0.125 + 0.375, 0.125])
    assert s.sum() == pytest.approx(1)


def test_cut_vector_weighs_by_budget_and_scope():
    dollars = {"schools": 3.0, "uh": 1.0, "medicaid": 1.0, "other": 5.0, "fixed": 100.0}
    unit = np.eye(6)
    parts = {"schools": unit[0], "uh": unit[1], "medicaid": unit[2], "other": unit[3]}
    assert ct.cut_vector(dollars, parts, "three").tolist() == pytest.approx([0.6, 0.2, 0.2, 0, 0, 0])
    assert ct.cut_vector(dollars, parts, "every_line").tolist() == pytest.approx([0.3, 0.1, 0.1, 0.5, 0, 0])


def test_extremes_move_the_lowest_share():
    v = np.array([0.2, 0.1, 0.2, 0.1, 0.3, 0.1])
    none = ct.spread_lowest(v, 0.0)
    assert none[0] == 0 and none[ct.OUTSIDE] == pytest.approx(0.1) and none.sum() == pytest.approx(1)
    assert (none[1:5] / v[1:5]).tolist() == pytest.approx([0.9 / 0.7] * 4)
    part = ct.spread_lowest(v, v[0] * 0.75)
    assert v[0] - part[0] == pytest.approx(0.2 * 0.25)
    assert part[ct.OUTSIDE] == pytest.approx(0.1) and part.sum() == pytest.approx(1)
    assert v[0] == 0.2     # the input is untouched


def _checks(students=100.0, low=48.0):
    return pd.DataFrame({"check": ["K-12 students", "low-income share of them"],
                         "survey": [students, low], "official": [100.0, 48.0]})


def _mixes(*multiples, extreme=""):
    return pd.DataFrame({"multiple": list(multiples), "extreme": [extreme] * len(multiples)})


def test_verdict_passes_and_fails_on_each_condition():
    assert ct.verdict(_mixes(2.0, 5.0), _checks(students=102.9, low=43.0)) == (True, [])
    for mixes, checks, word in ((_mixes(3.0, 1.999997), _checks(), "multiple"),
                                (_mixes(3.0), _checks(students=96.9), "K-12"),
                                (_mixes(3.0), _checks(low=53.1), "low-income")):
        passed, reasons = ct.verdict(mixes, checks)
        assert not passed and len(reasons) == 1 and word in reasons[0]


def test_an_extreme_under_the_line_does_not_fail_the_rule():
    mixes = pd.concat([_mixes(3.0), _mixes(1.0, extreme="all_three")])
    assert ct.verdict(mixes, _checks())[0]


def test_committed_shares_sum_to_one():
    t = _committed()["table"]
    assert len(t) == len(ct.RANKINGS) * len(ct.ITEMS)
    assert t[SHARES].sum(axis=1).tolist() == pytest.approx([1.0] * len(t), abs=1e-5)


def test_committed_summary_follows_from_the_committed_tables():
    tables = _committed()
    mixes = tables["mixes"]
    assert (mixes["extreme"].fillna("") == "").sum() == 192
    passed, _ = ct.verdict(mixes, tables["checks"])
    text = (OUT / "summary.md").read_text(encoding="utf-8")
    assert f"**{'Pass' if passed else 'Stop'}.**" in text
    assert ct.summary_md(tables) == text


def test_an_extreme_near_the_line_is_saved_in_full_and_named():
    # one extreme is 1.999996: six digits would save it as 2 and drop it from the summary
    mixes = _committed()["mixes"]
    assert mixes["multiple"].tolist() == pytest.approx((mixes["cut_lowest"] / mixes["tax_lowest"]).tolist(), rel=1e-8)
    low = mixes[(mixes["extreme"].fillna("") != "") & (mixes["multiple"].round(2) <= ct.PASS_MULTIPLE)]
    named = [line for line in (OUT / "summary.md").read_text(encoding="utf-8").splitlines() if line.startswith("- ")]
    assert len(named) == len(low)


def test_the_method_note_quotes_the_committed_tables():
    tables = _committed()
    note = " ".join((REPO / "CUTS_OR_TAXES_METHODOLOGY.md").read_text(encoding="utf-8").split())
    by = {r: t.set_index("item") for r, t in tables["table"].groupby("ranking")}
    for item in ("even_cut", "general_excise", "income_tax", "capital_gains"):
        row = by["people"].loc[item]
        assert "| " + " | ".join(f"{100 * row[c]:.0f}" for c in ("share_1", "share_5", "share_outside")) + " |" in note, item
    facts = tables["facts"].set_index("name")["value"]
    for r in ct.RANKINGS:
        assert f"{facts[f'multiple_{r}']:.1f} times" in note
        tax = by[r].loc["general_excise", "share_1"]
        for item in ("even_cut", "medicaid"):     # what a dollar of services has to be worth for the two to tie
            assert f"{100 * tax / by[r].loc[item, 'share_1']:.0f} cents" in note, (r, item)
    assert (f"qualify and don't report it ({facts['medicaid_qualify_not_reporting'] / 1000:.0f},000)" in note
            and f"{100 * facts['medicaid_qualify_not_reporting_lowest_people']:.0f}% of them" in note)


def test_budget_file_is_what_the_table_was_built_from():
    budget = pd.read_csv(ct.DATA / "general_fund_fy2027.csv")
    out = _committed()["budget"]
    assert out["amount_M"].sum() == pytest.approx(budget["amount"].sum() / 1e6, rel=1e-5)
