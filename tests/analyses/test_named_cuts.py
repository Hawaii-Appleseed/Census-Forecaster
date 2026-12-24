"""``analyses/named_cuts.py``: each rule on hand-built frames, and the committed tables (CI has no survey files)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("named_cuts", REPO / "analyses" / "named_cuts.py")
nc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nc)
ct = nc.ct

OUT = REPO / "reports" / "cuts_or_taxes"
SHARES = [*[f"share_{i}" for i in range(1, 6)], "share_outside"]


def _committed():
    names = ("named_table", "named_items", "named_checks", "named_facts", "table", "facts")
    return {n: pd.read_csv(OUT / f"{n}.csv") for n in names}


def _not_placed():
    named = yaml.safe_load((ct.DATA / "named_inputs.yaml").read_text())
    return nc.not_placed_entries(named, pd.read_csv(nc.LINES))


def _persons(base, rows):
    return pd.DataFrame([{**base, **r} for r in rows])


def test_parent():
    p = _persons(dict(RELSHIPP=20, HUPAC=4.0, SFR=np.nan), [
        dict(HUPAC=1.0), dict(RELSHIPP=22, HUPAC=2.0), dict(RELSHIPP=24, HUPAC=3.0),
        dict(HUPAC=4.0), dict(RELSHIPP=25, HUPAC=1.0),        # a grown child in a home with children
        dict(RELSHIPP=25, SFR=2.0), dict(RELSHIPP=30, SFR=3.0), dict(RELSHIPP=25, SFR=1.0),
        dict(RELSHIPP=38, HUPAC=np.nan),
    ])
    assert nc.parent(p).tolist() == [True, True, True, False, False, True, True, False, False]


def test_general_assistance_masks_one_condition_at_a_time():
    base = dict(RELSHIPP=20, HUPAC=4.0, SFR=np.nan, AGEP=40, DIS=1, PAP=100.0, PINCP=100.0, ADJINC=1_000_000,
                SSIP=0.0, SSP=np.nan, TYPEHUGQ=1, MAR=5)
    rows = [
        {},                                     # both
        dict(PAP=0.0, PINCP=0.0),               # reports no assistance
        dict(AGEP=17), dict(AGEP=65), dict(DIS=2), dict(HUPAC=2.0),     # neither
        dict(PINCP=12 * 469 + 100.0),           # income other than assistance at the limit
        dict(PINCP=12 * 469 + 101.0),           # over it
        dict(PINCP=12 * 469 + 100.0, ADJINC=1_010_000),
        dict(SSIP=1.0), dict(SSP=1.0), dict(TYPEHUGQ=3), dict(MAR=1),
    ]
    m = nc.general_assistance_masks(_persons(base, rows), 469)
    assert m["reporters"].tolist() == [True, False, False, False, False, False, True, True, True, True, True, True,
                                       True]
    assert m["would_qualify"].tolist() == [True, True, False, False, False, False, True, False, False, False, False,
                                           False, False]


def test_child_care_three_readings():
    base = dict(AGEP=4, SCHG=1.0, POVPIP=200.0, pct_of_guideline=900.0, w=1.0, g=4)
    p = _persons(base, [
        dict(pct_of_guideline=250.0, g=0),                  # open doors, 300 and 500; over the federal limit
        dict(pct_of_guideline=400.0, g=2),                  # open doors, 500 only
        dict(pct_of_guideline=600.0),                       # none
        dict(AGEP=6, SCHG=2.0, POVPIP=50.0, g=0),           # poor child
        dict(AGEP=12, SCHG=8.0, POVPIP=100.0, pct_of_guideline=234.0, g=1),
        dict(AGEP=13, SCHG=9.0, POVPIP=50.0),               # too old
        dict(AGEP=8, SCHG=3.0, pct_of_guideline=235.0),     # over the federal limit
    ])
    w, g = p["w"].to_numpy(float), p["g"].to_numpy(int)
    masks = nc.child_care_masks(p, 500, 300, 234)
    assert masks["open_doors"].tolist() == [True, True, False, False, False, False, False]
    assert masks["open_doors_before"].tolist() == [True, False, False, False, False, False, False]
    assert masks["poor"].tolist() == [False, False, False, True, False, False, False]
    assert masks["near"].tolist() == [False, False, False, False, True, False, False]
    s = nc.child_care_shares(masks, w, g, 0.75, 0.6, 0.8)
    od, below, above = np.array([.5, 0, .5, 0, 0, 0]), np.eye(6)[0], np.eye(6)[1]
    assert s["by_children"].tolist() == pytest.approx((0.75 * od + 0.25 * (0.6 * below + 0.4 * above)).tolist())
    assert s["all_open_doors"].tolist() == pytest.approx(od.tolist())
    assert s["poorer"].tolist() == pytest.approx((0.75 * below + 0.25 * (0.8 * below + 0.2 * above)).tolist())
    for v in s.values():
        assert v.sum() == pytest.approx(1)


def test_dental_second_reading():
    base = dict(AGEP=30, HINS4=2, pct_of_guideline=900.0, w=1.0, g=4)
    p = _persons(base, [
        dict(HINS4=1, g=0), dict(HINS4=1, AGEP=21, g=1), dict(HINS4=1, AGEP=20),    # under age
        dict(pct_of_guideline=138.0, g=2), dict(pct_of_guideline=139.0),
        dict(AGEP=65, pct_of_guideline=100.0, g=3), dict(AGEP=65, pct_of_guideline=101.0),
        dict(AGEP=20, pct_of_guideline=10.0), dict(pct_of_guideline=np.nan),
    ])
    w, g = p["w"].to_numpy(float), p["g"].to_numpy(int)
    members, missed = nc.dental_masks(p, {"adult": 138, "aged": 100}, 21)
    assert np.flatnonzero(members).tolist() == [0, 1]
    assert np.flatnonzero(missed).tolist() == [3, 5]
    s = nc.dental_shares(members, missed, w, g, found=0.6)
    assert s["members"].tolist() == pytest.approx([.5, .5, 0, 0, 0, 0])
    assert s["eligible"].tolist() == pytest.approx([.3, .3, .2, .2, 0, 0])


def test_band_of_and_band_fifths():
    assert nc.band_of([0, 599_999, 600_000, 1e6, 2e6, 9_999_999, 10e6, 5e7]).tolist() == [0, 0, 1, 2, 3, 6, 7, 7]
    f = nc.band_fifths(np.array([0, 0, 3]), np.array([0, 4, 2]), np.array([1.0, 3.0, 5.0]))
    assert f[0].tolist() == pytest.approx([.25, 0, 0, 0, .75])
    assert f[3].tolist() == pytest.approx([0, 0, 1, 0, 0])
    assert f.sum(axis=1).tolist() == pytest.approx([1, 0, 0, 1, 0, 0, 0, 0])


def _bands():
    """Two bands: the tax falls by 10 in the first and rises by 110 in the second."""
    change = np.zeros(8)
    change[[2, 3]] = -10.0, 110.0
    living = np.zeros(8)
    living[[2, 3]] = 0.5, 0.2
    fifths = np.zeros((8, 5))
    fifths[2] = [1, 0, 0, 0, 0]
    fifths[3] = [0, 0, 0, 0.5, 0.5]
    return change, living, fifths


def test_the_luxury_tax_is_placed_by_band():
    change, living, fifths = _bands()
    out = nc.place_by_band(change, living, fifths)
    assert out.tolist() == pytest.approx([-0.05, 0, 0, 0.11, 0.11, 0.83])
    assert out.sum() == pytest.approx(1)
    others = np.array([0.0, 0, 0, 20, 80])
    with_others = nc.place_by_band(change, living, fifths, others)
    assert with_others.tolist() == pytest.approx([-0.05, 0, 0, 0.11 + 0.83 * 0.2, 0.11 + 0.83 * 0.8, 0])
    readings = nc.conveyance_readings(change, {"buyers": living, "homes": living}, fifths, others)
    assert list(readings) == ["buyers", "homes", "buyers_others", "homes_others"]
    assert readings["buyers"].tolist() == out.tolist()


def test_a_band_with_a_change_and_no_homes_stops():
    change, living, fifths = _bands()
    fifths[3] = 0
    with pytest.raises(ValueError, match="no owner-occupied homes"):
        nc.place_by_band(change, living, fifths)


def test_margin_by_hand():
    full = np.array([0.5, 0.5])
    reps = np.tile(full, (80, 1))
    reps[:, 0] += 0.01       # 80 squared differences of 0.0001: 4 / 80 * 0.008 = 0.0004, root 0.02
    assert nc.margin(full, reps).tolist() == pytest.approx([1.645 * 0.02, 0])


def test_the_rule_on_both_sides_of_the_bar():
    assert nc.bar_for("cut", 0.06) == pytest.approx(0.12) and nc.bar_for("tax", 0.06) == pytest.approx(0.06)
    assert nc.holds("cut", 0.15, 0.02, 0.12) and not nc.holds("cut", 0.13, 0.02, 0.12)
    assert nc.holds("tax", 0.03, 0.02, 0.06) and not nc.holds("tax", 0.05, 0.02, 0.06)


def _table(rows):
    out = []
    for item, ranking, reading, main, share, error, bar in rows:
        kind = nc.ITEMS[item][1]
        out.append({"ranking": ranking, "item": item, "reading": reading, "main": main, "share_1": share,
                    "margin_1": error, "bar": bar, "holds": nc.holds(kind, share, error, bar)})
    return pd.DataFrame(out)


def test_an_item_fails_because_one_row_fails():
    table = _table([
        ("snap", "people", "dollars", 1, 0.6, 0.02, 0.12), ("snap", "people", "reporters", 0, 0.4, 0.02, 0.12),
        ("snap", "households", "dollars", 1, 0.5, 0.02, 0.10), ("snap", "households", "reporters", 0, 0.11, 0.02, 0.10),
        ("credits", "people", "dollars", 1, 0.5, 0.02, 0.12), ("credits", "households", "dollars", 1, 0.3, 0.02, 0.10),
        ("conveyance", "people", "buyers", 1, 0.02, 0.01, 0.06),
        ("conveyance", "households", "buyers", 1, 0.04, 0.02, 0.05),
    ])
    items = nc.items_table(table, {"snap": (100.0, "FY2029", 4.0), "credits": (80.0, "TY2028", 0.0),
                                   "conveyance": (77.0, "FY2028", np.nan)}).set_index("item")
    assert not items.loc["snap", "holds"] and not items.loc["snap", "in_brief"]
    assert items.loc["snap", ["weakest_ranking", "weakest_reading"]].tolist() == ["households", "reporters"]
    assert items.loc["snap", "weakest_value"] == pytest.approx(0.09)
    assert items.loc["snap", "lowest_per_state_dollar"] == pytest.approx(3.0)
    assert items.loc["credits", "holds"] and items.loc["credits", "weakest_value"] == pytest.approx(0.28)
    # the tax is in the brief whether or not it holds
    assert not items.loc["conveyance", "holds"] and items.loc["conveyance", "in_brief"]
    assert items.loc["conveyance", "weakest_value"] == pytest.approx(0.06)
    assert np.isnan(items.loc["conveyance", "lowest_per_state_dollar"])


def test_a_failing_cut_leaves_the_brief_and_appears_in_left_out():
    tables = _committed()
    table, items = tables["named_table"], tables["named_items"]
    at = table.index[(table["item"] == "snap") & (table["ranking"] == "households")
                     & (table["reading"] == "reporters")][0]
    table.loc[at, ["share_1", "holds"]] = 0.01, False
    items.loc[items["item"] == "snap", ["holds", "in_brief"]] = False
    label = nc.ITEMS["snap"][0]
    assert label not in nc.brief_rows(table, items, tables["table"])["label"].tolist()
    text = nc.summary_md(tables, _not_placed())
    left = text.split("## Left out")[1].split("## Every reading")[0]
    assert f"- {label}: not every reading holds" in left
    assert f"households ranked; {nc.READINGS['snap', 'reporters'][0]}: 1.0 plus or minus" in left
    assert f"| Cut: {label} |" not in text


def test_committed_shares_sum_to_one():
    t = _committed()["named_table"]
    assert len(t) == len(ct.RANKINGS) * len(nc.READINGS)
    assert t[SHARES].sum(axis=1).tolist() == pytest.approx([1.0] * len(t), abs=1e-8)
    assert t.groupby(["ranking", "item"])["main"].sum().tolist() == [1] * len(ct.RANKINGS) * len(nc.ITEMS)


def test_committed_bar_comes_from_the_general_excise_share():
    tables = _committed()
    excise = tables["table"].query("item == 'general_excise'").set_index("ranking")["share_1"]
    for row in tables["named_table"].itertuples():
        assert row.bar == pytest.approx((2 if row.kind == "cut" else 1) * excise[row.ranking], rel=1e-9)


def test_committed_holds_follows_from_the_columns():
    tables = _committed()
    t = tables["named_table"]
    for row in t.itertuples():
        assert row.holds == nc.holds(row.kind, row.share_1, row.margin_1, row.bar), (row.ranking, row.item)
    items = tables["named_items"].set_index("item")
    assert items.index.tolist() == list(nc.ITEMS)
    every = t.groupby("item")["holds"].all()
    assert items["holds"].to_dict() == every[items.index].to_dict()
    assert items["in_brief"].tolist() == [k == "tax" or h for k, h in zip(items["kind"], items["holds"])]


def test_committed_summary_follows_from_the_committed_tables():
    assert nc.summary_md(_committed(), _not_placed()) == (OUT / "named_summary.md").read_text(encoding="utf-8")


def test_the_method_note_quotes_the_committed_tables():
    tables = _committed()
    note = " ".join((REPO / "CUTS_OR_TAXES_METHODOLOGY.md").read_text(encoding="utf-8").split())
    brief = nc.brief_rows(tables["named_table"], tables["named_items"], tables["table"])
    for _, row in brief.iterrows():
        assert f"| {row['label']} | " + " | ".join(f"{100 * row[c]:.0f}" for c in SHARES) + " |" in note, row["label"]
    named = brief[brief["label"].isin([nc.ITEMS[i][0] for i in nc.ITEMS]) & (brief["kind"] == "cut")]["share_1"]
    assert f"{100 * named.min():.0f} to {100 * named.max():.0f} cents" in note

    items = tables["named_items"].set_index("item")
    for item in ("snap", "adult_dental"):
        for column in ("federal_per_state_dollar", "lowest_per_state_dollar"):
            assert f"${items.loc[item, column]:.2f}" in note, (item, column)
    facts = tables["named_facts"].set_index("name")["value"]
    homes = tables["named_checks"].set_index("check").loc["owner-occupied homes of $2 million or more"]
    assert f"({homes['ours']:,.0f} against {homes['official']:,.0f})" in note
    assert f"{100 * facts['high_value_homes_lowest_fifth_share']:.0f}% of the homes" in note
    assert f"${facts['general_fund_current_law_M']:.0f} million to ${facts['general_fund_hd2_M']:.0f} million" in note
    assert f"by ${-facts['conveyance_bands_down_M']:.0f} million a year" in note
    main = tables["named_table"].set_index(["ranking", "item", "reading"])
    assistance = main.loc[("people", "general_assistance", "reporters")]
    assert f"rests on {assistance['records']} survey records" in note
