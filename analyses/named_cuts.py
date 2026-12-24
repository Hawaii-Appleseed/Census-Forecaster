#!/usr/bin/env python3
"""When the state cuts one named program, or passes the luxury home tax: where each dollar comes from, by income fifth.

    .venv/bin/python analyses/named_cuts.py

``analyses/cuts_or_taxes.py`` answers this for an even cut and three taxes; its ``table.csv`` and ``facts.csv`` are
read here, so it runs first. This adds five named cuts (food benefits, the working families tax credits, child care
subsidies, adult dental care in Medicaid and General Assistance) and the luxury home tax (SB 3028 HD2). Every row
is one item under one reading and one ranking: the five fifths' shares of each dollar and the part outside them,
with 90 percent margins of sampling error from the 80 replicate weights. A cut goes in the brief only if the lowest
fifth's share, less its margin, is at least twice its share of the general excise tax in every reading; the tax
holds if its share, plus its margin, is no more than that share. Inputs: ``data/cuts_or_taxes/``. Method and
limits: ``CUTS_OR_TAXES_METHODOLOGY.md``.

Writes ``reports/cuts_or_taxes/``:

* ``named_table.csv``: each item, reading and ranking: shares, margins, survey records, the bar and whether it holds.
* ``named_items.csv``: each item's size, the federal money that goes with it, and its weakest reading.
* ``named_checks.csv``: the model and the survey against official counts.
* ``named_facts.csv``: single numbers the summary needs.
* ``named_summary.md``: the above in words and tables, built from those CSVs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "chain"))
sys.path.insert(0, str(REPO / "analyses"))

import cuts_or_taxes as ct  # noqa: E402

LINES = REPO / "state_spending" / "data" / "lines.csv"
CREDITS = REPO / "site" / "data" / "working-family-credits" / "distribution_ty2028.csv"
CONVEYANCE = REPO / "site" / "data" / "conveyance-tax"

CUT_BAR = 2.0
TAX_BAR = 1.0
#: Price or value bands of homes, FY2028 dollars.
BAND_EDGES = (0.0, 0.6e6, 1e6, 2e6, 3e6, 4e6, 6e6, 10e6)
HIGH_VALUE = 2e6
SURVEY_YEAR = 2024.5          # the five-year file's home values, as the conveyance analysis dates sale prices
ROLL_YEAR = 2026              # the tax rolls' assessed values
FISCAL_YEAR = 2028            # the luxury home tax's first full year
CHECK_YEAR = 2024

ITEMS = {  # item: (label, kind)
    "snap": ("Food benefits (SNAP), if the state doesn't pay its new share", "cut"),
    "credits": ("Working families tax credits, if they expire after 2027", "cut"),
    "child_care": ("Child care subsidies", "cut"),
    "adult_dental": ("Adult dental care in Medicaid", "cut"),
    "general_assistance": ("General Assistance", "cut"),
    "conveyance": ("Luxury home tax (SB 3028 HD2)", "tax"),
}
NOBODY = "nobody"
INSTITUTIONS = "people in dorms and institutions"
NOT_LIVING = "sellers who don't live in the home"
#: (item, reading): (label, who is outside the fifths). The first reading of an item is its main one.
READINGS = {
    ("snap", "dollars"): ("food benefits placed on 2024 households", NOBODY),
    ("snap", "reporters"): ("people whose household reports SNAP, counted equally", INSTITUTIONS),
    ("credits", "dollars"): ("what each household loses, tax year 2028", NOBODY),
    ("child_care", "by_children"): ("Preschool Open Doors and the federal subsidies, by children served", INSTITUTIONS),
    ("child_care", "all_open_doors"): ("all of it Preschool Open Doors, up to 500% of the poverty guideline",
                                       INSTITUTIONS),
    ("child_care", "poorer"): (
        "poorer families: Open Doors up to its old 300% limit, and 81% of the rest under the poverty line",
        INSTITUTIONS),
    ("adult_dental", "members"): ("adults who report Medicaid, counted equally", INSTITUTIONS),
    ("adult_dental", "eligible"): (
        "the members the survey misses are adults who qualify and don't report it", INSTITUTIONS),
    ("general_assistance", "reporters"): (
        "adults with a disability and no children at home who report public assistance", INSTITUTIONS),
    ("general_assistance", "would_qualify"): ("adults who would qualify by income and disability", NOBODY),
    ("conveyance", "buyers"): ("sellers live in the home as often as buyers say they will", NOT_LIVING),
    ("conveyance", "homes"): ("sellers live in the home as often as the tax rolls show", NOT_LIVING),
    ("conveyance", "buyers_others"): ("as buyers say, and every other seller is a Hawaiʻi household", NOBODY),
    ("conveyance", "homes_others"): ("as the tax rolls show, and every other seller is a Hawaiʻi household", NOBODY),
}
RECORDS_NOTE = ("survey records: people; households with any food benefits or that lose credits; for the luxury home "
                "tax, owner-occupied homes of $2 million or more")


# --------------------------------------------------------------------------- who uses what


def parent(p: pd.DataFrame) -> np.ndarray:
    """A householder, spouse or partner with their own children at home, or a parent in a subfamily."""
    heads = p["RELSHIPP"].between(20, 24) & p["HUPAC"].isin((1, 2, 3))
    return (heads | p["SFR"].isin((2, 3))).to_numpy()


def general_assistance_masks(p: pd.DataFrame, monthly: float) -> dict[str, np.ndarray]:
    """Adults without children who can't work because of a disability: those who report public assistance, and
    those the rules would let in (the allowance is also the income limit)."""
    base = p["AGEP"].between(18, 64).to_numpy() & ~parent(p) & (p["DIS"] == 1).to_numpy()
    other_income = ((p["PINCP"] - p["PAP"].fillna(0)) * p["ADJINC"] / 1e6).to_numpy(float)
    no_ssi = (p["SSIP"].fillna(0) == 0).to_numpy() & (p["SSP"].fillna(0) == 0).to_numpy()
    return {
        "reporters": base & (p["PAP"] > 0).to_numpy(),
        "would_qualify": (base & (other_income <= 12 * monthly) & no_ssi & (p["TYPEHUGQ"] == 1).to_numpy()
                          & (p["MAR"] != 1).to_numpy()),
    }


def child_care_masks(p: pd.DataFrame, open_doors: float, before: float, other: float) -> dict[str, np.ndarray]:
    """Preschoolers under the Open Doors limits, and the children the federal subsidies serve, split at the
    poverty line."""
    age = p["AGEP"]
    preschool = (p["SCHG"] == 1) & age.between(2, 5)
    percent, line = p["pct_of_guideline"], p["POVPIP"]
    children = age <= 12
    return {
        "open_doors": (preschool & (percent <= open_doors)).to_numpy(),
        "open_doors_before": (preschool & (percent <= before)).to_numpy(),
        "poor": (children & (line < 100)).to_numpy(),
        "near": (children & (line >= 100) & (percent <= other)).to_numpy(),
    }


def child_care_shares(masks: dict[str, np.ndarray], w: np.ndarray, g: np.ndarray, open_doors_part: float,
                      poor: float, poor_high: float) -> dict[str, np.ndarray]:
    """The three readings; ``open_doors_part`` is Preschool Open Doors' part of the children with a subsidy."""
    below, above = ct.share(masks["poor"], w, g), ct.share(masks["near"], w, g)
    od = ct.share(masks["open_doors"], w, g)
    od_before = ct.share(masks["open_doors_before"], w, g)
    a = open_doors_part
    return {
        "by_children": a * od + (1 - a) * (poor * below + (1 - poor) * above),
        "all_open_doors": od,
        "poorer": a * od_before + (1 - a) * (poor_high * below + (1 - poor_high) * above),
    }


def dental_masks(p: pd.DataFrame, limits: dict[str, float], age: int) -> tuple[np.ndarray, np.ndarray]:
    """(adults who report Medicaid, adults who qualify by income and don't report it)."""
    old = p["AGEP"].to_numpy() >= 65
    adult = p["AGEP"].to_numpy() >= age
    member = (p["HINS4"] == 1).to_numpy()
    limit = np.where(old, limits["aged"], limits["adult"])
    missed = adult & ~member & (p["pct_of_guideline"].to_numpy(float) <= limit)
    return adult & member, missed


def dental_shares(members: np.ndarray, missed: np.ndarray, w: np.ndarray, g: np.ndarray,
                  found: float) -> dict[str, np.ndarray]:
    """The survey finds only ``found`` of the members; the second reading takes the rest to qualify unreported."""
    reported = ct.share(members, w, g)
    return {"members": reported, "eligible": found * reported + (1 - found) * ct.share(missed, w, g)}


# --------------------------------------------------------------------------- the luxury home tax


def band_of(value: np.ndarray) -> np.ndarray:
    """Band index of a price or value in FY2028 dollars."""
    return np.searchsorted(np.array(BAND_EDGES), np.asarray(value, dtype=float), side="right") - 1


def band_fifths(band: np.ndarray, group: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """(bands, 5): how each band's owner-occupied homes divide among the fifths."""
    n = len(BAND_EDGES)
    counts = np.bincount(band * 5 + group, weights=weight, minlength=5 * n).reshape(n, 5)
    total = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)


def place_by_band(change: np.ndarray, living: np.ndarray, fifths: np.ndarray,
                  other_owners: np.ndarray | None = None) -> np.ndarray:
    """The tax change's shares: each band's change, times the share of its sellers who live in the home, goes to
    that band's owners; the rest is outside, or with ``other_owners`` goes to the fifths that own other homes."""
    moved = change * living
    if np.any((moved != 0) & (fifths.sum(axis=1) == 0)):
        raise ValueError("a price band with a tax change has no owner-occupied homes in the survey")
    placed = moved @ fifths / change.sum()
    out = np.append(placed, 1 - placed.sum())
    if other_owners is not None:
        out[:ct.OUTSIDE] += out[ct.OUTSIDE] * other_owners / other_owners.sum()
        out[ct.OUTSIDE] = 0.0
    return out


def conveyance_readings(change: np.ndarray, living: dict[str, np.ndarray], fifths: np.ndarray,
                        other_owners: np.ndarray) -> dict[str, np.ndarray]:
    """The four readings from the two measures of who lives in the homes sold."""
    out = {name: place_by_band(change, share, fifths) for name, share in living.items()}
    out.update({f"{name}_others": place_by_band(change, share, fifths, other_owners)
                for name, share in living.items()})
    return out


def conveyance_bands() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(change in tax by band, dollars a year in FY2028; share of each band's sellers who live in the home, two
    ways). Honolulu, Hawaiʻi and Kauaʻi come from their homes, Maui from its sales."""
    import forecast_conveyance_sb3028 as cv

    rows = cv.calibrated_rows()
    sm = cv.stock_method(FISCAL_YEAR, cv.CENTRAL, rows=rows)
    sources = [(rows["calibrated"][c], sm["residual"]) for c in cv.STOCK_COUNTIES] + [(rows["homes"], 1.0)]
    n = len(BAND_EDGES)
    change, sales, owner_sales = np.zeros(n), np.zeros(n), np.zeros(n)
    for source, factor in sources:
        years = sorted(source["fy"].unique())
        for year in years:
            scored = cv.score(source[source["fy"] == year], FISCAL_YEAR, cv.CENTRAL)
            band = band_of(scored["price_t"])
            count = scored["count"].to_numpy(float)
            owner = (scored["category"] == "owner").to_numpy()
            difference = (scored["tax_hd2"] - scored["tax_now"]).to_numpy(float)
            change += np.bincount(band, weights=difference * factor, minlength=n) / len(years)
            sales += np.bincount(band, weights=count, minlength=n) / len(years)
            owner_sales += np.bincount(band, weights=count * owner, minlength=n) / len(years)

    homes, owned = np.zeros(n), np.zeros(n)
    for county in cv.COUNTIES:
        stock = cv.county_stock(county)
        value = stock["sum_value"] / stock["count"] * (1 + cv.PRICE_GROWTH) ** (FISCAL_YEAR - ROLL_YEAR)
        band = band_of(value)
        count = stock["count"].to_numpy(float)
        homes += np.bincount(band, weights=count, minlength=n)
        owned += np.bincount(band, weights=count * (stock["owner_occupied"] == 1).to_numpy(), minlength=n)
    living = {"buyers": np.divide(owner_sales, sales, out=np.zeros(n), where=sales > 0),
              "homes": np.divide(owned, homes, out=np.zeros(n), where=homes > 0)}
    return change, living


def roll_high_value_homes() -> float:
    """Owner-occupied homes on the tax rolls worth $2 million or more in the survey's dollars."""
    import forecast_conveyance_sb3028 as cv

    total = 0.0
    for county in cv.COUNTIES:
        stock = cv.county_stock(county)
        value = stock["sum_value"] / stock["count"] / (1 + cv.PRICE_GROWTH) ** (ROLL_YEAR - SURVEY_YEAR)
        total += float(stock.loc[(value >= HIGH_VALUE) & (stock["owner_occupied"] == 1), "count"].sum())
    return total


# --------------------------------------------------------------------------- margins and the rule


def margin(full: np.ndarray, replicates: np.ndarray) -> np.ndarray:
    """90 percent margin of sampling error from the replicate estimates (the Census Bureau's formula)."""
    return ct.Z90 * np.sqrt(4 / len(replicates) * ((replicates - full) ** 2).sum(axis=0))


def bar_for(kind: str, excise_share: float) -> float:
    return (CUT_BAR if kind == "cut" else TAX_BAR) * excise_share


def holds(kind: str, share: float, error: float, bar: float) -> bool:
    """A cut's share holds at or above the bar after taking the margin off; a tax's at or below after adding it."""
    return bool(share - error >= bar) if kind == "cut" else bool(share + error <= bar)


def items_table(table: pd.DataFrame, sizes: dict[str, tuple[float, str, float]]) -> pd.DataFrame:
    """One row per item: its size, the federal money with it, whether every reading holds under both rankings,
    and the reading with the least room. ``sizes``: item: (state $M, year, federal dollars per state dollar)."""
    rows = []
    for item, (size, year, federal) in sizes.items():
        t = table[table["item"] == item]
        label, kind = ITEMS[item]
        value = t["share_1"] - t["margin_1"] if kind == "cut" else t["share_1"] + t["margin_1"]
        if kind == "cut":
            room = value / t["bar"]
        else:
            room = (t["bar"] / value).where(value > 0, np.inf)
        weakest = room.idxmin()
        every = bool(t["holds"].astype(bool).all())
        main = t[(t["ranking"] == "people") & (t["main"] == 1)].iloc[0]
        rows.append({
            "item": item, "label": label, "kind": kind, "size_M": size, "size_year": year,
            "federal_per_state_dollar": federal,
            "lowest_per_state_dollar": main["share_1"] * (1 + federal),
            "holds": every, "weakest_ranking": t.loc[weakest, "ranking"],
            "weakest_reading": t.loc[weakest, "reading"], "weakest_value": value[weakest],
            "weakest_bar": t.loc[weakest, "bar"], "in_brief": kind == "tax" or every,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- tables


def line_amount(entry: dict, lines: pd.DataFrame) -> float:
    """A program's state dollars in the executive budget, $M."""
    row = lines[(lines["book"] == entry["book"]) & (lines["program"] == entry["program"])]
    return float(row[entry["column"]].iloc[0]) / 1e6


def not_placed_entries(named: dict, lines: pd.DataFrame) -> list[dict]:
    return [{"label": e["label"], "size_M": line_amount(e, lines), "year": e["year"], "why": e["why"]}
            for e in named["not_placed"].values()]


class Credits:
    """Households' loss when Act 163's larger credits end after 2027, as the working family credits step has it."""

    def __init__(self) -> None:
        import forecast_working_family_credits as wfc
        import state_tax_burden as stb

        base, rake, cal = stb._population()       # that step's population, IRS reweight and 2023 units
        frames = {wfc.CAL_YEAR: cal}
        for year in (wfc.EITC_CAL_YEAR, wfc.POVERTY_YEAR):
            frames[year] = wfc.units_for_year(base, year, rake)
        frames = {year: (u, wfc.state_credits(u)) for year, u in frames.items()}
        u = wfc.with_expected_credits(*frames[wfc.POVERTY_YEAR], *wfc.takeup_factors(frames))

        codes, ids = pd.factorize(u["hh_id"].astype(str))
        first = np.unique(codes, return_index=True)[1]
        households = pd.read_parquet(ct.PUMS_1YR / "psam_h15.parquet", columns=["SERIALNO", "NP"])
        persons = households.set_index("SERIALNO")["NP"].reindex(ids)
        if persons.isna().any():
            raise SystemExit(f"{int(persons.isna().sum())} households of the tax units are not in the ACS "
                             "household file")
        self.codes, self.first, self.n = codes, first, len(ids)
        self.unit_loss = (u["act163_sunset_loss"] * u["weight"]).to_numpy(float)
        self.income = np.bincount(codes, weights=u["total_cash_income"].to_numpy(float), minlength=self.n)
        self.persons = persons.to_numpy(float)
        self.weight = u["hh_weight"].to_numpy(float)[first]
        ratios = wfc.unit_replicate_ratios(base)
        self.unit_ratios = wfc._replicate_ratios(u, ratios, None if rake is None else rake.replicates)
        self.household_ratios = wfc._household_ratios(u, wfc._households())[:, first]

    def loss(self, replicate: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(weighted loss, household weight) by household."""
        unit, weight = self.unit_loss, self.weight
        if replicate is not None:
            unit = unit * np.clip(self.unit_ratios[replicate], 0, None)
            weight = weight * np.clip(self.household_ratios[replicate], 0, None)
        return np.bincount(self.codes, weights=unit, minlength=self.n), weight

    def shares(self, ranking: str, replicate: int | None = None) -> np.ndarray:
        loss, weight = self.loss(replicate)
        g = ct.ranking_groups(self.income, self.persons, weight, ranking)
        return ct.fifth_shares(loss, g, 1.0)


def build_tables() -> dict[str, pd.DataFrame]:
    """Every output table from the survey files, the credit and conveyance models and phase 1's tables."""
    import state_tax_burden as stb
    from _forecast_common import silence_noise

    silence_noise()
    inputs = yaml.safe_load((ct.DATA / "inputs.yaml").read_text())
    named = yaml.safe_load((ct.DATA / "named_inputs.yaml").read_text())
    lines = pd.read_csv(LINES)
    excise = pd.read_csv(ct.OUT / "table.csv").query("item == 'general_excise'").set_index("ranking")["share_1"]
    phase1 = pd.read_csv(ct.OUT / "facts.csv").set_index("name")["value"]
    found = float(phase1["medicaid_members_found"])

    survey = ct.load_survey(ct.PUMS_5YR, inputs["poverty_guideline"], replicates=True,
                            person_columns=("PAP", "SFR", "SSP", "MAR"),
                            household_columns=("HUPAC", "TEN", "VALP", "ADJHSG"))
    h, p = survey
    hix = p["hix"].to_numpy()

    care = named["child_care"]
    care_masks = child_care_masks(p, care["open_doors_limit"]["percent"], care["open_doors_limit"]["percent_before"],
                                  care["other_limit"]["percent"])
    open_doors_part = care["children"]["open_doors"] / care["children"]["total"]
    members, missed = dental_masks(p, inputs["medicaid"]["income_limits"]["percent"], named["adult_dental"]["age"])
    assistance = general_assistance_masks(p, named["general_assistance"]["allowance"]["monthly"])
    food = (p["FS"] == 1).to_numpy()

    # home values: FY2028 dollars, owner-occupied homes of ranked households
    owned = h["TEN"].isin((1, 2)).to_numpy()
    today = (h["VALP"] * h["ADJHSG"] / 1e6).to_numpy(float)
    import forecast_conveyance_sb3028 as cv

    later = today * (1 + cv.PRICE_GROWTH) ** (FISCAL_YEAR - SURVEY_YEAR)
    owned_band = band_of(later[owned])
    change, living = conveyance_bands()
    other_percent = named["conveyance"]["other_owners"]["percent"]

    hh24, weight24, _ = stb.build_households()
    income24, persons24 = hh24["income"].to_numpy(float), hh24["persons"].to_numpy(float)
    snap = hh24["snap"].to_numpy(float)
    reps24 = pd.read_parquet(ct.PUMS_1YR / "psam_h15.parquet",
                             columns=["SERIALNO", *[f"WGTP{i}" for i in range(1, ct.REPLICATES + 1)]])
    reps24 = reps24.set_index("SERIALNO").loc[hh24["serialno"]].to_numpy(float).clip(min=0)
    credits = Credits()

    def vectors(ranking: str, replicate: int | None = None) -> dict[tuple[str, str], np.ndarray]:
        """Every row under one set of weights."""
        suffix = "" if replicate is None else str(replicate + 1)
        pw = np.clip(p[f"PWGTP{suffix}"].to_numpy(float), 0, None)
        hw = np.clip(h[f"WGTP{suffix}"].to_numpy(float), 0, None)
        hg = ct.ranking_groups(h["income"].to_numpy(float), h["NP"].to_numpy(float), hw, ranking)
        g = ct.person_groups(hix, hg)
        w24 = weight24 if replicate is None else reps24[:, replicate]
        out = {
            ("snap", "dollars"): ct.fifth_shares(snap * w24, ct.ranking_groups(income24, persons24, w24, ranking), 1.0),
            ("snap", "reporters"): ct.share(food, pw, g),
            ("credits", "dollars"): credits.shares(ranking, replicate),
        }
        out.update({("child_care", k): v for k, v in child_care_shares(
            care_masks, pw, g, open_doors_part, care["other_poor"]["percent"] / 100,
            care["other_poor"]["percent_high"] / 100).items()})
        out.update({("adult_dental", k): v for k, v in dental_shares(members, missed, pw, g, found).items()})
        out.update({("general_assistance", k): ct.share(m, pw, g) for k, m in assistance.items()})
        out.update({("conveyance", k): v for k, v in conveyance_readings(
            change, living, band_fifths(owned_band, hg[owned], hw[owned]),
            np.array(other_percent[ranking], dtype=float)).items()})
        return out

    expensive = owned & (later >= HIGH_VALUE)
    any_care = np.logical_or.reduce([care_masks[k] for k in ("open_doors", "poor", "near")])
    before_care = np.logical_or.reduce([care_masks[k] for k in ("open_doors_before", "poor", "near")])
    records = {
        ("snap", "dollars"): int((snap > 0).sum()),
        ("snap", "reporters"): int(food.sum()),
        ("credits", "dollars"): int((credits.loss()[0] > 0).sum()),
        ("child_care", "by_children"): int(any_care.sum()),
        ("child_care", "all_open_doors"): int(care_masks["open_doors"].sum()),
        ("child_care", "poorer"): int(before_care.sum()),
        ("adult_dental", "members"): int(members.sum()),
        ("adult_dental", "eligible"): int((members | missed).sum()),
        **{("general_assistance", k): int(m.sum()) for k, m in assistance.items()},
        **{k: int(expensive.sum()) for k in READINGS if k[0] == "conveyance"},
    }

    rows = []
    for ranking in ct.RANKINGS:
        full = vectors(ranking)
        reps = [vectors(ranking, i) for i in range(ct.REPLICATES)]
        seen: set[str] = set()
        for (item, reading), (label, who) in READINGS.items():
            v = full[item, reading]
            error = margin(v, np.array([r[item, reading] for r in reps]))
            kind = ITEMS[item][1]
            bar = bar_for(kind, float(excise[ranking]))
            row = {"ranking": ranking, "item": item, "reading": reading, "label": label, "kind": kind,
                   "main": int(item not in seen)}
            seen.add(item)
            row.update({f"share_{i + 1}": v[i] for i in range(5)})
            row.update({"share_outside": v[ct.OUTSIDE], "outside_who": who})
            row.update({f"margin_{i + 1}": error[i] for i in range(5)})
            row.update({"records": records[item, reading], "bar": bar, "holds": holds(kind, v[0], error[0], bar)})
            rows.append(row)
    table = pd.DataFrame(rows)

    revenue = pd.read_csv(CONVEYANCE / "revenue_by_year.csv")
    behavioral = revenue[(revenue["fy"] == named["conveyance"]["size"]["fiscal_year"])
                         & (revenue["case"] == "behavioral")]
    tax_change = float(behavioral["state_change_$M"].iloc[0])
    loss, _ = credits.loss()
    dental = named["adult_dental"]["size"]
    share = named["snap"]["state_share"]["percent"]
    sizes = {
        "snap": (line_amount(named["snap"]["size"], lines), named["snap"]["size"]["year"], (100 - share) / share),
        "credits": (loss.sum() / 1e6, named["credits"]["size"]["year"], 0.0),
        "child_care": (line_amount(care["size"], lines), care["size"]["year"], np.nan),
        "adult_dental": (dental["state"] / 1e6, dental["year"], dental["federal"] / dental["state"]),
        "general_assistance": (line_amount(named["general_assistance"]["size"], lines),
                               named["general_assistance"]["size"]["year"], 0.0),
        "conveyance": (tax_change, named["conveyance"]["size"]["year"], np.nan),
    }
    items = items_table(table, sizes)

    pw = np.clip(p["PWGTP"].to_numpy(float), 0, None)
    hw = np.clip(h["WGTP"].to_numpy(float), 0, None)
    lowest = ct.ranking_groups(h["income"].to_numpy(float), h["NP"].to_numpy(float), hw, "people") == 0
    checks = check_rows(hh24, weight24, credits, float(pw[assistance["reporters"]].sum()), change.sum() / 1e6,
                        tax_change, float(hw[owned & (today >= HIGH_VALUE)].sum()), named)
    funds = pd.read_csv(CONVEYANCE / "disposition.csv").set_index("fund")
    facts = pd.DataFrame([
        ("conveyance_bands_up_M", change[change > 0].sum() / 1e6),
        ("conveyance_bands_down_M", change[change < 0].sum() / 1e6),
        ("general_fund_current_law_M", funds.loc["General fund", "current_law_$M"]),
        ("general_fund_hd2_M", funds.loc["General fund", "hd2_$M"]),
        ("high_value_homes_lowest_fifth_share", hw[expensive & lowest].sum() / hw[expensive].sum()),
        ("high_value_homes_records", expensive.sum()),
        ("high_value_homes_records_lowest_fifth", (expensive & lowest).sum()),
        ("preschoolers_to_500", pw[care_masks["open_doors"]].sum()),
        ("preschoolers_to_300", pw[care_masks["open_doors_before"]].sum()),
        ("adults_qualify_not_reporting_medicaid", pw[missed].sum()),
    ], columns=["name", "value"])
    return {"named_table": table, "named_items": items, "named_checks": checks, "named_facts": facts}


def check_rows(hh24: pd.DataFrame, weight24: np.ndarray, credits: Credits, assistance: float, change_M: float,
               official_change_M: float, survey_homes: float, named: dict) -> pd.DataFrame:
    """The model and the survey against counts kept by the agencies and the steps that publish them."""
    caseloads = json.loads(ct.CASELOADS.read_text())["series"]

    def year(series: str) -> list[float]:
        return [m["value"] for m in caseloads[series] if m["year"] == CHECK_YEAR]

    snap = hh24["snap"].to_numpy(float)
    loss, weight = credits.loss()
    lowest = ct.ranking_groups(credits.income, credits.persons, weight, "households") == 0
    published = pd.read_csv(CREDITS).set_index("group")["total_loss_$M"]
    clients = named["general_assistance"]["clients"]["count"]
    rows = [
        ("food benefits ($M)", (snap * weight24).sum() / 1e6, sum(year("SNAP_HI_BENEFITS")) / 1e6,
         "model households, 2024; official is calendar 2024 issuance"),
        ("food benefit households", weight24[snap > 0].sum(), np.mean(year("SNAP_HI_HOUSEHOLDS")),
         "official is the average month of calendar 2024"),
        ("credits lost ($M)", loss.sum() / 1e6, published.sum(),
         "tax year 2028; official is the working family credits step"),
        ("credits lost, lowest fifth of households ($M)", loss[lowest].sum() / 1e6, published["Lowest 20%"],
         "households ranked; the step cuts its fifths slightly differently"),
        ("General Assistance clients", assistance, np.mean(list(clients.values())),
         "weighted people in the reporters reading; official is the average month of state fiscal 2021 to 2025"),
        ("luxury home tax change ($M)", change_M, official_change_M,
         "FY2028; official counts all of Maui's sales, apartment buildings included, ours only its homes"),
        ("owner-occupied homes of $2 million or more", survey_homes, roll_high_value_homes(),
         "2024.5 dollars; survey, against the tax rolls' owner-occupied homes"),
    ]
    return pd.DataFrame(rows, columns=["check", "ours", "official", "note"])


# --------------------------------------------------------------------------- summary


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _number(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:,.1f}"


def brief_rows(table: pd.DataFrame, items: pd.DataFrame, phase1: pd.DataFrame) -> pd.DataFrame:
    """The brief's table: cuts that hold (and phase 1's even cut), then the taxes, people ranked, main readings,
    each block with the lowest fifth's share from the highest down."""
    columns = ["label", "kind", *[f"share_{i}" for i in range(1, 6)], "share_outside"]
    old = phase1[phase1["ranking"] == "people"].set_index("item")
    new = table[(table["ranking"] == "people") & (table["main"] == 1)].set_index("item")
    new = new.assign(label=[ITEMS[i][0] for i in new.index])
    held = items[items["in_brief"].astype(bool)].set_index("item").index
    out = pd.concat([old.loc[["even_cut", "general_excise", "income_tax", "capital_gains"], columns],
                     new.loc[[i for i in new.index if i in held], columns]])
    out = out.assign(tax=(out["kind"] == "tax").astype(int))
    return out.sort_values(["tax", "share_1"], ascending=[True, False], kind="stable")


def summary_md(tables: dict[str, pd.DataFrame], not_placed: list[dict]) -> str:
    """The summary from the committed tables (and the inputs' list of what is left unplaced), so a test can
    rebuild it."""
    table, items, checks = (tables[k] for k in ("named_table", "named_items", "named_checks"))
    facts = tables["named_facts"].set_index("name")["value"]
    phase1, phase1_facts = tables["table"], tables["facts"].set_index("name")["value"]
    share_columns = [*[f"share_{i}" for i in range(1, 6)], "share_outside"]
    head = ["", *ct.FIFTHS, "Outside the fifths"]

    brief = brief_rows(table, items, phase1)
    out = [
        "# Named cuts and the priority bills",
        "Generated by `analyses/named_cuts.py`; do not edit by hand. The method is in "
        "`CUTS_OR_TAXES_METHODOLOGY.md`.",
        "## For the brief",
        f"Percent of each dollar, {ct.RANKING_WORDS['people']}. Cuts, then taxes; only cuts that hold under the "
        "rule below.",
        ct._md(head, [[("Tax: " if r.tax else "Cut: ") + r.label, *[_pct(getattr(r, c)) for c in share_columns]]
                      for r in brief.itertuples()]),
        "## What each cut gives up",
    ]
    cuts = items[items["kind"] == "cut"]

    def outside(r) -> str:
        return _pct(r.share_outside) + (f" ({r.outside_who})" if r.share_outside >= 0.0005 else "")

    def per_dollar(x: float) -> str:
        return "not computed" if pd.isna(x) else f"{x:.2f}"

    out.append(ct._md(
        ["Cut", "State dollars (millions)", "Year", "Federal dollars lost per state dollar",
         "Lowest fifth loses per state dollar"],
        [[c.label, f"{c.size_M:,.1f}", str(c.size_year), per_dollar(c.federal_per_state_dollar),
          per_dollar(c.lowest_per_state_dollar)] for c in cuts.itertuples()]))
    out += [
        "## The rule",
        f"A cut holds if the lowest fifth's share, less its 90% margin, is at least {CUT_BAR:.0f} times its share of "
        "the general excise tax. The luxury home tax holds if the lowest fifth's share, plus its margin, is no more "
        "than its share of the excise tax. An item holds only if every reading does, with people ranked and with "
        "households ranked. The tax is printed either way, because it is one of the priority bills. Each item's "
        "weakest case:",
        ct._md(["Item", "Weakest case", "Lowest fifth after the margin", "Bar", "Holds"],
               [[c.label, f"{c.weakest_ranking} ranked; {READINGS[c.item, c.weakest_reading][0]}",
                 _pct(c.weakest_value), _pct(c.weakest_bar), "yes" if c.holds else "no"]
                for c in items.itertuples()]),
        "## Left out",
    ]
    left = []
    for c in cuts[~cuts["holds"].astype(bool)].itertuples():
        failing = table[(table["item"] == c.item) & ~table["holds"].astype(bool)]
        left.append("\n".join([f"- {c.label}: not every reading holds. The ones that fail:"] + [
            f"  - {r.ranking} ranked; {r.label}: {_pct(r.share_1)} plus or minus {_pct(r.margin_1)}, "
            f"bar {_pct(r.bar)}" for r in failing.itertuples()]))
    left += [f"- {e['label']} (${e['size_M']:,.1f} million, {e['year']}) is not placed: {e['why']}."
             for e in not_placed]
    out.append("\n".join(left))
    out.append("## Every reading")
    for ranking in ct.RANKINGS:
        t = table[table["ranking"] == ranking]
        out += [
            f"Percent of each dollar, {ct.RANKING_WORDS[ranking]}.",
            ct._md(["Item", "Reading", *ct.FIFTHS, "Outside the fifths", "Lowest fifth margin", "Holds"],
                   [[ITEMS[r.item][0], r.label, *[_pct(getattr(r, f"share_{i}")) for i in range(1, 6)],
                     outside(r), _pct(r.margin_1), "yes" if r.holds else "no"]
                    for r in t.itertuples()]),
        ]
    out += [
        "## Checks",
        ct._md(["Check", "Ours", "Official", "Note"],
               [[c.check, _number(c.ours), _number(c.official), c.note] for c in checks.itertuples()]),
        f"The survey finds {_pct(phase1_facts['medicaid_members_found'])}% of Medicaid members. "
        f"{facts['adults_qualify_not_reporting_medicaid']:,.0f} adults qualify for Medicaid by income and do not "
        "report it.",
        f"The luxury home tax raises ${facts['conveyance_bands_up_M']:,.1f} million in the price bands where the tax "
        f"goes up and ${-facts['conveyance_bands_down_M']:,.1f} million less in those where it goes down. The "
        f"general fund's part is ${facts['general_fund_current_law_M']:,.1f} million now and "
        f"${facts['general_fund_hd2_M']:,.1f} million under the bill.",
        f"The lowest fifth of people holds {_pct(facts['high_value_homes_lowest_fifth_share'])}% of the survey's "
        f"owner-occupied homes of $2 million or more in FY2028 dollars "
        f"({facts['high_value_homes_records_lowest_fifth']:,.0f} of {facts['high_value_homes_records']:,.0f} "
        "records).",
        f"Preschoolers at or under the Open Doors limit: {facts['preschoolers_to_500']:,.0f} at 500% of the guideline, "
        f"{facts['preschoolers_to_300']:,.0f} at the old 300%.",
        f"Records behind each row ({RECORDS_NOTE}) are in `named_table.csv`.",
    ]
    return "\n\n".join(out) + "\n"


# --------------------------------------------------------------------------- run


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    tables = build_tables()
    ct.OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(ct.OUT / f"{name}.csv", index=False, float_format="%.10g")
    # read back, so the summary is exactly what the committed files give
    tables = {name: pd.read_csv(ct.OUT / f"{name}.csv") for name in (*tables, "table", "facts")}
    named = yaml.safe_load((ct.DATA / "named_inputs.yaml").read_text())
    text = summary_md(tables, not_placed_entries(named, pd.read_csv(LINES)))
    (ct.OUT / "named_summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {ct.OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
