#!/usr/bin/env python3
"""When the state needs $100 million: who loses if it cuts and who pays if it taxes, by income fifth.

    .venv/bin/python analyses/cuts_or_taxes.py

The cut side asks who uses public schools, the University of Hawaiʻi and Medicaid (2020-24 five-year Hawaiʻi ACS
microdata) and weighs the three by their FY2027 general fund budgets (``data/cuts_or_taxes/``). The tax side places
the general excise tax on 2024 households (``analyses/state_tax_burden.py``), and a rise in the income tax and gains
taxed as ordinary income on tax year 2027 households (``chain/forecast_cg_rate_options.py``). Nothing on the chain or
the site. Method and limits: ``CUTS_OR_TAXES_METHODOLOGY.md``.

Writes ``reports/cuts_or_taxes/``:

* ``table.csv``: each cut and tax by fifth, per ranking: shares, margins, and per $100 million.
* ``mixes.csv``: the lowest fifth's multiple under every mix of choices, and under the extreme cases.
* ``checks.csv``: the survey against official counts.
* ``budget.csv``: the FY2027 general fund by how a cut treats it.
* ``facts.csv``: single numbers the summary needs.
* ``summary.md``: the above in words and tables, built from those CSVs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "chain"))
sys.path.insert(0, str(REPO / "analyses"))

DATA = REPO / "data" / "cuts_or_taxes"
OUT = REPO / "reports" / "cuts_or_taxes"
PUMS_5YR = REPO / "packages" / "data" / "raw" / "pums_2020_2024"
PUMS_1YR = REPO / "packages" / "data" / "raw" / "pums_2024_1yr"
CASELOADS = REPO / "data" / "caseloads" / "hi_caseloads_monthly.json"
SCHOOL_INPUTS = REPO / "state_spending" / "inputs.yaml"
DOTAX = REPO / "packages/tax_modeler/src/tax_modeler/data/calibration/dotax_indinc_2023.json"
NONRESIDENT_CG = REPO / "site" / "data" / "capital-gains" / "nonresident_addon.csv"

FIFTHS = ("Lowest fifth", "Second", "Middle", "Fourth", "Top fifth")
OUTSIDE = 5
EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
REPLICATES = 80
Z90 = 1.645
CUT_DOLLARS = 100e6
PASS_MULTIPLE = 2.0
STUDENT_TOLERANCE = 0.03
LOW_INCOME_TOLERANCE = 5.0          # percentage points
TAX_YEAR = 2027
YEARS = range(2020, 2025)

RANKINGS = ("people", "households")
SCOPES = ("three", "every_line")
SCHOOLS = ("equal", "special_education")
UH = ("uh_counts", "survey_counts", "not_dorms_or_roommates")
MONEY = ("state_dollars", "per_member")
MISSING = ("like_reported", "eligible")
PASSED_ON = ("spending", "income")
EXTREMES = ("no_uh_student", "no_missing_member", "aged_in_nursing_homes", "all_three")
MEDICAID_GROUPS = ("child", "disabled", "adult", "aged")

ITEMS = {  # item: (label, kind, who is outside the fifths)
    "even_cut": ("Even cut to schools, UH and Medicaid", "cut", "people in dorms and institutions"),
    "schools": ("Public schools", "cut", "people in dorms and institutions"),
    "uh": ("University of Hawaiʻi", "cut", "people in dorms and institutions"),
    "medicaid": ("Medicaid", "cut", "people in dorms and institutions"),
    "every_line": ("Same percentage cut from every line that can be cut", "cut", "people in dorms and institutions"),
    "general_excise": ("General excise tax", "tax", "visitors and others"),
    "income_tax": ("Income tax, every household up by the same percentage", "tax", "nonresidents"),
    "capital_gains": ("Capital gains taxed as ordinary income", "tax", "nonresidents"),
}
BUDGET_LABELS = {
    "schools": "Public schools",
    "uh": "University of Hawaiʻi",
    "medicaid": "Medicaid health care payments",
    "fixed": "Pensions, health premiums and debt service (cannot be cut)",
    "other": "Everything else",
}
RANKING_WORDS = {
    "people": "people ranked by household income adjusted for household size",
    "households": "households ranked by household income",
}
SCOPE_WORDS = {"three": "schools, UH and Medicaid", "every_line": "every line that can be cut"}
SCHOOL_WORDS = {"equal": "", "special_education": ", special education money following students with a disability"}
PASSED_ON_WORDS = {"spending": "", "income": ", passed-on business taxes spread by income"}
EXTREME_WORDS = {
    "no_uh_student": "No UH student in the lowest fifth",
    "no_missing_member": "No Medicaid member the survey misses in the lowest fifth",
    "aged_in_nursing_homes": "All Medicaid money for people 65 and over spent in nursing homes",
    "all_three": "All three at once",
}


class Survey(NamedTuple):
    """Ranked households, and every person with the row of their household (-1 if outside one)."""
    households: pd.DataFrame
    persons: pd.DataFrame


# --------------------------------------------------------------------------- survey


#: RELSHIPP codes of the householder's family: the householder, spouses and relatives (not partners or roommates).
FAMILY = (20, 21, 23, 25, 26, 27, 28, 29, 30, 31, 32, 33)


def guideline_percent(persons: pd.DataFrame, households: pd.DataFrame, guideline: dict) -> np.ndarray:
    """Each person's income as a percent of Hawaiʻi's poverty guideline, which state programs set limits by
    (the survey's POVPIP uses the Census Bureau's lower line). Family members share the family's income; anyone
    else counts alone. ``persons`` carries ``hix``, the row of their ranked household in ``households``."""
    hix = persons["hix"].to_numpy()
    at = np.maximum(hix, 0)
    size = households["NPF"].to_numpy(float)[at]
    family = persons["RELSHIPP"].isin(FAMILY).to_numpy() & (hix >= 0) & ~np.isnan(size)
    family_income = (households["FINCP"].to_numpy(float) * households["ADJINC"].to_numpy(float))[at] / 1e6
    own_income = persons["PINCP"].to_numpy(float) * persons["ADJINC"].to_numpy(float) / 1e6
    size = np.where(family, size, 1.0)
    line = guideline["first"] + guideline["each_more"] * (size - 1)
    percent = 100 * np.where(family, family_income, own_income) / line
    return np.where(persons["POVPIP"].isna().to_numpy(), np.nan, percent)


def load_survey(folder: Path, guideline: dict, *, replicates: bool = False, person_columns: tuple[str, ...] = (),
                household_columns: tuple[str, ...] = ()) -> Survey:
    """Read one ACS vintage (csv or parquet) with only the columns used, which keeps the run short."""
    reps_p = [f"PWGTP{i}" for i in range(1, REPLICATES + 1)] if replicates else []
    reps_h = [f"WGTP{i}" for i in range(1, REPLICATES + 1)] if replicates else []
    pcols = ["SERIALNO", "PWGTP", "SCH", "SCHG", "HINS4", "DIS", "SSIP", "AGEP", "POVPIP", "RELSHIPP", "PINCP",
             "ADJINC", *reps_p]
    hcols = ["SERIALNO", "TYPEHUGQ", "NP", "HINCP", "ADJINC", "WGTP", "FS", "NPF", "FINCP", *reps_h]
    pcols = list(dict.fromkeys([*pcols, *person_columns]))
    hcols = list(dict.fromkeys([*hcols, *household_columns]))

    def read(stem: str, cols: list[str]) -> pd.DataFrame:
        if (folder / f"{stem}.parquet").exists():
            return pd.read_parquet(folder / f"{stem}.parquet", columns=cols)
        return pd.read_csv(folder / f"{stem}.csv", usecols=cols, engine="pyarrow")

    p, h = read("psam_p15", pcols), read("psam_h15", hcols)
    ranked = h[(h["TYPEHUGQ"] == 1) & (h["NP"] > 0)].reset_index(drop=True)
    ranked = ranked.assign(income=ranked["HINCP"] * ranked["ADJINC"] / 1e6)
    # the caller's household columns go to each person too, unless the person file has one of that name
    extra = [c for c in household_columns if c not in pcols and c not in ("TYPEHUGQ", "FS")]
    persons = p.merge(h[["SERIALNO", "TYPEHUGQ", "FS", *extra]], on="SERIALNO", how="left")
    persons["hix"] = pd.Index(ranked["SERIALNO"]).get_indexer(persons["SERIALNO"])
    persons["pct_of_guideline"] = guideline_percent(persons, ranked, guideline)
    return Survey(ranked, persons)


def ranking_groups(income: np.ndarray, persons: np.ndarray, weight: np.ndarray, ranking: str) -> np.ndarray:
    """Fifth of each household: ``people`` gives larger households more places and less income per head."""
    import state_tax_burden as stb

    if ranking == "people":
        return stb.income_groups(income / np.sqrt(persons), weight * persons, edges=EDGES)
    if ranking == "households":
        return stb.income_groups(income, weight, edges=EDGES)
    raise ValueError(f"unknown ranking: {ranking}")


def person_groups(hix: np.ndarray, household_groups: np.ndarray) -> np.ndarray:
    """Each person's fifth, or OUTSIDE when they are not in a ranked household."""
    return np.where(hix >= 0, household_groups[np.maximum(hix, 0)], OUTSIDE)


def share(mask: np.ndarray, person_weight: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Where the masked people are: weighted shares of the five fifths and OUTSIDE, summing to 1."""
    total = np.bincount(group[mask], weights=person_weight[mask], minlength=6).astype(float)
    return total / total.sum()


# --------------------------------------------------------------------------- who uses what


def k12(p: pd.DataFrame) -> np.ndarray:
    """Public school students, kindergarten to grade 12 (preschool is code 1)."""
    return ((p["SCH"] == 2) & p["SCHG"].between(2, 14)).to_numpy()


def school_shares(p: pd.DataFrame, w: np.ndarray, g: np.ndarray, special: float) -> dict[str, np.ndarray]:
    """Per student, or with the special education budget following students with a disability."""
    students = k12(p)
    equal = share(students, w, g)
    disabled = share(students & (p["DIS"] == 1).to_numpy(), w, g)
    return {"equal": equal, "special_education": (1 - special) * equal + special * disabled}


def uh_shares(p: pd.DataFrame, w: np.ndarray, g: np.ndarray, undergraduates: float,
              graduates: float) -> dict[str, np.ndarray]:
    """Public college students three ways: the survey's mix of them differs from UH's own, and dorm and
    roommate households make students look poorer than their families."""
    public = (p["SCH"] == 2).to_numpy()
    ug = public & (p["SCHG"] == 15).to_numpy()
    gr = public & (p["SCHG"] == 16).to_numpy()
    home = (p["TYPEHUGQ"] == 1).to_numpy() & ~p["RELSHIPP"].isin((34, 35, 36)).to_numpy()
    counted = (undergraduates * share(ug, w, g) + graduates * share(gr, w, g)) / (undergraduates + graduates)
    return {"uh_counts": counted, "survey_counts": share(ug | gr, w, g),
            "not_dorms_or_roommates": share((ug | gr) & home, w, g)}


def medicaid_dollars(medicaid: dict) -> dict[str, float]:
    """The state's own dollars by survey group: it pays far less of the expansion adults than of the rest."""
    pct = medicaid["spending_by_group"]["percent"]
    regular, expansion = medicaid["federal_share"]["regular"], medicaid["federal_share"]["new_adult"]
    state = {
        "child": pct["child"] * (1 - regular),
        "disabled": pct["disabled"] * (1 - regular),
        "adult": pct["new_adult"] * (1 - expansion) + pct["other_adult"] * (1 - regular),
        "aged": pct["aged"] * (1 - regular),
    }
    total = sum(state.values())
    return {k: state[k] / total for k in MEDICAID_GROUPS}


def age_groups(p: pd.DataFrame) -> dict[str, np.ndarray]:
    """Everyone by Medicaid eligibility group, members or not."""
    age = p["AGEP"].to_numpy()
    disability = ((p["DIS"] == 1) | (p["SSIP"] > 0)).to_numpy()
    working = (age >= 19) & (age < 65)
    return {"child": age < 19, "disabled": working & disability, "adult": working & ~disability, "aged": age >= 65}


def qualify_not_reporting(p: pd.DataFrame, limits: dict[str, float]) -> dict[str, np.ndarray]:
    """By eligibility group: people under its income limit who do not report Medicaid."""
    groups = age_groups(p)
    member = (p["HINS4"] == 1).to_numpy()
    percent = p["pct_of_guideline"].to_numpy(float)          # a missing income compares False
    return {k: ~member & (percent <= limits[k]) & groups[k] for k in MEDICAID_GROUPS}


def medicaid_shares(p: pd.DataFrame, w: np.ndarray, g: np.ndarray, dollars: dict[str, float],
                    limits: dict[str, float], found: float) -> dict[tuple[str, str], np.ndarray]:
    """Keyed (money, missing members): the survey finds only part of the members, so the rest are taken to
    be like those found, or to be the people who qualify and do not report it."""
    groups = age_groups(p)
    member = (p["HINS4"] == 1).to_numpy()
    eligible = qualify_not_reporting(p, limits)
    reported = {k: share(member & groups[k], w, g) for k in MEDICAID_GROUPS}
    eligible_shares = {k: share(eligible[k], w, g) for k in MEDICAID_GROUPS}
    any_eligible = np.logical_or.reduce(list(eligible.values()))
    per_member = share(member, w, g)
    return {
        ("state_dollars", "like_reported"): sum(dollars[k] * reported[k] for k in MEDICAID_GROUPS),
        ("state_dollars", "eligible"): sum(dollars[k] * (found * reported[k] + (1 - found) * eligible_shares[k])
                                           for k in MEDICAID_GROUPS),
        ("per_member", "like_reported"): per_member,
        ("per_member", "eligible"): found * per_member + (1 - found) * share(any_eligible, w, g),
    }


def aged_outside(p: pd.DataFrame, w: np.ndarray, g: np.ndarray, dollars: dict[str, float]) -> np.ndarray:
    """Extreme case: all the money for people 65 and over pays for nursing homes."""
    groups = age_groups(p)
    member = (p["HINS4"] == 1).to_numpy()
    out = sum(dollars[k] * share(member & groups[k], w, g) for k in MEDICAID_GROUPS if k != "aged")
    out[OUTSIDE] += dollars["aged"]
    return out


def other_shares(person_weight: np.ndarray, person_group: np.ndarray, income: np.ndarray,
                 household_weight: np.ndarray, household_group: np.ndarray) -> np.ndarray:
    """The Congressional Budget Office's rule for spending no one in particular uses: half per person, half
    in proportion to income."""
    heads = share(np.ones(len(person_group), dtype=bool), person_weight, person_group)
    money = np.bincount(household_group, weights=np.clip(income, 0, None) * household_weight, minlength=6)
    return 0.5 * heads + 0.5 * money / money.sum()


def spread_lowest(vector: np.ndarray, lowest: float) -> np.ndarray:
    """Set the lowest fifth's share and give the difference to the other four in proportion."""
    out = np.array(vector, dtype=float)
    moved = out[0] - lowest
    out[1:OUTSIDE] *= 1 + moved / out[1:OUTSIDE].sum()
    out[0] = lowest
    return out


def cut_vector(dollars: dict[str, float], parts: dict[str, np.ndarray], scope: str) -> np.ndarray:
    """The same percentage off each program in scope, so each counts by its budget."""
    names = ["schools", "uh", "medicaid"] + (["other"] if scope == "every_line" else [])
    return sum(dollars[n] * parts[n] for n in names) / sum(dollars[n] for n in names)


class Uses(NamedTuple):
    """Every option of every part of the cut, under one ranking."""
    schools: dict
    uh: dict
    medicaid: dict
    aged_outside: np.ndarray
    other: np.ndarray


def uses(survey: Survey, ranking: str, inputs: dict, special: float, found: float,
         person_weight: str = "PWGTP", household_weight: str = "WGTP") -> Uses:
    """Rank and share under one set of weights, so replicates rerun the whole thing."""
    h, p = survey
    hw = np.clip(h[household_weight].to_numpy(float), 0, None)
    pw = np.clip(p[person_weight].to_numpy(float), 0, None)
    income = h["income"].to_numpy(float)
    hg = ranking_groups(income, h["NP"].to_numpy(float), hw, ranking)
    g = person_groups(p["hix"].to_numpy(), hg)
    counts = inputs["uh_students"]
    graduates = float(np.mean(list(counts["graduate"].values())))
    undergraduates = float(np.mean(list(counts["total"].values()))) - graduates
    dollars = medicaid_dollars(inputs["medicaid"])
    return Uses(
        schools=school_shares(p, pw, g, special),
        uh=uh_shares(p, pw, g, undergraduates, graduates),
        medicaid=medicaid_shares(p, pw, g, dollars, inputs["medicaid"]["income_limits"]["percent"], found),
        aged_outside=aged_outside(p, pw, g, dollars),
        other=other_shares(pw, g, income, hw, hg),
    )


def main_cut(u: Uses, dollars: dict[str, float], scope: str = "three") -> np.ndarray:
    """The cut with every choice at its main setting."""
    parts = {"schools": u.schools["equal"], "uh": u.uh["uh_counts"],
             "medicaid": u.medicaid["state_dollars", "like_reported"], "other": u.other}
    return cut_vector(dollars, parts, scope)


# --------------------------------------------------------------------------- who pays


def fifth_shares(amount: np.ndarray, group: np.ndarray, residents: float) -> np.ndarray:
    """Residents' dollars by fifth, scaled to their part of the tax; the rest is OUTSIDE."""
    total = np.bincount(group, weights=amount, minlength=5).astype(float)
    return np.append(total / total.sum() * residents, 1 - residents)


def capital_gains_households() -> tuple[pd.DataFrame, float]:
    """Tax year 2027 households under Act 24 with their income tax and the gains change in weighted dollars,
    and the nonresidents' gains revenue, scored as the capital gains step does its central case."""
    import forecast_cg_rate_options as cg
    from tax_modeler.config.tax_system_config import TaxCalculator, TaxSystemRegistry

    df = cg.project(cg.build_base(), TAX_YEAR)
    income = cg.income_with_gains(df, cg.anchor_factors(df, TAX_YEAR))
    scorer = cg.Scorer(df, TaxSystemRegistry.get_sb3125_cd2_system(TAX_YEAR), TaxCalculator())
    nltcg, _labels, _rows = cg.anchor_nltcg(df, TAX_YEAR, cg.TOP_SHARE_VARIANTS["central"])
    w = df["weight"].to_numpy(float)
    units = pd.DataFrame({
        "hh_id": df["hh_id"].astype(str).to_numpy(),
        "income": df["total_cash_income"].to_numpy(float),
        "weight": df["hh_weight"].to_numpy(float),
        "income_tax": scorer.tax(income, nltcg, cg.CAP_CURRENT) * w,
        "capital_gains": cg.score_option(scorer, income, nltcg, cg.OPTIONS["ordinary"], TAX_YEAR,
                                         behavioral=True) * w,
    })
    hh = units.groupby("hh_id").agg({"income": "sum", "weight": "first", "income_tax": "sum", "capital_gains": "sum"})

    acs = pd.read_csv(PUMS_5YR / "psam_h15.csv", usecols=["SERIALNO", "NP", "WGTP", "TYPEHUGQ"], engine="pyarrow")
    ranked = acs[(acs["TYPEHUGQ"] == 1) & (acs["NP"] > 0)]
    average = float(np.average(ranked["NP"], weights=ranked["WGTP"]))
    hh["persons"] = acs.set_index("SERIALNO")["NP"].reindex(hh.index)
    missing = hh.index[hh["persons"].isna()]
    if any(not str(i).startswith("SOI_SYNTH") for i in missing):
        raise SystemExit("households of the tax units are missing from the five-year household file")
    hh["persons"] = hh["persons"].fillna(average)

    nr = pd.read_csv(NONRESIDENT_CG)
    row = nr[(nr["tax_year"] == TAX_YEAR) & (nr["option"] == "ordinary") & (nr["kind"] == "behavioral")]
    return hh, float(row["central_M"].iloc[0])


def resident_income_tax_share() -> float:
    """Residents' part of Hawaiʻi income tax before credits, tax year 2023."""
    d = json.loads(DOTAX.read_text())
    resident = sum(c["tax_before_M"] for c in d["table_a8_resident_liability"]["classes"])
    return resident / (resident + d["table_17a_nonresident_liability"]["total"]["tax_before_M"])


# --------------------------------------------------------------------------- the rule


def verdict(mixes: pd.DataFrame, checks: pd.DataFrame) -> tuple[bool, list[str]]:
    """The rule set before the build. Extreme cases are reported but never decide it."""
    reasons = []
    plain = mixes[mixes["extreme"].fillna("") == ""]
    low = plain[~(plain["multiple"] >= PASS_MULTIPLE)]
    if len(low) or not len(plain):
        reasons.append(f"{len(low)} of {len(plain)} mixes have a multiple under {PASS_MULTIPLE}")
    c = checks.set_index("check")
    students = c.loc["K-12 students"]
    gap = students["survey"] / students["official"] - 1
    if not abs(gap) <= STUDENT_TOLERANCE:
        reasons.append(f"the survey's K-12 count is {100 * gap:+.1f}% from the official count")
    low_income = c.loc["low-income share of them"]
    points = low_income["survey"] - low_income["official"]
    if not abs(points) <= LOW_INCOME_TOLERANCE:
        reasons.append(f"the low-income share of students is {points:+.1f} points from the Department of Education's")
    return not reasons, reasons


# --------------------------------------------------------------------------- tables


def build_tables() -> dict[str, pd.DataFrame]:
    """Every output table from the survey files and the tax steps."""
    import state_tax_burden as stb
    from _forecast_common import silence_noise

    silence_noise()
    inputs = yaml.safe_load((DATA / "inputs.yaml").read_text())
    budget = pd.read_csv(DATA / "general_fund_fy2027.csv")
    dollars = budget.groupby("treatment")["amount"].sum().to_dict()
    special = float(budget.loc[budget["program_id"] == inputs["budget"]["special_education"], "amount"].sum()
                    / dollars["schools"])

    survey = load_survey(PUMS_5YR, inputs["poverty_guideline"], replicates=True)
    series = json.loads(CASELOADS.read_text())["series"][inputs["medicaid"]["members"]["series"]]
    official_members = float(np.mean([m["value"] for m in series if m["year"] in YEARS]))
    p = survey.persons
    pw = p["PWGTP"].to_numpy(float)
    survey_members = float(pw[(p["HINS4"] == 1).to_numpy()].sum())
    found = survey_members / official_members

    by_ranking = {r: uses(survey, r, inputs, special, found) for r in RANKINGS}

    # tax side
    hh24, weight24, _ = stb.build_households()
    income24 = hh24["income"].to_numpy(float)
    persons24 = hh24["persons"].to_numpy(float)
    get = {}
    for by in PASSED_ON:
        taxes, allocation = stb.allocate(hh24, weight24, passed_on_by=by)
        residents = float(allocation.set_index("line").loc["general_excise", "residents_share"])
        get[by] = (taxes["general_excise"].to_numpy(), residents)
    cg_hh, nonresident_M = capital_gains_households()
    resident_M = float(cg_hh["capital_gains"].sum()) / 1e6
    residents_of = {"income_tax": resident_income_tax_share(),
                    "capital_gains": resident_M / (resident_M + nonresident_M)}

    groups24 = {r: ranking_groups(income24, persons24, weight24, r) for r in RANKINGS}
    tax = {}
    for r in RANKINGS:
        for by, (amount, residents) in get.items():
            tax[r, "general_excise", by] = fifth_shares(amount * weight24, groups24[r], residents)
        g = ranking_groups(cg_hh["income"].to_numpy(float), cg_hh["persons"].to_numpy(float),
                           cg_hh["weight"].to_numpy(float), r)
        for item, residents in residents_of.items():
            tax[r, item] = fifth_shares(cg_hh[item].to_numpy(), g, residents)

    # sampling error, main choices
    reps = pd.read_parquet(PUMS_1YR / "psam_h15.parquet",
                           columns=["SERIALNO", *[f"WGTP{i}" for i in range(1, REPLICATES + 1)]])
    reps = reps.set_index("SERIALNO").loc[hh24["serialno"]].to_numpy(float).clip(min=0)
    margins = {}
    for r in RANKINGS:
        full_cut = main_cut(by_ranking[r], dollars)
        full_get = tax[r, "general_excise", "spending"]
        sq_cut, sq_get = np.zeros(6), np.zeros(6)
        for i in range(REPLICATES):
            u = uses(survey, r, inputs, special, found, f"PWGTP{i + 1}", f"WGTP{i + 1}")
            sq_cut += (main_cut(u, dollars) - full_cut) ** 2
            w = reps[:, i]
            g = ranking_groups(income24, persons24, w, r)
            sq_get += (fifth_shares(get["spending"][0] * w, g, get["spending"][1]) - full_get) ** 2
        margins[r, "even_cut"] = Z90 * np.sqrt(4 / REPLICATES * sq_cut)
        margins[r, "general_excise"] = Z90 * np.sqrt(4 / REPLICATES * sq_get)

    # table
    rows = []
    for r in RANKINGS:
        u, g = by_ranking[r], groups24[r]
        households = np.bincount(g, weights=weight24, minlength=5)[:5]
        income = np.bincount(g, weights=income24 * weight24, minlength=5)[:5]
        vectors = {
            "even_cut": main_cut(u, dollars),
            "schools": u.schools["equal"],
            "uh": u.uh["uh_counts"],
            "medicaid": u.medicaid["state_dollars", "like_reported"],
            "every_line": main_cut(u, dollars, "every_line"),
            "general_excise": tax[r, "general_excise", "spending"],
            "income_tax": tax[r, "income_tax"],
            "capital_gains": tax[r, "capital_gains"],
        }
        for item, (label, kind, who) in ITEMS.items():
            v = vectors[item]
            margin = margins.get((r, item))
            row = {"ranking": r, "item": item, "label": label, "kind": kind}
            row.update({f"share_{i + 1}": v[i] for i in range(5)})
            row.update({"share_outside": v[OUTSIDE], "outside_who": who})
            row.update({f"margin_{i + 1}": np.nan if margin is None else margin[i] for i in range(5)})
            row.update({f"usd_per_household_{i + 1}": v[i] * CUT_DOLLARS / households[i] for i in range(5)})
            row.update({f"pct_of_income_{i + 1}": 100 * v[i] * CUT_DOLLARS / income[i] for i in range(5)})
            rows.append(row)
    table = pd.DataFrame(rows)

    mixes = mix_rows(by_ranking, dollars, tax, found)

    checks = check_rows(survey, inputs, official_members)

    grouped = budget.groupby("treatment")["amount"].agg(["size", "sum"]).reindex(list(BUDGET_LABELS))
    budget_table = pd.DataFrame({"treatment": grouped.index, "programs": grouped["size"].to_numpy(),
                                 "amount_M": grouped["sum"].to_numpy() / 1e6,
                                 "share": grouped["sum"].to_numpy() / budget["amount"].sum(),
                                 "label": list(BUDGET_LABELS.values())})

    one_year = load_survey(PUMS_1YR, inputs["poverty_guideline"])
    single = []
    for r in RANKINGS:
        cut, ge = main_cut(by_ranking[r], dollars)[0], tax[r, "general_excise", "spending"][0]
        relative = np.hypot(margins[r, "even_cut"][0] / cut, margins[r, "general_excise"][0] / ge)
        single += [(f"multiple_{r}", cut / ge), (f"multiple_margin_{r}", cut / ge * relative),
                   (f"one_year_even_cut_{r}", main_cut(uses(one_year, r, inputs, special, found), dollars)[0])]
    missed = np.logical_or.reduce(list(
        qualify_not_reporting(p, inputs["medicaid"]["income_limits"]["percent"]).values()))
    lowest = [(f"medicaid_qualify_not_reporting_lowest_{r}",
               share(missed, pw, person_groups(p["hix"].to_numpy(), ranking_groups(
                   survey.households["income"].to_numpy(float), survey.households["NP"].to_numpy(float),
                   survey.households["WGTP"].to_numpy(float), r)))[0]) for r in RANKINGS]
    facts = pd.DataFrame([
        *single,
        ("capital_gains_raised_M", resident_M + nonresident_M),
        ("medicaid_members_found", found),
        ("special_education_share_of_schools", special),
        ("general_excise_residents_share", get["spending"][1]),
        ("income_tax_residents_share", residents_of["income_tax"]),
        ("capital_gains_residents_share", residents_of["capital_gains"]),
        ("medicaid_qualify_not_reporting", float(pw[missed].sum())),
        *lowest,
    ], columns=["name", "value"])
    return {"table": table, "mixes": mixes, "checks": checks, "budget": budget_table, "facts": facts}


def mix_rows(by_ranking: dict, dollars: dict, tax: dict, found: float) -> pd.DataFrame:
    """Every combination of choices, then each extreme case with the other choices at their main setting."""
    def row(ranking, scope, schools, uh, money, missing, passed_on, extreme, cut):
        ge = tax[ranking, "general_excise", passed_on]
        return {"ranking": ranking, "scope": scope, "schools": schools, "uh": uh, "medicaid_money": money,
                "missing_members": missing, "passed_on_by": passed_on, "extreme": extreme, "cut_lowest": cut[0],
                "tax_lowest": ge[0], "multiple": cut[0] / ge[0], "cut_top": cut[4], "tax_top": ge[4]}

    rows = []
    for r, scope, schools, uh, money, missing, by in itertools.product(
            RANKINGS, SCOPES, SCHOOLS, UH, MONEY, MISSING, PASSED_ON):
        u = by_ranking[r]
        parts = {"schools": u.schools[schools], "uh": u.uh[uh], "medicaid": u.medicaid[money, missing],
                 "other": u.other}
        rows.append(row(r, scope, schools, uh, money, missing, by, "", cut_vector(dollars, parts, scope)))
    for extreme, r, scope, schools, by in itertools.product(EXTREMES, RANKINGS, SCOPES, SCHOOLS, PASSED_ON):
        u = by_ranking[r]
        college, medicaid = u.uh["uh_counts"], u.medicaid["state_dollars", "like_reported"]
        if extreme in ("no_uh_student", "all_three"):
            college = spread_lowest(college, 0.0)
        if extreme in ("aged_in_nursing_homes", "all_three"):
            medicaid = u.aged_outside
        if extreme in ("no_missing_member", "all_three"):
            medicaid = spread_lowest(medicaid, medicaid[0] * found)
        parts = {"schools": u.schools[schools], "uh": college, "medicaid": medicaid, "other": u.other}
        rows.append(row(r, scope, schools, "uh_counts", "state_dollars", "like_reported", by, extreme,
                        cut_vector(dollars, parts, scope)))
    return pd.DataFrame(rows)


def check_rows(survey: Survey, inputs: dict, official_members: float) -> pd.DataFrame:
    """The survey against counts kept by the agencies that run each program."""
    p = survey.persons
    w = p["PWGTP"].to_numpy(float)
    students = k12(p)
    poor = ((p["FS"] == 1) | (p["HINS4"] == 1)).to_numpy()
    college = ((p["SCH"] == 2) & p["SCHG"].isin((15, 16))).to_numpy()
    enrollment = yaml.safe_load(SCHOOL_INPUTS.read_text())["school_enrollment"]["total"]
    rows = [
        ("K-12 students", w[students].sum(), np.mean([enrollment[y] for y in YEARS]),
         "kindergarten to grade 12; official is the average of fall 2020 to 2024 and includes preschool"),
        ("low-income share of them", 100 * w[students & poor].sum() / w[students].sum(),
         inputs["school_students"]["low_income"]["percent"],
         "percent; survey is on SNAP or own Medicaid, official is economically disadvantaged, 2024-25"),
        ("Medicaid members", w[(p["HINS4"] == 1).to_numpy()].sum(), official_members,
         "official is the average month of 2020 to 2024, Medicaid and CHIP"),
        ("public college students", w[college].sum(), np.mean([inputs["uh_students"]["total"][y] for y in YEARS]),
         "official is UH fall headcount, 2020 to 2024"),
    ]
    out = pd.DataFrame(rows, columns=["check", "survey", "official", "note"])
    out.insert(3, "difference", out["survey"] - out["official"])
    return out


# --------------------------------------------------------------------------- summary


def _md(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _share_table(table: pd.DataFrame, ranking: str, items: tuple[str, ...]) -> str:
    t = table[table["ranking"] == ranking].set_index("item")
    rows = [[t.loc[i, "label"], *[f"{100 * t.loc[i, f'share_{k}']:.1f}" for k in range(1, 6)],
             f"{100 * t.loc[i, 'share_outside']:.1f} ({t.loc[i, 'outside_who']})"] for i in items]
    return _md(["Percent of the total", *FIFTHS, "Outside the fifths"], rows)


def summary_md(tables: dict[str, pd.DataFrame]) -> str:
    """The summary from the committed tables alone, so a test can rebuild it."""
    table, mixes, checks, budget = (tables[k] for k in ("table", "mixes", "checks", "budget"))
    facts = tables["facts"].set_index("name")["value"]
    passed, reasons = verdict(mixes, checks)
    extreme = mixes["extreme"].fillna("")
    plain = mixes[extreme == ""]
    head = ("even_cut", "general_excise", "income_tax", "capital_gains")

    out = [
        "# Cuts or taxes: who carries $100 million",
        "Generated by `analyses/cuts_or_taxes.py`; do not edit by hand. The method is in "
        "`CUTS_OR_TAXES_METHODOLOGY.md`.",
        "## Result",
        f"**{'Pass' if passed else 'Stop'}.** The lowest fifth's share of an even cut is "
        f"{facts['multiple_people']:.2f} times its share of the general excise tax (plus or minus "
        f"{facts['multiple_margin_people']:.2f}, 90% margin of sampling error), or {facts['multiple_households']:.2f} "
        f"times (plus or minus {facts['multiple_margin_households']:.2f}) with {RANKING_WORDS['households']}. Over the "
        f"{len(plain)} mixes of choices it runs from {plain['multiple'].min():.2f} to {plain['multiple'].max():.2f}; "
        f"the rule asks for at least {PASS_MULTIPLE:.1f} in every one.",
    ]
    if reasons:
        out.append("\n".join(f"- {r}" for r in reasons))
    out += [
        f"Taxing capital gains as ordinary income raises ${facts['capital_gains_raised_M']:.0f} million in tax year "
        f"{TAX_YEAR}, residents and nonresidents together.",
        "## Who loses and who pays",
        f"With {RANKING_WORDS['people']}.",
        _share_table(table, "people", head),
        "## Per $100 million",
    ]
    t = table[table["ranking"] == "people"].set_index("item")
    by_household = table[table["ranking"] == "households"].set_index("item")
    out.append(_md(
        ["", "Lowest fifth, dollars per household", "Lowest fifth, percent of income",
         "Top fifth, dollars per household", "Top fifth, percent of income"],
        [[t.loc[i, "label"], f"{t.loc[i, 'usd_per_household_1']:,.0f}", f"{t.loc[i, 'pct_of_income_1']:.2f}",
          f"{t.loc[i, 'usd_per_household_5']:,.0f}", f"{t.loc[i, 'pct_of_income_5']:.2f}"] for i in head]))
    out += [
        "## The parts of the cut",
        _share_table(table, "people", ("schools", "uh", "medicaid", "even_cut", "every_line")),
        "## The other ranking",
        f"With {RANKING_WORDS['households']}.",
        _share_table(table, "households", head),
        "## Mixes and extreme cases",
        _md(["Ranking", "What is cut", "Mixes", "Lowest multiple", "Highest multiple"],
            [[f"{r.capitalize()} ranked", SCOPE_WORDS[s], str(len(m)), f"{m['multiple'].min():.2f}",
              f"{m['multiple'].max():.2f}"]
             for r in RANKINGS for s in SCOPES
             for m in [plain[(plain["ranking"] == r) & (plain["scope"] == s)]]]),
        "Extreme cases do not decide the result. With the other choices at their main setting:",
    ]
    main = mixes[(extreme != "") & (mixes["schools"] == "equal") & (mixes["passed_on_by"] == "spending")]
    out.append(_md(
        ["Extreme case", *[f"{r.capitalize()} ranked: {SCOPE_WORDS[s]}" for r in RANKINGS for s in SCOPES]],
        [[EXTREME_WORDS[name], *[f"{main[(main['extreme'] == name) & (main['ranking'] == r) & (main['scope'] == s)]['multiple'].iloc[0]:.2f}"
                  for r in RANKINGS for s in SCOPES]] for name in EXTREMES]))
    low = mixes[(extreme != "") & (mixes["multiple"].round(2) <= PASS_MULTIPLE)]
    if len(low):
        out.append(f"{len(low)} of the {(extreme != '').sum()} extreme cases come to {PASS_MULTIPLE:.2f} or less, to two "
                   "decimals:")
        out.append("\n".join(
            f"- {EXTREME_WORDS[m.extreme]}; {m.ranking} ranked; {SCOPE_WORDS[m.scope]}{SCHOOL_WORDS[m.schools]}"
            f"{PASSED_ON_WORDS[m.passed_on_by]}: {m.multiple:.2f}" for m in low.itertuples()))
    else:
        out.append(f"All {(extreme != '').sum()} extreme cases stay above {PASS_MULTIPLE:.2f}.")
    out += [
        "## Survey checks",
        _md(["Check", "Survey", "Official", "Difference", "Note"],
            [[c.check, *[f"{v:,.0f}" if c.official >= 1000 else f"{v:.1f}" for v in (c.survey, c.official, c.difference)],
              c.note] for c in checks.itertuples()]),
        "The one-year 2024 file puts "
        f"{100 * facts['one_year_even_cut_people']:.1f}% of the even cut on the lowest fifth, against "
        f"{100 * t.loc['even_cut', 'share_1']:.1f}% above; with households ranked, "
        f"{100 * facts['one_year_even_cut_households']:.1f}% against {100 * by_household.loc['even_cut', 'share_1']:.1f}%.",
        f"{facts['medicaid_qualify_not_reporting']:,.0f} people qualify for Medicaid by their income against "
        "Hawaiʻi's poverty guideline and do not report it; the lowest fifth holds "
        f"{100 * facts['medicaid_qualify_not_reporting_lowest_people']:.1f}% of them with people ranked and "
        f"{100 * facts['medicaid_qualify_not_reporting_lowest_households']:.1f}% with households ranked.",
        "## Budget",
        "FY2027 general fund operating budget.",
        _md(["", "Programs", "Million dollars", "Percent"],
            [[b.label, str(b.programs), f"{b.amount_M:,.1f}", f"{100 * b.share:.1f}"] for b in budget.itertuples()]),
    ]
    return "\n\n".join(out) + "\n"


# --------------------------------------------------------------------------- run


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    tables = build_tables()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        # ten digits: six would save a multiple of 1.999996 as 2, which passes the rule
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
    # read back, so the summary and the verdict are exactly what the committed files give
    tables = {name: pd.read_csv(OUT / f"{name}.csv") for name in tables}
    (OUT / "summary.md").write_text(summary_md(tables), encoding="utf-8")

    for r in RANKINGS:
        print(f"\n{RANKING_WORDS[r]}")
        print(_share_table(tables["table"], r, tuple(ITEMS)))
    passed, reasons = verdict(tables["mixes"], tables["checks"])
    facts = tables["facts"].set_index("name")["value"]
    for r in RANKINGS:
        print(f"\nmultiple, {r} ranked: {facts[f'multiple_{r}']:.2f} +/- {facts[f'multiple_margin_{r}']:.2f}")
    print("PASS" if passed else "STOP: " + "; ".join(reasons))
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
