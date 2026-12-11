#!/usr/bin/env python3
"""Assemble the data behind the "Can I afford to stay?" page (site/afford/).

    .venv/bin/python scripts/build_afford_data.py --cost-of-living ~/Cost-of-Living-Tracker

Writes site/data/afford/afford.json, which the page reads with site/data/tax-receipt/receipt.json
(the state income tax law and the state taxes built into prices). It gathers:

* federal income tax, child tax credit and payroll tax parameters, SNAP's Hawaiʻi tables and the
  Hawaiʻi poverty guideline for the year, exported from ``tax_modeler`` so the page's ports of
  those functions use the model's own numbers; ``checks`` holds the Python functions' answers for a
  grid of households, which tests/simulator/afford.test.mjs holds the page's arithmetic to;
* rent by county and bedrooms, and the weekly grocery basket by county, from the
  Cost-of-Living-Tracker repository's published files (their SHA-256 is recorded);
* what Hawaiʻi families who pay for child care report paying per child (CPS ASEC, the care
  credit's donor table);
* what the average U.S. household spends on utilities, transportation, health care and household
  needs (BLS Consumer Expenditure Survey, the GET incidence model's input).

Not on the chain. Rerun when any of those change, then `python scripts/build_site.py`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tax_modeler.benefits._fpl import hawaii_fpl
from tax_modeler.benefits.medicaid_hi_quest import MedicaidParameters
from tax_modeler.benefits.snap import _compute_household_snap, hawaii_snap_parameters
from tax_modeler.credits.ctc import calculate_ctc, ctc_parameters_for_year
from tax_modeler.liability.federal import _federal_parameters_for_year, federal_tax_before_credits

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "site" / "data" / "afford"
DATA = REPO / "packages" / "tax_modeler" / "src" / "tax_modeler" / "data"

TAX_YEAR = 2027
STATUSES = ("single", "married_filing_jointly", "head_of_household")
COUNTIES = {"Honolulu": "Honolulu (Oʻahu)", "Hawaii": "Hawaiʻi Island", "Maui": "Maui County", "Kauai": "Kauaʻi"}

#: Social Security (6.2% to the wage base) and Medicare (1.45%), the employee's side. The wage
#: base is the Social Security Administration's for 2027, announced October 14, 2026.
PAYROLL = {"social_security_rate": 0.062, "social_security_wage_base": 192_300, "medicare_rate": 0.0145,
           "wage_base_year": 2027}
#: Hawaiʻi's Prepaid Health Care Act (HRS §393-13) limits what a worker pays toward their own
#: coverage to half the premium and no more than 1.5 percent of wages. Dependents' coverage is extra
#: and is not in this figure.
HEALTH_PREMIUM_SHARE = 0.015
#: People in the survey's average household (BLS, 2024 tables). The page scales the averages by the square root of
#: household size over this, the usual equivalence scale: a second person adds less than the first.
CEX_HOUSEHOLD_SIZE = 2.5
#: Consumer Expenditure Survey items behind each "other basics" line.
CEX_GROUPS = {
    "utilities": ["UTILS"],
    "transportation": ["GASFUEL", "CAREPAIR", "VEHPURCH"],
    "health": ["MEDSERVS"],
    "household": ["APPAREL", "HHFURNSH", "HKPGSUPP", "PERSCARE", "HHOPER"],
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                         text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "scripts/build_afford_data.py", "packages"],
                           cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def federal() -> dict:
    sd, brackets = _federal_parameters_for_year(TAX_YEAR, extrapolate=True)
    ctc = ctc_parameters_for_year(TAX_YEAR, extrapolate=True)
    return {
        "tax_year": TAX_YEAR,
        "extrapolated": "2026 amounts (Rev. Proc. 2025-32) raised by the model's inflation assumption",
        "standard_deduction": {s: float(sd[s]) for s in STATUSES},
        "brackets": {s: [[None if math.isinf(u) else float(u), r] for u, r in brackets[s]] for s in STATUSES},
        "ctc": {"max_credit_per_child": ctc.max_credit_per_child,
                "refundable_limit_per_child": ctc.refundable_limit_per_child,
                "phaseout_threshold_single": ctc.phaseout_threshold_single,
                "phaseout_threshold_joint": ctc.phaseout_threshold_joint,
                "phaseout_rate": ctc.phaseout_rate,
                "earned_income_threshold": ctc.earned_income_threshold,
                "actc_earned_income_rate": ctc.actc_earned_income_rate},
        "payroll": PAYROLL,
    }


def snap() -> dict:
    p = hawaii_snap_parameters(TAX_YEAR)
    sizes = range(1, 9)
    return {"fiscal_year": p.fiscal_year,
            "allotments": [p.max_benefit_by_size[k] for k in sizes],
            "allotment_extra": p.max_benefit_increment_per_extra_person,
            "gross_limit": [p.gross_income_limit_by_size[k] for k in sizes],
            "gross_limit_extra": p.gross_income_increment_per_extra_person,
            "standard_deduction": [p.standard_deduction_by_size[k] for k in range(1, 7)],
            "earnings_deduction_rate": p.earnings_deduction_rate,
            "benefit_reduction_rate": p.benefit_reduction_rate,
            "min_benefit": p.min_benefit, "min_benefit_max_size": p.min_benefit_max_size}


def poverty() -> dict:
    by_size = [hawaii_fpl(TAX_YEAR, household_size=k) for k in range(1, 9)]
    return {"year": TAX_YEAR, "by_size": by_size,
            "extra": hawaii_fpl(TAX_YEAR, household_size=9) - by_size[-1],
            "projected": "the 2025 guideline raised 2.3 percent a year"}


def rent(col: Path) -> dict:
    path = col / "data" / "dashboard.json"
    d = json.loads(path.read_text())
    return {"by_county": {c: d[c]["bedroomRent"] for c in COUNTIES},
            "period": d["_meta"]["blsRentPeriod"],
            "source_file": "Cost-of-Living-Tracker/data/dashboard.json", "source_sha256": _sha(path)}


def groceries(col: Path) -> dict:
    est = col / "pipelines" / "grocery" / "data" / "output" / "household_estimates.csv"
    scales = json.loads((col / "pipelines" / "grocery" / "config" / "household_scales.json").read_text())
    weekly, date = {}, None
    with est.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["household_type"] == "two_adults_two_children":   # the reference family: the whole basket
                weekly[r["county"].capitalize()] = float(r["household_cost_with_tax"])
                date = r["date"]
    sh = scales["individual_shares"]
    man, woman = sh["adult_male_19_50"]["share_of_reference"], sh["adult_female_19_50"]["share_of_reference"]
    child = (sh["child_6_8"]["share_of_reference"] + sh["child_9_11"]["share_of_reference"]) / 2
    mult = scales["household_size_multipliers"]
    return {"weekly_by_county": {c: weekly[c] for c in COUNTIES}, "date": date,
            "share": {"one_adult": (man + woman) / 2, "two_adults": man + woman, "child": child},
            "size_multiplier": [mult[k] for k in ("1", "2", "3", "4", "5", "6", "7_plus")],
            "source_file": "Cost-of-Living-Tracker/pipelines/grocery/data/output/household_estimates.csv",
            "source_sha256": _sha(est)}


def childcare() -> dict:
    """What families who pay for care report paying per child under 13, in the latest year's dollars."""
    fam = pd.read_parquet(DATA / "cps_donor" / "cps_asec_hawaii_care_families.parquet")
    meta = json.loads((DATA / "cps_donor" / "cps_care_donors.json").read_text())
    cpi = meta["cpi_u_annual_average"]
    latest = max(cpi)
    pay = fam[fam["expense"] > 0]
    per_child = float(np.average(pay["expense"] / pay["n13"], weights=pay["weight"]))
    per_child *= cpi[latest] / cpi[str(meta["dollar_year"])]
    return {"monthly_per_child": per_child / 12, "families_paying": int(len(pay)), "families": int(len(fam)),
            "dollar_year": int(latest)}


def cex() -> dict:
    """What the average U.S. household spends a year on each "other basics" line. The same figure at every
    income: what lower-income households spend is held down by what they can afford, so it cannot measure need."""
    d = json.loads((DATA / "excise" / "cex_income_deciles.json").read_text())
    year = max(d["years"])
    y = d["years"][year]
    return {"year": int(year), "items": CEX_GROUPS, "average_household_size": CEX_HOUSEHOLD_SIZE,
            "annual": {g: sum(y[it]["all"] for it in items) for g, items in CEX_GROUPS.items()}}


def checks() -> list[dict]:
    """The Python functions' answers for a grid of households (the page's ports must match)."""
    p = hawaii_snap_parameters(TAX_YEAR)
    out = []
    for fs, adults in (("single", 1), ("head_of_household", 1), ("married_filing_jointly", 2)):
        for children in ((0,) if fs == "single" else (0, 1, 2, 4) if adults == 2 else (1, 3)):
            for wages in (0, 9_000, 18_000, 31_000, 47_500, 64_000, 98_000, 150_000, 240_000, 420_000, 505_500):
                before = float(federal_tax_before_credits(wages, fs, tax_year=TAX_YEAR, extrapolate=True)[0])
                unit = {"filing_status": fs, "income": wages, "earned_income": wages,
                        "dependents": [{"age": 6, "relationship": 25, "citizenship": "1"}] * children}   # own child, born in the US
                ctc = calculate_ctc(unit, TAX_YEAR, extrapolate=True)
                assert ctc["qualifying_children"] == children, ctc
                out.append({"fs": fs, "adults": adults, "children": children, "wages": wages,
                            "federal_before_credits": before, "ctc_nonrefundable": ctc["ctc_nonrefundable"],
                            "ctc_refundable": ctc["ctc_refundable"],
                            "snap": _compute_household_snap(wages / 12, wages / 12, adults + children, p)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cost-of-living", type=Path, required=True, help="a checkout of Cost-of-Living-Tracker")
    args = ap.parse_args()
    col = args.cost_of_living.expanduser()
    med = MedicaidParameters()
    out = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "tax_year": TAX_YEAR,
        "counties": COUNTIES,
        "federal": federal(),
        "snap": snap(),
        "fpl": poverty(),
        "medicaid": {"adult_cap": med.adult_expansion_fpl_cap, "child_cap": med.child_fpl_cap},
        "rent": rent(col),
        "groceries": groceries(col),
        "childcare": childcare(),
        "health": {"premium_share_of_wages": HEALTH_PREMIUM_SHARE},
        "cex": cex(),
        "checks": checks(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "afford.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {(OUT / 'afford.json').relative_to(REPO)}")


if __name__ == "__main__":
    main()
