#!/usr/bin/env python3
"""Assemble the data behind the tax receipt page (site/tax-receipt/).

    .venv/bin/python scripts/build_tax_receipt_data.py \
        --budget-csv ~/BudgetPrimerFinal/data/processed/budget_allocations_fy2027_post_veto.csv

Writes site/data/tax-receipt/receipt.json, the one file the page reads. Nothing here is a new
estimate; it gathers figures other steps already produce:

* income tax: the simulator's current law for the tax year, its food/excise and dependent care
  tables and the federal EITC parameters (site/data/tax-simulator/population.json), so the page
  computes a household's own income tax with the simulator's kernel;
* every other state tax: each tax as a share of income by income group, from
  runs/state_tax_burden/by_group.csv (analyses/state_tax_burden.py; FY2025 collections on 2024
  incomes), which the page reads at the household's income;
* spending: the general fund operating budget, rolled up into the lines in
  scripts/tax_receipt_lines.json. The budget file is BudgetPrimerFinal's parse of the enacted
  budget, in another repository, so the rolled-up lines are stored in the output (with the
  file's SHA-256) and the page never needs that repository;
* general fund tax revenue: the Council on Revenues' latest line items
  (state_revenue/data/cor_line_forecasts.json);
* tax breaks: what three provisions cost in the tax year, each from the page that publishes it.

Not on the chain: publish.py does not run it. Rerun it when the budget, the Council's forecast,
the simulator data or the burden run changes, then `python scripts/build_site.py`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SITE_DATA = REPO / "site" / "data"
OUT = SITE_DATA / "tax-receipt"
LINES = Path(__file__).resolve().parent / "tax_receipt_lines.json"
COR = REPO / "packages" / "state_revenue" / "src" / "state_revenue" / "data" / "cor_line_forecasts.json"
BURDEN = REPO / "runs" / "state_tax_burden"

TAX_YEAR = 2027
FISCAL_YEAR = 2027
GENERAL_FUND = "A"   # the budget's means-of-financing code for general funds

#: Taxes other than the income tax, as the burden run names them -> (label, where the money goes).
#: "general" taxes are spread over the general fund's spending; the rest are shown as their own
#: lines because the law sends them elsewhere.
OTHER_TAXES = {
    "general_excise": ("General excise tax", "general"),
    "transient_accommodations": ("Hotel room tax", "general"),
    "public_service_companies": ("Utility tax", "general"),
    "tobacco": ("Cigarette and tobacco tax", "general"),
    "liquor": ("Liquor tax", "general"),
    "county_surcharge": ("County surcharge on the general excise tax", "county"),
    "fuel": ("Fuel tax", "highway"),
    "unemployment": ("Unemployment insurance contributions", "unemployment"),
}
DEDICATED = {
    "county": ("Your county", "The half-percent surcharge collected with the general excise tax goes to the "
               "counties, in Honolulu for rail"),
    "highway": ("State highways", "The fuel tax goes to the State Highway Fund"),
    "unemployment": ("Unemployment insurance", "Employers’ contributions go to the fund that pays "
                     "unemployment benefits"),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                         text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "scripts/build_tax_receipt_data.py",
                            "scripts/tax_receipt_lines.json"], cwd=REPO, capture_output=True,
                           text=True, check=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def spending(budget_csv: Path) -> dict:
    """The general fund operating budget by receipt line."""
    spec = json.loads(LINES.read_text())["lines"]
    totals = {ln["key"]: 0.0 for ln in spec}
    rest = next(ln["key"] for ln in spec if ln.get("rest"))

    def line_of(program: str) -> str:
        for ln in spec:
            if program in ln.get("except", ()):
                continue
            if program in ln.get("programs", ()) or any(program.startswith(p) for p in ln.get("prefixes", ())):
                return ln["key"]
        return rest

    seen = set()
    with budget_csv.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["fund_type"] != GENERAL_FUND or r["is_capital"] != "False":
                continue
            if int(float(r["fiscal_year"])) != FISCAL_YEAR:
                raise SystemExit(f"{budget_csv} holds fiscal year {r['fiscal_year']}, not {FISCAL_YEAR}")
            totals[line_of(r["program_id"])] += float(r["amount"])
            seen.add(r["program_id"])
    for ln in spec:   # a renamed program ID would silently fall into the rest
        for p in ln.get("programs", ()):
            if p not in seen:
                raise SystemExit(f"tax_receipt_lines.json names program {p}, which the budget file lacks")
    total = sum(totals.values())
    lines = [{"key": ln["key"], "label": ln["label"], "note": ln["note"], "amount": round(totals[ln["key"]]),
              "share": totals[ln["key"]] / total} for ln in spec]
    lines.sort(key=lambda ln: -ln["amount"])
    return {"fiscal_year": FISCAL_YEAR, "total": round(total), "lines": lines,
            "source_file": budget_csv.name, "source_sha256": _sha(budget_csv)}


def revenue() -> dict:
    """General fund tax revenue for the fiscal year, the Council on Revenues' latest meeting."""
    meetings = json.loads(COR.read_text())["meetings"]
    latest = max((m for m in meetings if str(FISCAL_YEAR) in m["estimates"]), key=lambda m: m["meeting"])
    est = latest["estimates"][str(FISCAL_YEAR)]
    return {"fiscal_year": FISCAL_YEAR, "meeting": latest["meeting"], "url": latest["url"],
            "total": est["total"] * 1000,
            "by_line": {k: v * 1000 for k, v in est.items() if k != "total"}}


def other_taxes() -> dict:
    """Each non-income tax as a share of income, by income group (the burden run)."""
    path = BURDEN / "by_group.csv"
    if not path.exists():
        raise SystemExit(f"{path.relative_to(REPO)} is missing; run analyses/state_tax_burden.py first")
    manifest = json.loads((BURDEN / "manifest.json").read_text())
    groups = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["group"] == "All households":
                continue
            missing = [k for k in OTHER_TAXES if f"{k}_share_of_income" not in r]
            if missing:
                raise SystemExit(f"by_group.csv has no column for {missing}")
            groups.append({"group": r["group"], "mean_income": float(r["mean_income"]),
                           "share": {k: float(r[f"{k}_share_of_income"]) for k in OTHER_TAXES}})
    return {"basis": "FY2025 collections on 2024 household incomes",
            "run_git_sha": manifest.get("git_sha"), "run_created_at": manifest.get("created_at"),
            "taxes": {k: {"label": lab, "goes_to": to} for k, (lab, to) in OTHER_TAXES.items()},
            "dedicated": {k: {"label": lab, "note": note} for k, (lab, note) in DEDICATED.items()},
            "groups": groups}


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def tax_breaks() -> list[dict]:
    """What three provisions cost in the tax year, from the pages that publish them."""
    cg = next(r for r in _rows(SITE_DATA / "capital-gains" / "revenue_by_year.csv")
              if int(r["tax_year"]) == TAX_YEAR and r["option"] == "ordinary" and r["top_share"] == "central"
              and r["law"] == "act24")
    wf = next(r for r in _rows(SITE_DATA / "working-family-credits" / "revenue_by_year.csv")
              if int(r["tax_year"]) == TAX_YEAR)
    a24 = next(r for r in _rows(SITE_DATA / "act-24" / "fiscal_by_scenario.csv")
               if int(r["tax_year"]) == TAX_YEAR and r["scenario"] == "MID")
    return [
        {"key": "capital_gains", "label": "Lower tax rate on capital gains",
         "note": "Profits from selling investments are taxed at no more than 7.25 percent, below the rates on "
                 "wages at higher incomes. This is what taxing them like wages would raise, before any change "
                 "in behavior.",
         "cost": float(cg["static_M"]) * 1e6, "page": "capital-gains"},
        {"key": "renewable_energy", "label": "Renewable energy tax credit",
         "note": "The credit for solar and other systems, after the cap Act 24 put on it.",
         "cost": float(a24["reec_scen_state_cost_$M"]) * 1e6, "page": "act-24"},
        {"key": "working_families", "label": "Credits for working families",
         "note": "The earned income, food/excise and dependent care credits, which go mostly to low- and "
                 "middle-income households.",
         "cost": (float(wf["eitc_expanded_$M"]) + float(wf["food_expanded_$M"])
                  + float(wf["cdcc_expanded_$M"])) * 1e6, "page": "working-family-credits"},
    ]


def income_tax() -> dict:
    """The simulator's current law and credit tables for the tax year."""
    meta = json.loads((SITE_DATA / "tax-simulator" / "population.json").read_text())
    y = str(TAX_YEAR)
    system = meta["current_law"][y]
    return {"tax_year": TAX_YEAR, "system": system,
            "food_excise": {str(system["credit_year"]): meta["food_excise"][str(system["credit_year"])]},
            "federal_eitc": meta["credits"]["federal_eitc"][y],
            "eitc_percent": meta["credits"]["current_law"]["eitc_percent"][y],
            "model_version": meta["model_version"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget-csv", type=Path, required=True,
                    help=f"BudgetPrimerFinal's budget_allocations_fy{FISCAL_YEAR}_post_veto.csv")
    args = ap.parse_args()
    out = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "income_tax": income_tax(),
        "other_taxes": other_taxes(),
        "spending": spending(args.budget_csv.expanduser()),
        "revenue": revenue(),
        "tax_breaks": tax_breaks(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "receipt.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {(OUT / 'receipt.json').relative_to(REPO)}")


if __name__ == "__main__":
    main()
