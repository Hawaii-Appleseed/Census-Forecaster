#!/usr/bin/env python3
"""Every state tax at once: what resident households pay, by income.

    .venv/bin/python analyses/state_tax_burden.py

The households are the GET incidence analysis's (2024 one-year ACS through the working-family
credits step, one row per household). Each tax collected in FY2025 (DOTAX Annual Report, Table
1.8; ``state_revenue``) is split into the part resident households bear and the rest (visitors,
owners outside Hawaiʻi, government, exports), and the residents' part is placed on households by
what they buy or earn:

* individual income tax: each household's own tax before credits under 2024 law, less the
  refundable earned income and food/excise credits at the take-up the working-family step fits.
  Its level is too high (``income_tax_benchmark.csv``);
* general excise tax and county surcharge: the tax in households' own purchases
  (``tax_modeler.excise.get_incidence``, BEA level), plus the tax businesses pay on inputs and
  investment and pass on, residents' share from the input-output table
  (``state_revenue.general_excise``), spread by total spending;
* transient accommodations, public service company (utilities) and liquor taxes: the same split,
  the direct part by the household's spending on what is taxed (recreation, utilities, alcohol),
  the passed-on part by total spending;
* fuel tax: residents' own gasoline (BEA) at the highway tax per pump dollar, visitors' gasoline
  (HTA) left off, the rest (businesses' and government's fuel) passed on like the GET;
* cigarette and tobacco tax: all residents, by tobacco spending;
* unemployment contributions: paid by employers, borne by workers as lower wages (the usual
  assumption), by each tax unit's earnings up to the taxable wage base.

Corporate income, estate, insurance premiums, conveyance, banks, motor and rental vehicle and
environmental response taxes are not placed (``coverage.csv`` gives their size).

Outputs (runs/state_tax_burden/):

* ``by_group.csv``: tax per household and as a share of income, by tax and income group
  (fifths, and the top fifth split 80-95, 95-99, top 1%).
* ``allocation.csv``: each tax's FY2025 collections, the residents' share and how it is placed.
* ``coverage.csv``: what is placed, what is not.
* ``sensitivity.csv``: each group's total share of income under other choices.
* ``fuel_split.csv``: highway fuel by buyer.
* ``income_tax_benchmark.csv``: these households' 2023 tax before credits against the Department of
  Taxation's resident returns, by AGI class.

Static, 2024 incomes against FY2025 collections; standard errors are not computed. See
STATE_TAX_BURDEN_METHODOLOGY.md.
"""
from __future__ import annotations

import argparse
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "chain"))
sys.path.insert(0, str(REPO / "analyses"))

RUN_NAME = "state_tax_burden"
YEAR = 2024
FISCAL_YEAR = 2025
GROUPS = ("Lowest 20%", "Second 20%", "Middle 20%", "Fourth 20%", "Next 15%", "Next 4%", "Top 1%")
EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99, 1.0)
#: Taxable wage base for unemployment contributions, calendar 2024, per worker (DLIR's 2024 rate
#: schedule notice). A joint return is taken as two earners, each capped.
UI_WAGE_BASE = 59_100
#: Highway fuels: what drivers buy at the pump.
HIGHWAY = ("gasoline", "diesel_highway")
#: Ledger lines not placed on households, with why.
NOT_PLACED = {
    "corporate_income": "borne by shareholders and owners, many outside Hawaii; no household data",
    "estate": "a few estates a year",
    "insurance_premiums": "passed into premiums; no split between households and businesses",
    "conveyance": "sellers and buyers of property, many not resident households",
    "motor_vehicle": "registration and weight; no split between household and fleet vehicles",
    "rental_vehicle": "mostly visitors' rentals; no residents' share measured",
    "environmental_response": "a barrel tax spread through every petroleum use",
}


# --------------------------------------------------------------------------- households


def net_income_tax(units: pd.DataFrame, credits: np.ndarray | pd.Series) -> pd.Series:
    """Income tax less the refundable credits claimed. It starts from the tax before credits because
    ``hi_tax_liability`` is already net of the food/excise credit, which would then count twice."""
    return units["hi_tax_before_credits"] - credits


def income_tax_benchmark(units: pd.DataFrame, classes: list[dict]) -> pd.DataFrame:
    """Tax units and their tax before credits against the Department's resident returns, by Hawaiʻi AGI
    class (``classes``: DOTAX Table A-8 as ``dotax_base.load_indinc`` returns it)."""
    agi, weight = units["hi_agi"].to_numpy(dtype=float), units["weight"].to_numpy(dtype=float)
    tax = units["hi_tax_before_credits"].to_numpy(dtype=float)
    rows = []
    for c in classes:
        low = -np.inf if c["agi_lo"] is None else c["agi_lo"]
        high = np.inf if c["agi_hi"] is None else c["agi_hi"]
        m = (agi >= low) & (agi < high)
        rows.append({"agi_from": c["agi_lo"], "agi_to": c["agi_hi"], "units": round(weight[m].sum()),
                     "returns_dotax": c["returns"], "tax_before_credits_M": float((tax[m] * weight[m]).sum()) / 1e6,
                     "tax_before_credits_dotax_M": c["tax_before_M"]})
    return pd.DataFrame(rows)


@cache
def _population():
    """The working-family step's population: (its base, the household reweight, the units in CAL_YEAR)."""
    import forecast_working_family_credits as wfc

    base, _ = wfc.load_population()
    rake = wfc.irs_rake(base, ratios=wfc.unit_replicate_ratios(base)) if wfc.IRS_REWEIGHT else None
    return base, rake, wfc.units_for_year(base, wfc.CAL_YEAR, rake)


def build_households() -> tuple[pd.DataFrame, np.ndarray, dict]:
    """One row per household (income, rent, SNAP, income tax net of refundable credits, earnings
    the unemployment contribution is levied on, persons, serial number), its weight, and parameters for
    the manifest."""
    import forecast_working_family_credits as wfc
    import poverty_impact_report as pir

    base, rake, cal = _population()
    credits_cal = wfc.state_credits(cal)
    claimed = wfc.dotax()[wfc.CAL_YEAR]
    p_food = claimed["food_$M"] * 1e6 / float((credits_cal["food_expanded"] * cal["weight"]).sum())
    p_eitc = claimed["eitc_$M"] * 1e6 / float((credits_cal["eitc_expanded"] * cal["weight"]).sum())
    u = wfc.units_for_year(base, YEAR, rake)
    u = pir._apply_snap(u, tax_year=YEAR)
    c = wfc.state_credits(u)
    earners = np.where(u["filing_status"].astype(str).str.lower().str.contains("joint").to_numpy(), 2, 1)
    u = u.assign(
        _income_tax=net_income_tax(u, c["eitc_expanded"].to_numpy() * p_eitc + c["food_expanded"].to_numpy() * p_food),
        _ui_wages=np.minimum(u["earned_income"].clip(lower=0).to_numpy(), earners * UI_WAGE_BASE),
    )
    g = u.groupby("hh_id", observed=True)
    hh = pd.DataFrame({"income": g["total_cash_income"].sum(), "snap": g["snap_amount"].sum(),
                       "income_tax": g["_income_tax"].sum(),
                       "ui_wages": g["_ui_wages"].sum()})
    h = pd.read_parquet(wfc.PUMS_DIR / "psam_h15.parquet",
                        columns=["SERIALNO", "WGTP", "NP", "RNTP", "ADJHSG"]).set_index("SERIALNO")
    hh = hh.join(h, how="inner")
    if len(hh) != g.ngroups:
        raise SystemExit(f"{g.ngroups - len(hh)} households of the tax units are not in the ACS household file")
    hh["rent"] = hh["RNTP"].fillna(0) * 12 * hh["ADJHSG"] / 1e6
    weight = hh["WGTP"].to_numpy(dtype=float)
    params = {"year": YEAR, "fiscal_year": FISCAL_YEAR, "pums": wfc.PUMS_DIR.name, "households": len(hh),
              "takeup_food": round(p_food, 4), "takeup_eitc": round(p_eitc, 4), "irs_reweight": rake is not None}
    hh["persons"] = hh["NP"]
    hh["serialno"] = hh.index
    cols = ["income", "rent", "snap", "income_tax", "ui_wages", "persons", "serialno"]
    return hh[cols].reset_index(drop=True), weight, params


def income_groups(income: np.ndarray, weight: np.ndarray, edges: tuple[float, ...] = EDGES) -> np.ndarray:
    """Group index per household by weighted rank of income, cut at ``edges``."""
    order = np.argsort(income, kind="stable")
    rank = np.empty(len(income))
    rank[order] = np.cumsum(weight[order]) / weight.sum()
    return np.searchsorted(np.array(edges[1:-1]), rank, side="left")


# --------------------------------------------------------------------------- shares


def _spread(target: float, by: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Per-household dollars summing (weighted) to ``target``, in proportion to ``by``."""
    by = np.clip(np.asarray(by, dtype=float), 0, None)
    total = float((by * weight).sum())
    return by * (target / total) if total > 0 else np.zeros_like(by)


def residents_share(sectors: tuple[str, ...] | None = None, tax: str = "state_get") -> tuple[float, float]:
    """(residents' total share, of which on their own purchases) of a tax, from the input-output
    table with investment passed on (``state_revenue.general_excise``). ``sectors`` taxes those
    sectors' output alone; otherwise the IO table's row for ``tax``."""
    return _residents_share(sectors, tax)


@cache
def _residents_share(sectors, tax):
    from state_revenue import general_excise as ge
    kw = {"tax": tax} if sectors is None else {"rate": ge.output_rate(sectors)}
    b = ge.burden_by_purchaser(**kw)
    total = sum(x.total for x in b)
    residents = next(x for x in b if x.purchaser == "residents")
    return ge.allocate_investment(b, **kw)["residents"] / total, residents.direct / total


@cache
def fuel_split() -> dict[str, float]:
    """Highway fuel by buyer, calendar 2024: residents' gasoline (BEA SAPCE4 line 59), visitors'
    (HTA's gasoline and parking), and the rest (businesses and government), as dollars at the pump
    and shares; and the highway tax (state and county) per pump dollar."""
    from state_revenue.excise import load_bases, load_prices
    from state_revenue.general_excise import load_visitor_spending
    from tax_modeler.excise import get_incidence as gi

    bases, prices = load_bases()["fuel"], load_prices()["fuel"]["gasoline"]
    gallons = sum(bases[k]["quantity"] for k in HIGHWAY)
    tax = sum(bases[k]["state_tax"] + bases[k]["county_tax"] for k in HIGHWAY)
    price = float(np.mean([v for m, v in prices.items() if m.startswith(str(YEAR))]))
    value = gallons * price
    residents = gi.pce_hawaii(YEAR)[59]
    visitors = load_visitor_spending()[YEAR]["gasoline_parking"] * 1e6
    return {"gallons": gallons, "price": price, "pump_value": value, "tax_per_dollar": tax / value,
            "residents_share": residents / value, "visitors_share": visitors / value,
            "business_share": max(value - residents - visitors, 0.0) / value}


# --------------------------------------------------------------------------- allocation


def allocate(hh: pd.DataFrame, weight: np.ndarray, *, passed_on_by: str = "spending",
             tobacco_residents: float = 1.0, ui_on_workers: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-household tax by line in dollars, one row per line saying how it was placed)."""
    from state_revenue import load_ledger
    from tax_modeler.excise import get_incidence as gi

    ledger = {k: v * 1e3 for k, v in load_ledger("all")[FISCAL_YEAR].lines.items()}   # dollars
    income = hh["income"].to_numpy()
    profile = gi.SpendingProfile.load(YEAR)
    pce = gi.pce_hawaii(YEAR)
    spending = gi.impute_spending(income, weight, hh["rent"].to_numpy(), profile, pce=pce)
    get_tax = gi.burden(spending, gi.Law(wholesale=gi.wholesale_markup(FISCAL_YEAR)),
                        snap=hh["snap"].to_numpy(), pce=pce)
    shape = {item: profile.at((item,), income) for item in ("TOTALEXP", "UTILS", "TOBACCO", "ALCBEVG",
                                                             "GASFUEL", "ENTRTAIN")}
    passed = shape["TOTALEXP"] if passed_on_by == "spending" else income
    out: dict[str, np.ndarray] = {}
    rows: list[dict] = []

    def record(key: str, label: str, share: float, how: str) -> None:
        rows.append({"line": key, "label": label, "collected_M": ledger[key] / 1e6, "residents_share": share,
                     "placed_M": float((out[key] * weight).sum()) / 1e6, "how": how})

    out["individual_income"] = hh["income_tax"].to_numpy()
    record("individual_income", "Individual income tax", np.nan,
           "each household's 2024 liability less refundable EITC and food/excise credits")

    get_total, get_direct = residents_share()
    for key, label, col in (("general_excise", "General excise tax", "state"),
                            ("county_surcharge", "County surcharge", "county")):
        own = get_tax[col].to_numpy()
        out[key] = own + _spread(ledger[key] * get_total - float((own * weight).sum()), passed, weight)
        record(key, label, get_total, f"tax in own purchases (BEA level), the rest passed on by {passed_on_by}")

    for key, label, own_by, own_label, kw in (
            ("transient_accommodations", "Transient accommodations tax", shape["ENTRTAIN"], "recreation",
             {"tax": "state_tat"}),
            ("public_service_companies", "Public service company tax", shape["UTILS"], "utilities",
             {"sectors": ("S29", "S30")}),
            ("liquor", "Liquor tax", shape["ALCBEVG"], "alcohol", {"sectors": ("S12",)})):
        total, direct = residents_share(**kw)
        out[key] = (_spread(ledger[key] * direct, own_by, weight)
                    + _spread(ledger[key] * (total - direct), passed, weight))
        record(key, label, total, f"own purchases by {own_label} spending, the rest passed on by {passed_on_by}")

    # fuel: the highway tax in residents' own gasoline; visitors' left off; every other gallon
    # (businesses' highway fuel, off-highway diesel, aviation, boats) passed on at the GET's
    # residents' share of what businesses pass on
    f = fuel_split()
    own = pce[59] * f["tax_per_dollar"] * ledger["fuel"] / _fuel_cy_tax()
    visitors = f["visitors_share"] * f["pump_value"] * f["tax_per_dollar"] * ledger["fuel"] / _fuel_cy_tax()
    onward = (get_total - get_direct) / (1 - get_direct)
    out["fuel"] = (_spread(own, shape["GASFUEL"], weight)
                   + _spread(max(ledger["fuel"] - own - visitors, 0.0) * onward, passed, weight))
    record("fuel", "Fuel tax (state and county)", float((out["fuel"] * weight).sum()) / ledger["fuel"],
           f"own gasoline at {100 * f['tax_per_dollar']:.1f} cents per pump dollar; businesses' fuel passed on")

    out["tobacco"] = _spread(ledger["tobacco"] * tobacco_residents, shape["TOBACCO"], weight)
    record("tobacco", "Cigarette and tobacco tax", tobacco_residents, "tobacco spending")

    if ui_on_workers:
        out["unemployment"] = _spread(ledger["unemployment"], hh["ui_wages"].to_numpy(), weight)
        record("unemployment", "Unemployment contributions", 1.0,
               "workers, by earnings up to the taxable wage base")
    return pd.DataFrame(out), pd.DataFrame(rows)


@cache
def _fuel_cy_tax() -> float:
    """All fuel tax (state and county, every fuel but the barrel tax) in the calendar-year report:
    the ledger's fuel line is spread over fuels in these proportions."""
    from state_revenue.excise import load_bases
    return sum(v["state_tax"] + v["county_tax"] for k, v in load_bases()["fuel"].items() if not k.startswith("ert"))


# --------------------------------------------------------------------------- tables


def _median_share(tax: np.ndarray, income: np.ndarray, weight: np.ndarray) -> float:
    """The middle household's tax over its own income (households with income), which a few
    near-zero incomes cannot move the way they move the group's total over its total."""
    m = income > 0
    share, w = tax[m] / income[m], weight[m]
    order = np.argsort(share, kind="stable")
    return float(share[order][np.searchsorted(np.cumsum(w[order]) / w.sum(), 0.5)])


def by_group(hh: pd.DataFrame, weight: np.ndarray, taxes: pd.DataFrame, groups: np.ndarray) -> pd.DataFrame:
    income = hh["income"].to_numpy()
    total = taxes.sum(axis=1).to_numpy()
    rows = []
    for i, label in enumerate((*GROUPS, "All households")):
        m = groups == i if i < len(GROUPS) else np.ones(len(hh), dtype=bool)
        w = weight[m]
        n, inc = w.sum(), float((income[m] * w).sum())
        row = {"group": label, "households": round(n), "mean_income": round(inc / n),
               "total_tax": round(float((total[m] * w).sum()) / n),
               "total_share_of_income": float((total[m] * w).sum()) / inc,
               "median_share_of_income": _median_share(total[m], income[m], w)}
        for key in taxes.columns:
            t = float((taxes[key].to_numpy()[m] * w).sum())
            row[f"{key}_per_household"] = round(t / n)
            row[f"{key}_share_of_income"] = t / inc
        rows.append(row)
    return pd.DataFrame(rows)


def coverage(allocation: pd.DataFrame) -> pd.DataFrame:
    from state_revenue import load_ledger
    placed = dict(zip(allocation["line"], allocation["placed_M"], strict=True))
    rows = [{"line": k, "collected_M": v / 1e3, "placed_on_residents_M": placed.get(k, 0.0),
             "why_not_placed": "" if k in placed else NOT_PLACED.get(k, "small")}
            for k, v in load_ledger("all")[FISCAL_YEAR].lines.items()]
    return pd.DataFrame(rows).sort_values("collected_M", ascending=False).reset_index(drop=True)


SENSITIVITIES = (("As published", {}),
                 ("Passed-on taxes spread by income, not spending", {"passed_on_by": "income"}),
                 ("A fifth of tobacco tax paid by visitors", {"tobacco_residents": 0.8}),
                 ("Unemployment contributions not placed", {"ui_on_workers": False}))


def sensitivity(hh: pd.DataFrame, weight: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    income = hh["income"].to_numpy()
    rows = []
    for label, kw in SENSITIVITIES:
        total = allocate(hh, weight, **kw)[0].sum(axis=1).to_numpy()
        rows.append({"convention": label, **{g: float((total[groups == i] * weight[groups == i]).sum()
                                                      / (income[groups == i] * weight[groups == i]).sum())
                                             for i, g in enumerate(GROUPS)}})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    import forecast_working_family_credits as wfc
    from _forecast_common import save_run, silence_noise
    from tax_modeler.calibration import dotax_base
    silence_noise()
    hh, weight, params = build_households()
    groups = income_groups(hh["income"].to_numpy(), weight)
    taxes, allocation = allocate(hh, weight)
    tables = {"by_group.csv": by_group(hh, weight, taxes, groups), "allocation.csv": allocation,
              "coverage.csv": coverage(allocation), "sensitivity.csv": sensitivity(hh, weight, groups),
              "fuel_split.csv": pd.DataFrame([fuel_split()]),
              "income_tax_benchmark.csv": income_tax_benchmark(
                  _population()[2], dotax_base.load_indinc(wfc.CAL_YEAR)["table_a8_resident_liability"]["classes"])}
    run_dir = save_run(RUN_NAME, tables, script="analyses/state_tax_burden.py", params=params)
    pd.set_option("display.width", 220)
    t = tables["by_group.csv"]
    print(t[["group", "households", "mean_income", "total_tax", "total_share_of_income",
             "median_share_of_income"]].to_string(index=False))
    print(allocation.to_string(index=False))
    print(tables["sensitivity.csv"].to_string(index=False))
    print(tables["income_tax_benchmark.csv"].to_string(index=False))
    print(f"wrote {run_dir.relative_to(REPO)}")


if __name__ == "__main__":
    main()
