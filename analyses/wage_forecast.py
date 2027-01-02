#!/usr/bin/env python3
"""Hawaiʻi wages and non-gains income on federal tax returns, for years the IRS has not published.

The IRS posts state totals about 14 months after a tax year and county totals later still. Payroll records (BLS QCEW)
for the same year come out first, so a figure is carried forward by the area's own payroll growth:

    wages[T]           = wages[b] x payroll[T] / payroll[b]
    income ex gains[T] = wages[T] + (income ex gains[b] - wages[b]) x U.S. prices[T] / prices[b]

Capital gains are left out: no method tested came close. Ranges are the spread of this method's own misses at the same
distance, over every state (or panel county with 30,000 returns or more). ``payroll_only_M`` carries all non-gains
income forward by payroll instead, a close second registered beside it. Nothing here feeds the model or the site.

    python scripts/fetch_wage_forecast_inputs.py
    python analyses/wage_forecast.py             # backtest and forecast, seconds
    python analyses/wage_forecast.py register    # freeze the forecast; refuses to overwrite
    python analyses/wage_forecast.py score       # the frozen forecast against whatever the IRS has posted since
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "nowcast"
OUT = REPO / "reports" / "wage_forecast"
STATE_INCOME = REPO / "packages/tax_modeler/src/tax_modeler/data/calibration/irs_soi_top_income.csv"
CPI = REPO / "packages/census_forecaster/src/census_forecaster/data/bls_panel/cpi_panel.json"
REGISTERED = OUT / "registered_2027-01.csv"
HAWAII = {"15000": "State", "15003": "Honolulu", "15001": "Hawaii", "15009": "Maui", "15007": "Kauai"}
SERIES = ("wages", "income_ex_gains")
METHOD = {"wages": "payroll", "income_ex_gains": "payroll_and_prices"}
MIN_RETURNS = 30_000
#: Target years whose two-year window touches the pandemic; reported separately, kept in the ranges.
PANDEMIC = (2020, 2021, 2022)
STATES = ("Alabama Alaska Arizona Arkansas California Colorado Connecticut Delaware District_of_Columbia Florida Georgia Hawaii "
          "Idaho Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota Mississippi "
          "Missouri Montana Nebraska Nevada New_Hampshire New_Jersey New_Mexico New_York North_Carolina North_Dakota Ohio "
          "Oklahoma Oregon Pennsylvania Rhode_Island South_Carolina South_Dakota Tennessee Texas Utah Vermont Virginia "
          "Washington West_Virginia Wisconsin Wyoming").upper().replace("_", "~").split()
CODES = [c for c in range(1, 57) if c not in (3, 7, 14, 43, 52)]


def load() -> dict:
    """``income[level]`` and ``payroll`` as area x year frames (income $000), and U.S. prices by year."""
    fips = {s.replace("~", " "): f"{c:02d}000" for s, c in zip(STATES, CODES, strict=True)}
    s = pd.read_csv(STATE_INCOME)
    s = s[(s["class"] == "all") & (s["year"] >= 2014)].assign(area=lambda d: d["state"].str.strip().str.upper().map(fips))
    s = s.dropna(subset="area")
    c = pd.read_csv(DATA / "irs_county_income.csv", dtype={"area": str})
    income = {}
    for level, d in (("state", s), ("county", c)):
        d = d.assign(income_ex_gains=d["agi"] - d["gains"])
        income[level] = {k: d.pivot(index="area", columns="year", values=k).astype(float) for k in (*SERIES, "returns")}
    pay = pd.read_csv(DATA / "qcew_payroll.csv", dtype={"area": str}).pivot(index="area", columns="year", values="payroll")
    points = json.loads(CPI.read_text())["series"]["CUUR0000SA0"]
    prices = pd.DataFrame(points).query("period != 'M13'").groupby("year")["value"].mean()
    return dict(income=income, payroll=pay, prices=prices)


def estimates(d: dict, level: str, series: str, base: int, target: int) -> dict[str, pd.Series]:
    """Every method's estimate for ``target`` from figures for ``base`` and earlier."""
    x, wages = d["income"][level][series], d["income"][level]["wages"][base]
    now, back = x[base], 2 * base - target
    pay = (d["payroll"][target] / d["payroll"][base]).reindex(x.index)
    price = d["prices"][target] / d["prices"][base]
    out = {"held_flat": now, "prices": now * price, "payroll": now * pay}
    if back in x:
        out["trend"] = now * now / x[back]
    if series == "income_ex_gains":
        out["payroll_and_prices"] = wages * pay + (now - wages) * price
    return out


def backtest(d: dict) -> pd.DataFrame:
    rows = []
    for level, tables in d["income"].items():
        years = [y for y in tables["wages"] if y in d["payroll"]]
        for series in SERIES:
            for h in (1, 2):
                for target in (y for y in years if y - h in years):
                    actual = tables[series][target]
                    for method, est in estimates(d, level, series, target - h, target).items():
                        rows.append(pd.DataFrame({"level": level, "series": series, "horizon": h, "target": target, "method": method,
                                                  "area": actual.index, "error_pct": (100 * (est / actual - 1)).to_numpy(),
                                                  "returns": tables["returns"][target - h].to_numpy()}))
    return pd.concat(rows).dropna(subset="error_pct").reset_index(drop=True)


def pool(errors: pd.DataFrame, level: str, series: str, horizon: int) -> pd.DataFrame:
    e = errors[(errors["level"] == level) & (errors["series"] == series) & (errors["horizon"] == horizon)
               & (errors["method"] == METHOD[series])]
    return e[e["returns"] >= MIN_RETURNS] if level == "county" else e


def spread(e: pd.DataFrame, share: float) -> float:
    """Half-width, percent, holding ``share`` of the misses."""
    return float(e["error_pct"].abs().quantile(share))


def coverage(errors: pd.DataFrame) -> pd.DataFrame:
    """How often the range held, each year judged by a range built from the other years' misses."""
    rows = []
    for level in ("state", "county"):
        for series in SERIES:
            for h in (1, 2):
                e = pool(errors, level, series, h)
                for who, pick in (("all", e["area"].notna()), ("Hawaii", e["area"].isin(HAWAII))):
                    for share in (.8, .9):
                        held = [(g["error_pct"].abs() <= spread(e[e["target"] != t], share)) for t, g in e[pick].groupby("target")]
                        held = pd.concat(held)
                        rows.append(dict(level=level, series=series, horizon=h, areas=who, range=int(100 * share),
                                         held_pct=100 * held.mean(), cases=len(held)))
    return pd.DataFrame(rows)


def summarise(errors: pd.DataFrame) -> pd.DataFrame:
    e = errors.assign(a=errors["error_pct"].abs())
    e = e[(e["level"] == "state") | (e["returns"] >= MIN_RETURNS)]
    groups = (("all", e), ("all, outside 2020-2022", e[~e["target"].isin(PANDEMIC)]), ("Hawaii", e[e["area"].isin(HAWAII)]))
    out = [g.groupby(["level", "series", "horizon", "method"])["a"].agg(median="median", mean="mean", cases="size").reset_index().assign(areas=n)
           for n, g in groups]
    return pd.concat(out)[["areas", "level", "series", "horizon", "method", "median", "mean", "cases"]]


def forecast(d: dict, errors: pd.DataFrame) -> pd.DataFrame:
    """Hawaiʻi and its counties for every year with payroll records and no IRS figure, $ millions."""
    rows = []
    for level, tables in d["income"].items():
        base = max(tables["wages"])
        for target in (y for y in d["payroll"] if base < y <= base + 2):
            for series in SERIES:
                every = estimates(d, level, series, base, target)
                est = every[METHOD[series]]
                e = pool(errors, level, series, target - base)
                for area in (a for a in HAWAII if a in est.index):
                    v = est[area] / 1000
                    r80, r90 = spread(e, .8) / 100, spread(e, .9) / 100
                    # the miss is relative to the actual, so the range is v / (1 +- miss)
                    rows.append(dict(area=HAWAII[area], series=series, tax_year=target, base_year=base, base_M=tables[series][base][area] / 1000,
                                     estimate_M=v, low80_M=v / (1 + r80), high80_M=v / (1 - r80), low90_M=v / (1 + r90), high90_M=v / (1 - r90),
                                     growth_pct=100 * (v * 1000 / tables[series][base][area] - 1),
                                     payroll_only_M=every["payroll"][area] / 1000))
    return pd.DataFrame(rows)


def score(d: dict, frozen: pd.DataFrame) -> pd.DataFrame:
    """The frozen forecast beside the IRS figures posted since; empty until there are any."""
    code = {v: k for k, v in HAWAII.items()}
    rows = []
    for r in frozen.itertuples():
        t = d["income"]["state" if r.area == "State" else "county"][r.series]
        if r.tax_year in t:
            a = t.loc[code[r.area], r.tax_year] / 1000
            rows.append(dict(area=r.area, series=r.series, tax_year=r.tax_year, estimate_M=r.estimate_M, actual_M=a,
                             error_pct=100 * (r.estimate_M / a - 1), held_flat_error_pct=100 * (r.base_M / a - 1), payroll_only_error_pct=100 * (r.payroll_only_M / a - 1),
                             in_range80=r.low80_M <= a <= r.high80_M, in_range90=r.low90_M <= a <= r.high90_M))
    return pd.DataFrame(rows)


def main(argv: list[str]) -> None:
    d = load()
    if argv == ["score"]:
        s = score(d, pd.read_csv(REGISTERED))
        print(s.round(2).to_string(index=False) if len(s) else "no IRS figures for a forecast year yet")
        return
    errors = backtest(d)
    now = forecast(d, errors)
    OUT.mkdir(parents=True, exist_ok=True)
    if argv == ["register"]:
        if REGISTERED.exists():
            sys.exit(f"{REGISTERED.name} is already registered; it is not overwritten")
        now.round(1).to_csv(REGISTERED, index=False, lineterminator="\n")
        return
    if argv:
        sys.exit(__doc__)
    for name, frame in (("backtest", errors[errors["area"].isin(HAWAII)].drop(columns="returns")), ("summary", summarise(errors)),
                        ("coverage", coverage(errors)), ("forecast", now)):
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.3f", lineterminator="\n")
        if name != "backtest":
            print(f"\n{name}\n{frame.round(2).to_string(index=False)}")


if __name__ == "__main__":
    main(sys.argv[1:])
