#!/usr/bin/env python3
"""Inputs for ``analyses/wage_forecast.py``, written to ``data/nowcast/`` (committed).

* ``qcew_payroll.csv``: jobs and total wages from the BLS Quarterly Census of Employment and Wages, annual averages,
  all ownerships, for the nation, the states and D.C., and the counties of the IRS panel below.
* ``irs_county_income.csv``: returns, adjusted gross income, wages and net capital gains ($000) for the 90 counties of
  ``data/external/irs_soi_county_eitc_panel.csv`` (all four Hawaiʻi counties), IRS Statistics of Income.

State income comes from ``irs_soi_top_income.csv``, already in the repo (``scripts/`` has its own refresher).
Run again when BLS or the IRS posts a year: ``python scripts/fetch_wage_forecast_inputs.py --last-irs 2024``.
"""
from __future__ import annotations

import argparse
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data" / "nowcast"
PANEL = REPO / "data" / "external" / "irs_soi_county_eitc_panel.csv"
QCEW_URL = "https://data.bls.gov/cew/data/api/{y}/a/industry/10.csv"
IRS_URL = "https://www.irs.gov/pub/irs-soi/{yy}incyallnoagi.csv"
FIRST = 2014
STATE = r"(?:0[1-9]|[1-4]\d|5[0-6])000"


def payroll(files: dict[int, Path], counties: set[str]) -> pd.DataFrame:
    out = []
    for path in files.values():
        d = pd.read_csv(path, dtype={"area_fips": str}, low_memory=False)
        d = d[(d["own_code"] == 0) & (d["area_fips"].str.fullmatch(STATE) | d["area_fips"].isin(counties | {"US000"}))]
        out.append(d[["area_fips", "year", "annual_avg_emplvl", "total_annual_wages"]])
    d = pd.concat(out).set_axis(["area", "year", "jobs", "payroll"], axis=1)
    if d.duplicated(["area", "year"]).any():
        raise ValueError("QCEW: an area has two all-ownership rows in a year")
    return d[d["payroll"] > 0].sort_values(["area", "year"])            # a withheld cell is printed as zero


def county_income(files: dict[int, Path], counties: set[str]) -> pd.DataFrame:
    out = []
    for year, path in files.items():
        d = pd.read_csv(path, encoding="latin-1", low_memory=False)
        d = d.rename(columns=str.upper)[["STATEFIPS", "COUNTYFIPS", "N1", "A00100", "A00200", "A01000"]]
        area = d["STATEFIPS"].astype(int).map("{:02d}".format) + d["COUNTYFIPS"].astype(int).map("{:03d}".format)
        d = d.assign(area=area, year=year)[area.isin(counties)]
        out.append(d[["area", "year", "N1", "A00100", "A00200", "A01000"]])
    d = pd.concat(out).set_axis(["area", "year", "returns", "agi", "wages", "gains"], axis=1)
    return d.round().astype({c: "int64" for c in ("returns", "agi", "wages", "gains")}).sort_values(["area", "year"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--last-bls", type=int, default=2025)
    ap.add_argument("--last-irs", type=int, default=2023)
    args = ap.parse_args()
    counties = set(pd.read_csv(PANEL, dtype={"geoid": str})["geoid"])
    with tempfile.TemporaryDirectory() as tmp:
        bls = {y: Path(tmp) / f"b{y}.csv" for y in range(FIRST, args.last_bls + 1)}
        irs = {y: Path(tmp) / f"i{y}.csv" for y in range(FIRST, args.last_irs + 1)}
        jobs = [(QCEW_URL.format(y=y), p) for y, p in bls.items()] + [(IRS_URL.format(yy=y % 100), p) for y, p in irs.items()]

        def get(job):
            with urllib.request.urlopen(job[0], timeout=120) as r:
                job[1].write_bytes(r.read())
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(get, jobs))
        OUT.mkdir(parents=True, exist_ok=True)
        payroll(bls, counties).to_csv(OUT / "qcew_payroll.csv", index=False, lineterminator="\n")
        county_income(irs, counties).to_csv(OUT / "irs_county_income.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
