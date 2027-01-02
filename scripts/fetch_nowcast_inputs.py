#!/usr/bin/env python3
"""Inputs for ``analyses/nowcast_backtest.py``.

Downloads the Hawaiʻi one-year ACS household files and the published one-year tables to
``data/artifacts/nowcast_backtest/`` (gitignored, about 50 MB), and writes ``data/nowcast/checks_2025.csv``
(committed): 2025 Hawaiʻi figures from SAIPE and the 2026 CPS ASEC, used only to check a 2025 estimate.

    uv run python scripts/fetch_nowcast_inputs.py [--checks-only] [--asec asecpub26csv.zip]
"""
from __future__ import annotations

import argparse
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "data" / "artifacts" / "nowcast_backtest"
CHECKS = REPO / "data" / "nowcast" / "checks_2025.csv"
CENSUS = "https://www2.census.gov/programs-surveys"
PUMS_YEARS = (2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023)   # 2024 is packages/data/raw/pums_2024_1yr
TABLE_YEARS = (2022, 2023, 2024, 2025)
TABLES = ("b11001", "b17001", "b17024", "b19001", "b19013", "b22003")
SAIPE_URL = f"{CENSUS}/saipe/datasets/2025/2025-state-and-county/est25all.txt"
ASEC_URL = f"{CENSUS}/cps/datasets/2026/march/asecpub26csv.zip"
SAIPE_AREAS = {0: "State", 1: "Hawaii", 3: "Honolulu", 7: "Kauai", 9: "Maui"}


def download(job: tuple[str, Path]) -> None:
    url, path = job
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.replace(path)


def fetch_acs() -> None:
    jobs = [(f"{CENSUS}/acs/data/pums/{y}/1-Year/csv_{k}hi.zip", WORK / f"{y}_{k}.zip") for y in PUMS_YEARS for k in "hp"]
    jobs += [(f"{CENSUS}/acs/summary_file/{y}/table-based-SF/data/1YRData/acsdt1y{y}-{t}.dat",
              WORK / "tables" / f"{y}-{t}.dat") for y in TABLE_YEARS for t in TABLES]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(download, jobs))


def saipe_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="latin-1").splitlines():
        f = line.split()
        if f[0] == "15" and int(f[1]) in SAIPE_AREAS:
            area = SAIPE_AREAS[int(f[1])]
            if f[2] == ".":
                continue
            rows.append(dict(source="SAIPE 2025", area=area, metric="poverty_all", value=float(f[5]),
                             low90=float(f[6]), high90=float(f[7])))
            rows.append(dict(source="SAIPE 2025", area=area, metric="poverty_child", value=float(f[11]),
                             low90=float(f[12]), high90=float(f[13])))
            rows.append(dict(source="SAIPE 2025", area=area, metric="median_income", value=float(f[20]),
                             low90=float(f[21]), high90=float(f[22])))
    return rows


def asec_rows(path: Path) -> list[dict]:
    """One-year Hawaiʻi poverty rates from the CPS ASEC, with replicate-weight errors (4/160 x squared deviations)."""
    with zipfile.ZipFile(path) as z:
        cols = ["PH_SEQ", "PPPOS", "A_AGE", "MARSUPWT", "PERLIS", "SPM_POOR"]
        hh = pd.read_csv(z.open("hhpub26.csv"), usecols=["H_SEQ", "GESTFIPS"])
        p = pd.read_csv(z.open("pppub26.csv"), usecols=cols)
        p = p[p["PH_SEQ"].isin(hh.loc[hh["GESTFIPS"] == 15, "H_SEQ"])]
        chunks = pd.read_csv(z.open("asec_csv_repwgt_2026.csv"), chunksize=20000)
        reps = pd.concat(c[c["h_seq"].isin(p["PH_SEQ"])] for c in chunks).rename(columns=str.upper)
    p = p.merge(reps, left_on=["PH_SEQ", "PPPOS"], right_on=["H_SEQ", "PPPOS"], validate="1:1")
    w = p[[f"PWWGT{i}" for i in range(161)]].to_numpy(float)
    child = (p["A_AGE"] < 18).to_numpy()
    rows = []
    for metric, poor, universe in (("poverty_all", p["PERLIS"] == 1, p["PERLIS"] > 0),
                                   ("poverty_child", p["PERLIS"] == 1, (p["PERLIS"] > 0) & child),
                                   ("spm_all", p["SPM_POOR"] == 1, p["SPM_POOR"] >= 0)):
        u = universe.to_numpy()
        rate = 100 * (w * (poor.to_numpy() & u)[:, None]).sum(0) / (w * u[:, None]).sum(0)
        se = np.sqrt(4 / 160 * ((rate[1:] - rate[0]) ** 2).sum())
        rows.append(dict(source="CPS ASEC 2026", area="State", metric=metric, value=round(rate[0], 2),
                         low90=round(rate[0] - 1.645 * se, 2), high90=round(rate[0] + 1.645 * se, 2)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checks-only", action="store_true")
    ap.add_argument("--asec", type=Path, help="a downloaded asecpub26csv.zip (139 MB)")
    args = ap.parse_args()
    if not args.checks_only:
        fetch_acs()
    with tempfile.TemporaryDirectory() as tmp:
        saipe, asec = Path(tmp) / "saipe.txt", args.asec or Path(tmp) / "asec.zip"
        download((SAIPE_URL, saipe))
        if args.asec is None:
            download((ASEC_URL, asec))
        rows = saipe_rows(saipe) + asec_rows(asec)
    CHECKS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CHECKS, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
