"""How well can $1M+ income be forecast, and how fast do top incomes outgrow the median? IRS history, all states, TY2010-2023.

Reads ``irs_soi_top_income.csv`` (``scripts/parse_irs_soi_top_income.py``) and prints three things that the Act 24
estimate leans on (``SB3125_CD1_FORECAST.md``, December 23, 2026):

1. the backtest: forecast each state's $1M+ income 4 to 8 years out from each of TY2014-2019, using only years up to
   the starting one, with different starting levels (last year, means of 2, 3 and 5 years);
2. the gap: income growth of a fixed share of returns at the top, less growth in median household income (ACS B19013);
3. Hawaiʻi's $1M+ income without gains, IRS against what DOTAX's tables imply.

Income here leaves out capital gains (the 7.25% cap taxes them the same under Act 24) and, in 1 and 2, dividends, whose
Hawaiʻi total holds one-off spikes in TY2020 and TY2022. The starting years overlap and share the national cycle, so
the error is itself uncertain: six starting years, not 300 independent forecasts.

    .venv/bin/python analyses/top_income_backtest.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "packages/tax_modeler/src/tax_modeler/data/calibration/irs_soi_top_income.csv"
ACS = ROOT / "packages/census_forecaster/src/census_forecaster/data/calibration_panel/acs_panel.json"
LEVELS = {"last year": 1, "mean of 2": 2, "mean of 3": 3, "mean of 5": 5}
US = "UNITED STATES"
_FIPS_TEXT = (
    "01 ALABAMA;02 ALASKA;04 ARIZONA;05 ARKANSAS;06 CALIFORNIA;08 COLORADO;"
    "09 CONNECTICUT;10 DELAWARE;11 DISTRICT OF COLUMBIA;12 FLORIDA;13 GEORGIA;15 HAWAII;"
    "16 IDAHO;17 ILLINOIS;18 INDIANA;19 IOWA;20 KANSAS;21 KENTUCKY;"
    "22 LOUISIANA;23 MAINE;24 MARYLAND;25 MASSACHUSETTS;26 MICHIGAN;27 MINNESOTA;"
    "28 MISSISSIPPI;29 MISSOURI;30 MONTANA;31 NEBRASKA;32 NEVADA;33 NEW HAMPSHIRE;"
    "34 NEW JERSEY;35 NEW MEXICO;36 NEW YORK;37 NORTH CAROLINA;38 NORTH DAKOTA;39 OHIO;"
    "40 OKLAHOMA;41 OREGON;42 PENNSYLVANIA;44 RHODE ISLAND;45 SOUTH CAROLINA;46 SOUTH DAKOTA;"
    "47 TENNESSEE;48 TEXAS;49 UTAH;50 VERMONT;51 VIRGINIA;53 WASHINGTON;"
    "54 WEST VIRGINIA;55 WISCONSIN;56 WYOMING"
)
FIPS = dict(p.split(" ", 1) for p in _FIPS_TEXT.split(";"))


def load() -> pd.DataFrame:
    d = pd.read_csv(CSV)
    d = d[~d.state.isin(["OTHER AREAS", "PUERTO RICO"])].copy()
    d["ordinary"] = d.agi - d.gains
    d["earned"] = d.ordinary - d.dividends
    return d


def table(d: pd.DataFrame, cls: str, col: str) -> pd.DataFrame:
    return d[d["class"] == cls].pivot(index="state", columns="year", values=col)


def slope(y) -> float:
    """Log-linear growth a year."""
    return float(np.polyfit(np.arange(len(y)), np.log(np.asarray(y, float)), 1)[0])


def backtest(d: pd.DataFrame, horizons=range(4, 9), starts=range(2014, 2020)) -> pd.DataFrame:
    """Log errors (actual over forecast) by starting level: growth is the US trend through the starting year."""
    t = table(d, "1m", "earned")
    us, states = t.loc[US], t.drop(index=US)
    out = []
    for name, n in LEVELS.items():
        for s in starts:
            g = slope(us.loc[:s])
            level = np.mean([states[s - i] * np.exp(g * i) for i in range(n)], axis=0)
            for h in horizons:
                if s + h in states:
                    e = np.log(states[s + h] / (level * np.exp(g * h)))
                    out.append(pd.DataFrame({"level": name, "start": s, "horizon": h, "state": e.index, "error": e.values}))
    return pd.concat(out, ignore_index=True)


def top_share_income(d: pd.DataFrame, state: str, col: str = "earned") -> pd.Series:
    """Mean income of the share of returns that had $500K+ in TY2010, each year ($; Pareto between and above the classes)."""
    n5, n1, al = (table(d, c, "returns").loc[state] for c in ("500k", "1m", "all"))
    a5, a1 = (table(d, c, col).loc[state] for c in ("500k", "1m"))
    n = al * float((n5 + n1).iloc[0] / al.iloc[0])
    alpha = np.log((n5 + n1) / n1) / np.log(2)
    cut = 5e5 * ((n5 + n1) / n) ** (1 / alpha)
    b = 1 - alpha
    part = (cut**b - 1e6**b) / (5e5**b - 1e6**b)
    income = np.where(cut < 1e6, a1 + a5 * part, a1 * (n / n1) ** (1 - 1 / alpha))
    return pd.Series(income * 1e3 / n, index=n.index)


def median_growth(first=2010, last=2023) -> pd.Series:
    """Mean yearly log growth of B19013 over each state's counties in the ACS panel, by state FIPS."""
    o = pd.DataFrame(json.loads(ACS.read_text())["observations"])
    o = o[(o.indicator == "B19013_001E") & (o.vintage == "1y") & o.year.isin([first, last])]
    w = o.pivot_table(index="geoid", columns="year", values="estimate").dropna()
    g = np.log(w[last] / w[first]) / (last - first)
    return g.groupby(g.index.str[:2]).mean()


def hawaii_sources(d: pd.DataFrame) -> pd.DataFrame:
    """$1M+ income without gains, $M: the IRS table and DOTAX's (A-8 tax over its rate, less 80% of Table 21's $400K+)."""
    from tax_modeler.calibration.cg_anchor import DOTAX_NLTCG_RES, TOP_SHARE_1M
    irs = table(d, "1m", "ordinary").loc["HAWAII"] / 1e3
    rows = {}
    for y in range(2018, 2024):
        c = json.loads(CSV.with_name(f"dotax_indinc_{y}.json").read_text())["table_a8_resident_liability"]["classes"][-1]
        agi = 100 * c["tax_before_M"] / c["etr_agi_before_pct"]
        rows[y] = {"irs": irs[y], "dotax": agi - TOP_SHARE_1M * DOTAX_NLTCG_RES[y][-1]}
    return pd.DataFrame(rows).T


def main() -> None:
    d = load()
    e = backtest(d)
    g = e.groupby("level").error
    print("1. $1M+ income without gains or dividends, 4-8 years out, 50 states and DC (log error)")
    print(pd.DataFrame({"rmse": g.apply(lambda x: np.sqrt((x**2).mean())), "bias": g.median(),
                        "hawaii_rmse": e[e.state == "HAWAII"].groupby("level").error.apply(lambda x: np.sqrt((x**2).mean()))})
          .loc[list(LEVELS)].round(3).to_string())
    t = table(d, "1m", "earned")
    print(f"   growth a year TY2010-2023: US {slope(t.loc[US]):.3f}, Hawaiʻi {slope(t.loc['HAWAII']):.3f}")

    gap = {}
    for f, m in median_growth().items():
        s = FIPS.get(f)
        if s in t.index:
            v = np.log(top_share_income(d, s))
            gap[s] = (v.iloc[-1] - v.iloc[0]) / (len(v) - 1) - m
    gap = pd.Series(gap)
    print(f"2. top-share income growth less median growth, points a year: {len(gap)} states, mean {100*gap.mean():.1f}, "
          f"quartiles {100*gap.quantile(.25):.1f} to {100*gap.quantile(.75):.1f}, Hawaiʻi {100*gap['HAWAII']:.1f}")
    print("3. Hawaiʻi $1M+ income without gains, $M")
    print(hawaii_sources(d).round(0).to_string())


if __name__ == "__main__":
    main()
