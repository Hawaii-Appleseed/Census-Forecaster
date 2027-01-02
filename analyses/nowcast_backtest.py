#!/usr/bin/env python3
"""Can last year's ACS household file, moved forward, beat assuming nothing changed?

For each test, a Hawaiʻi household file from an earlier year is moved to a target year whose own file exists, and
both are measured the same way. Methods:

* ``no_change``  incomes and poverty lines both grow with U.S. prices, so poverty rates stay where they were;
* ``prior_pay``  earnings grow at the last pay growth known before the target year (QCEW, statewide);
* ``same_pay``   earnings grow at the target year's own pay growth, which is published before the ACS;
* ``matched``    ``same_pay``, then reweighted to the target year's published one-year tables (2022 on).

Social Security and SSI grow with the cost-of-living adjustment, cash assistance not at all, other income with
prices. Nobody gains or loses a job. ``matched`` meets its target tables, so only what was not matched tests it: poverty bands other than 100%, and income percentiles loosely.

Money income and the official poverty measure only: the ACS cannot check taxes, credits or the SPM.

    uv run python scripts/fetch_nowcast_inputs.py
    uv run python analyses/nowcast_backtest.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from tax_modeler.calibration.bounded_raking import calibrate

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "data" / "artifacts" / "nowcast_backtest"
RAW = REPO / "packages" / "data" / "raw"
DATA = REPO / "packages" / "census_forecaster" / "src" / "census_forecaster" / "data"
CHECKS = REPO / "data" / "nowcast" / "checks_2025.csv"
OUT = REPO / "reports" / "nowcast_backtest"

#: (base file, target year). 2020 has no standard one-year file, so 2021 is two years ahead.
TESTS = [("2014", 2015), ("2015", 2016), ("2016", 2017), ("2017", 2018), ("2018", 2019), ("2019", 2021),
         ("2021", 2022), ("2022", 2023), ("2023", 2024), ("2018-2022", 2024)]
FIRST_TABLES = 2022
AREAS = ("State", "Honolulu", "Hawaii", "Maui and Kauai")
#: SSA cost-of-living adjustment paid from January of each year, percent.
COLA = {2015: 1.7, 2016: 0.0, 2017: 0.3, 2018: 2.0, 2019: 2.8, 2020: 1.6, 2021: 1.3, 2022: 5.9, 2023: 8.7, 2024: 3.2, 2025: 2.5}
EARNED, BENEFITS, FLAT, OTHER = ("WAGP", "SEMP"), ("SSP", "SSIP"), ("PAP",), ("RETP", "INTP", "OIP")
RATES = ("poverty_all", "poverty_child", "poverty_65up", "deep_poverty", "below_200", "child_below_200")
DOLLARS = ("median_income", "p20_income", "p80_income")
INCOME_EDGES = (25_000, 50_000, 75_000, 100_000, 150_000, 200_000)
GEOIDS = {"Honolulu": ("15003",), "Hawaii": ("15001",), "Maui and Kauai": ("15007", "15009")}


# ── inputs ─────────────────────────────────────────────────────────────────────────────────────────────────

def growth_inputs() -> tuple[dict[int, float], dict[int, float]]:
    """(U.S. CPI-U annual average, Hawaiʻi average annual pay) by year."""
    points = json.loads((DATA / "bls_panel" / "cpi_panel.json").read_text())["series"]["CUUR0000SA0"]
    points = points if isinstance(points, list) else points["observations"]
    cpi = pd.DataFrame(points).query("period != 'M13'").groupby("year")["value"].mean().to_dict()
    pay = json.loads((DATA / "anchors" / "qcew_hawaii_wages.json").read_text())["values_by_year"]
    return {int(k): float(v) for k, v in cpi.items()}, {int(k): float(v) for k, v in pay.items()}


def income_factors(base: int, target: int, method: str, cpi: dict, pay: dict) -> dict[str, float]:
    """Growth from ``base`` to ``target`` for each kind of income, and for the poverty line (``line``)."""
    prices = cpi[target] / cpi[base]
    if method == "no_change":
        return dict.fromkeys(("earned", "benefits", "flat", "other", "line"), prices)
    cola = float(np.prod([1 + COLA[y] / 100 for y in range(base + 1, target + 1)]))
    earned = pay[target] / pay[base] if method == "same_pay" else (pay[base] / pay[base - 1]) ** (target - base)
    return dict(earned=earned, benefits=cola, flat=1.0, other=prices, line=prices)


def _read(path: Path, want: set[str]) -> pd.DataFrame:
    def read(f):
        # 2014 writes blanks as runs of spaces, which would otherwise load incomes as text
        d = pd.read_csv(f, usecols=lambda c: c.upper() in want, dtype={"SERIALNO": str}, low_memory=False, skipinitialspace=True)
        d = d.rename(columns=str.upper)
        text = [c for c in d if c != "SERIALNO" and not pd.api.types.is_numeric_dtype(d[c])]
        if text:
            raise ValueError(f"{path.name}: columns read as text: {text}")
        return d
    if path.suffix != ".zip":
        return read(path)
    with zipfile.ZipFile(path) as z:
        return read(z.open(next(n for n in z.namelist() if n.lower().endswith(".csv"))))


def load(base: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Households and people of one file, incomes in the file's last-year dollars, with replicate weights."""
    if base == "2018-2022":
        h_path, p_path = RAW / "pums" / "psam_h15.csv", RAW / "pums" / "psam_p15.csv"
    elif base == "2024":
        h_path, p_path = RAW / "pums_2024_1yr" / "psam_h15.csv", RAW / "pums_2024_1yr" / "psam_p15.csv"
    else:
        h_path, p_path = WORK / f"{base}_h.zip", WORK / f"{base}_p.zip"
    reps = range(1, 81)
    h = _read(h_path, {"SERIALNO", "PUMA", "PUMA10", "PUMA20", "ADJINC", "HINCP", "FS", "HHT", "WGTP"} | {f"WGTP{i}" for i in reps})
    p = _read(p_path, {"SERIALNO", "AGEP", "POVPIP", "PWGTP", *EARNED, *BENEFITS, *FLAT, *OTHER} | {f"PWGTP{i}" for i in reps})
    if "PUMA" not in h:
        h["PUMA"] = h[["PUMA10", "PUMA20"]].max(axis=1)           # the one that does not apply is negative
    h["area"] = h["PUMA"].astype(int).map(lambda c: {100: "Maui and Kauai", 200: "Hawaii"}.get(c, "Honolulu"))
    h["income"] = h["HINCP"] * h["ADJINC"] / 1e6
    p = p.merge(h[["SERIALNO", "area"]], on="SERIALNO", validate="m:1")
    # Ratios are whole numbers: spread each inside its point, or a tiny change would tip everyone at exactly 100.
    p["POVPIP"] += np.random.default_rng(0).random(len(p))
    return h.reset_index(drop=True), p


# ── methods ────────────────────────────────────────────────────────────────────────────────────────────────

def move(h: pd.DataFrame, p: pd.DataFrame, f: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Grow every household's income by its own mix of income; poverty ratios move by that over the line."""
    parts = pd.DataFrame({k: p[list(c)].fillna(0).sum(axis=1) for k, c in
                          (("earned", EARNED), ("benefits", BENEFITS), ("flat", FLAT), ("other", OTHER))})
    parts = parts.groupby(p["SERIALNO"]).sum()
    before = parts.sum(axis=1)
    after = sum(parts[k] * f[k] for k in parts)
    factor = (after / before).where((before > 0) & (parts.min(axis=1) >= 0), f["other"])
    h, p = h.copy(), p.copy()
    h["income"] *= h["SERIALNO"].map(factor).fillna(f["other"])
    p["POVPIP"] *= p["SERIALNO"].map(factor).fillna(f["other"]) / f["line"]
    return h, p


def table(year: int, name: str) -> pd.DataFrame:
    t = pd.read_csv(WORK / "tables" / f"{year}-{name}.dat", sep="|", dtype={"GEO_ID": str}).set_index("GEO_ID")
    t = t[[c for c in t if "_E" in c]]
    return t.rename(columns=lambda c: int(c.split("_E")[1])).apply(pd.to_numeric, errors="coerce")


def _areas(year: int, name: str) -> dict[str, pd.Series]:
    """Table cells by area; an area with an unpublished county is left out, a blank cell stays blank."""
    t = table(year, name)
    rows = {a: [f"0500000US{g}" for g in ids] for a, ids in GEOIDS.items()} | {"State": ["0400000US15"]}
    return {a: t.loc[ids].sum(skipna=False) for a, ids in rows.items() if set(ids) <= set(t.index)}


def published_targets(year: int) -> dict[tuple[str, str], float]:
    """Household and person counts to match, by area. Maui and Kauai share a survey area, so they are added."""
    inc, pov, snap, fam = (_areas(year, n) for n in ("b19001", "b17001", "b22003", "b11001"))
    bins = [range(2, 6), range(6, 11), range(11, 13), (13,), (14, 15), (16,), (17,)]
    ages = {"child": range(6), "adult": range(6, 11), "65up": range(11, 13)}
    t = {}
    for a in GEOIDS:
        for i, cols in enumerate(bins):
            t[a, f"income_{i}"] = inc[a][list(cols)].sum()
        for g, off in ages.items():
            t[a, f"poor_{g}"] = pov[a][[s + o for s in (4, 18) for o in off]].sum()
            t[a, f"all_{g}"] = t[a, f"poor_{g}"] + pov[a][[s + o for s in (33, 47) for o in off]].sum()
        t[a, "snap"] = snap[a][2]
        t[a, "family"] = fam[a][2]
    return t


def match(h: pd.DataFrame, p: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Reweight households (people follow their household) to the published tables of ``year``."""
    targets = published_targets(year)
    hh = h[(h["WGTP"] > 0) & h["income"].notna()].set_index("SERIALNO")
    age = np.select([p["AGEP"] < 18, p["AGEP"] >= 65], ["child", "65up"], "adult")
    cols, goal = {}, []
    for a in GEOIDS:
        here = (hh["area"] == a).to_numpy()
        band = np.digitize(hh["income"], INCOME_EDGES)
        for i in range(len(INCOME_EDGES) + 1):
            cols[a, f"income_{i}"] = (here & (band == i)).astype(float)
        cols[a, "snap"] = (here & (hh["FS"] == 1)).astype(float)
        cols[a, "family"] = (here & hh["HHT"].isin([1, 2, 3])).astype(float)
        for g in ("child", "adult", "65up"):
            for name, who in (("all", p["POVPIP"].notna()), ("poor", p["POVPIP"] < 100)):
                pick = who & (p["area"] == a) & (age == g)
                people = p["PWGTP"].where(pick, 0).groupby(p["SERIALNO"]).sum()
                cols[a, f"{name}_{g}"] = (people.reindex(hh.index).fillna(0) / hh["WGTP"]).to_numpy()
                # people outside households (dorms, shelters) keep their weight
                targets[a, f"{name}_{g}"] -= people[~people.index.isin(hh.index)].sum()
    for k in cols:
        goal.append(targets[k])
    res = calibrate(hh["WGTP"], np.column_stack(list(cols.values())), goal, names=[f"{a}|{n}" for a, n in cols], tol=1e-4)
    ratio = pd.Series(res.ratios, index=hh.index)
    h, p = h.copy(), p.copy()
    h["WGTP"] = h["WGTP"] * h["SERIALNO"].map(ratio).fillna(1.0)
    p["PWGTP"] = p["PWGTP"] * p["SERIALNO"].map(ratio).fillna(1.0)
    note = dict(exact=res.exact, worst_miss_pct=100 * res.max_abs_relative_miss, min_ratio=float(ratio.min()),
                max_ratio=float(ratio.max()), effective_share=res.effective_sample_size(hh["WGTP"]) /
                (hh["WGTP"].sum() ** 2 / (hh["WGTP"] ** 2).sum()))
    return h, p, note


# ── measures ───────────────────────────────────────────────────────────────────────────────────────────────

def _quantile(v: np.ndarray, w: np.ndarray, q: float) -> float:
    c = np.cumsum(w)
    return float(np.interp(q * c[-1], c - w / 2, v))


def measure(h: pd.DataFrame, p: pd.DataFrame, rep: int | str = "") -> dict[tuple[str, str], float]:
    out = {}
    hh = h[h["income"].notna()].sort_values("income")
    pp = p[p["POVPIP"].notna()]
    for a in AREAS:
        x = hh if a == "State" else hh[hh["area"] == a]
        v, w = x["income"].to_numpy(float), x[f"WGTP{rep}"].to_numpy(float)
        for name, q in (("median_income", .5), ("p20_income", .2), ("p80_income", .8)):
            out[a, name] = _quantile(v, w, q)
        y = pp if a == "State" else pp[pp["area"] == a]
        r, w, age = y["POVPIP"].to_numpy(float), y[f"PWGTP{rep}"].to_numpy(float), y["AGEP"].to_numpy()
        for name, line, who in (("poverty_all", 100, age >= 0), ("poverty_child", 100, age < 18), ("poverty_65up", 100, age >= 65),
                                ("deep_poverty", 50, age >= 0), ("below_200", 200, age >= 0), ("child_below_200", 200, age < 18)):
            out[a, name] = 100 * (w * ((r < line) & who)).sum() / (w * who).sum()
    return out


def standard_errors(h: pd.DataFrame, p: pd.DataFrame, full: dict) -> dict:
    """Census successive-difference replicates: sqrt(4/80 x sum of squared deviations)."""
    sq = dict.fromkeys(full, 0.0)
    for i in range(1, 81):
        m = measure(h, p, i)
        for k in sq:
            sq[k] += (m[k] - full[k]) ** 2
    return {k: float(np.sqrt(v * 4 / 80)) for k, v in sq.items()}


def published(year: int) -> dict[tuple[str, str], float]:
    """The measures the published one-year tables give directly (the detailed one skips Kauaʻi from 2024)."""
    out = {}
    for a, t in _areas(year, "b17001").items():
        poor = {"child": range(6), "65up": (11, 12), "all": range(13)}
        for g, off in poor.items():
            below, above = (t[[s + o for s in starts for o in off]].sum() for starts in ((4, 18), (33, 47)))
            out[a, f"poverty_{g}"] = 100 * below / (below + above)
    for a, t in _areas(year, "b17024").items():
        groups = [2 + 13 * i for i in range(10)]
        for name, last, which in (("deep_poverty", 1, groups), ("below_200", 8, groups), ("child_below_200", 8, groups[:3])):
            out[a, name] = 100 * sum(t[s + k] for s in which for k in range(1, last + 1)) / sum(t[s] for s in which)
    for a, t in _areas(year, "b19013").items():
        if a != "Maui and Kauai":                    # medians do not add
            out[a, "median_income"] = float(t[1])
    return out


# ── running ────────────────────────────────────────────────────────────────────────────────────────────────

def estimates(base: str, target: int, h, p, cpi, pay) -> tuple[dict[str, dict], dict | None]:
    year = int(base[-4:])
    out = {m: measure(*move(h, p, income_factors(year, target, m, cpi, pay))) for m in ("no_change", "prior_pay", "same_pay")}
    note = None
    if target >= FIRST_TABLES:
        hm, pm, note = match(*move(h, p, income_factors(year, target, "same_pay", cpi, pay)), target)
        out["matched"] = measure(hm, pm)
    return out, note


def error(metric: str, estimate: float, actual: float) -> float:
    """Points for a rate, percent for an income."""
    return estimate - actual if metric in RATES else 100 * (estimate / actual - 1)


def run() -> dict[str, pd.DataFrame]:
    cpi, pay = growth_inputs()
    files, cache, rows, notes = {}, {}, [], []
    for base in {b for b, _ in TESTS} | {str(t) for _, t in TESTS}:
        h, p = files[base] = load(base)
        full = measure(h, p)
        cache[base] = full, standard_errors(h, p, full)
    for base, target in TESTS:
        actual, actual_se = cache[str(target)]
        base_full, base_se = cache[base]
        est, note = estimates(base, target, *files[base], cpi, pay)
        if note:
            notes.append(dict(base=base, target=target, **note))
        for method, values in est.items():
            for (area, metric), v in values.items():
                se = np.hypot(actual_se[area, metric], base_se[area, metric] * v / base_full[area, metric])
                rows.append(dict(base=base, target=target, method=method, area=area, metric=metric, estimate=v,
                                 actual=actual[area, metric], error=error(metric, v, actual[area, metric]),
                                 noise_se=se if metric in RATES else 100 * se / actual[area, metric]))
    scores = pd.DataFrame(rows)

    est, note = estimates("2024", 2025, *files["2024"], cpi, pay)
    done = scores[(scores["target"] >= FIRST_TABLES) & (scores["base"] != "2018-2022")]
    against = [dict(target=r.target, method=r.method, area=r.area, metric=r.metric, estimate=r.estimate) for r in done.itertuples()]
    against += [dict(target=2025, method=m, area=a, metric=k, estimate=v) for m, e in est.items() for (a, k), v in e.items()]
    tables = {y: published(y) for y in range(FIRST_TABLES, 2026)}
    against = pd.DataFrame(against)
    against["published"] = [tables[t].get((a, k), np.nan) for t, a, k in zip(against["target"], against["area"], against["metric"], strict=True)]
    against = against.dropna()
    against["error"] = [error(k, e, t) for k, e, t in zip(against["metric"], against["estimate"], against["published"], strict=True)]
    notes.append(dict(base="2024", target=2025, **note))
    pub = published(2025)
    checks = pd.read_csv(CHECKS)
    now = [dict(area=a, metric=m, published=pub.get((a, m), np.nan), **{k: v[a, m] for k, v in est.items()})
           for a in AREAS for m in (*RATES, *DOLLARS)]
    now = pd.DataFrame(now)
    for source, col in (("SAIPE 2025", "saipe"), ("CPS ASEC 2026", "cps")):
        c = checks[checks["source"] == source].set_index(["area", "metric"])
        for part in ("value", "low90", "high90"):
            now[f"{col}_{part}"] = [c[part].get((a, m), np.nan) for a, m in zip(now["area"], now["metric"], strict=True)]
    return dict(scores=scores, summary=summarise(scores), against_published=against, estimate_2025=now, matching=pd.DataFrame(notes))


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error by method, and what two perfect surveys would differ by from sampling alone."""
    d = scores.assign(abs_error=scores["error"].abs(), noise=scores["noise_se"] * np.sqrt(2 / np.pi))
    rows = []
    for group, part, methods in (("year ahead, 9 tests", d[d["base"] != "2018-2022"], ("no_change", "prior_pay", "same_pay")),
                                 ("tables known, 2022-2024", d[(d["base"] != "2018-2022") & (d["target"] >= FIRST_TABLES)],
                                  ("no_change", "same_pay", "matched")),
                                 ("2018-2022 file to 2024", d[d["base"] == "2018-2022"], ("no_change", "same_pay", "matched"))):
        for (area, metric), g in part.groupby(["area", "metric"], sort=False):
            naive = g[g["method"] == "no_change"].set_index("target")["abs_error"]
            row = dict(group=group, area=area, metric=metric, tests=len(naive), noise=g[g["method"] == "no_change"]["noise"].mean())
            for m in methods:
                e = g[g["method"] == m].set_index("target")["abs_error"]
                row[m] = e.mean()
                if m != "no_change":
                    row[f"{m}_wins"] = int((e < naive).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in run().items():
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4f", lineterminator="\n")
        if name != "scores":
            print(f"\n{name}\n{frame[frame['area'].eq('State')].round(2).to_string(index=False) if 'area' in frame else frame.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
