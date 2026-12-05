"""Monthly state revenue tracker: fiscal-year-to-date collections of the four
major taxes against last year and against the Council on Revenues.

Sources
-------
* The DOTAX monthly bundle (``census_forecaster/data/dotax_monthly``), every
  month from July 2013 to the last one DOTAX posted its monthly report for
  (December 2025). Cash by deposit month.
* The DOTAX Collections Portal (``data/monthly_portal.json``, fetched by
  ``state_revenue.scripts.refresh_monthly_portal``), July 2025 on, the four
  major taxes only, preliminary after the bundle's last month.
* The Council on Revenues' line items (``state_revenue.cor``), latest meeting.

The series per tax is the bundle through its last complete month and the
portal after. The two agree on the months they share (the refresh script
refuses to write otherwise).

How growth is compared
----------------------
Collections here are gross by tax; the Council forecasts the general fund's
part. Levels are never compared across the two. Growth rates are, and only
where the general fund's share of the tax's collections has held steady: the
share (Council actual / DOTAX gross, by fiscal year) is computed for the last
:data:`SHARE_YEARS` actual years and the comparison is marked ``share_stable``
when it moved by no more than :data:`SHARE_TOLERANCE`. Where it is not (a
tax whose fixed-dollar funds change what is left for the general fund), the
Council's growth is shown but not read as a like-for-like target.

The historical band
-------------------
For each complete fiscal year in the bundle (excluding pandemic years,
:data:`EXCLUDED_FYS`, and the year after each, whose growth is measured off a
pandemic base) and month ``m`` of the fiscal year, the full-year growth
minus the growth of the first ``m`` months. The band is that difference's 5th
and 95th percentile when at least :data:`MIN_YEARS_FOR_PERCENTILES` years
remain, otherwise its minimum and maximum (the method is recorded).

    python -m state_revenue.tracker --write site/data/revenue-tracker
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from importlib.resources import files
from pathlib import Path

import numpy as np

from state_revenue.cor import CorForecast, load_cor_forecasts

TAXES = ("general_excise", "individual_income", "transient_accommodations", "corporate_income")
LABELS = {
    "general_excise": "General excise and use",
    "individual_income": "Individual income",
    "transient_accommodations": "Transient accommodations",
    "corporate_income": "Corporate income",
    "four_major": "Four major taxes",
}
#: Pandemic fiscal years left out of the historical band.
EXCLUDED_FYS = (2020, 2021)
MIN_YEARS_FOR_PERCENTILES = 10
BAND_PERCENTILES = (5, 95)
#: The general fund's share of a tax is read over this many actual years, and
#: counts as stable if it moved by at most this much (a fraction of the tax).
SHARE_YEARS = 4
SHARE_TOLERANCE = 0.02

PORTAL_PATH = Path(__file__).resolve().parent / "data" / "monthly_portal.json"
MONTH_NAMES = ("July", "August", "September", "October", "November", "December",
               "January", "February", "March", "April", "May", "June")

# The bundle's series that make up each tax (refunds are stored negative).
_BUNDLE_PARTS = {
    "general_excise": ("ge_use",),
    "individual_income": ("ind_wh", "ind_est", "ind_ret", "ind_refunds"),
    "transient_accommodations": ("tat",),
    "corporate_income": ("corp_est", "corp_ret", "corp_refunds"),
}


# ---------------------------------------------------------------------------
# months and fiscal years
# ---------------------------------------------------------------------------

def month_range(first: str, last: str) -> list[str]:
    """Every ``YYYY-MM`` from ``first`` to ``last``."""
    y, m = int(first[:4]), int(first[5:])
    out = []
    while f"{y:04d}-{m:02d}" <= last:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def fiscal_year(month: str) -> int:
    """Fiscal year (July to June) a month falls in: 2026-07 is FY2027."""
    return int(month[:4]) + (1 if int(month[5:]) >= 7 else 0)


def fy_months(fy: int) -> list[str]:
    return month_range(f"{fy - 1}-07", f"{fy}-06")


def fy_position(month: str) -> int:
    """1 for July through 12 for June."""
    m = int(month[5:])
    return m - 6 if m >= 7 else m + 6


# ---------------------------------------------------------------------------
# the monthly series
# ---------------------------------------------------------------------------

def bundle_monthly() -> tuple[dict[str, dict[str, float]], str]:
    """The monthly bundle's complete months as ``{month: {tax: USD}}`` and the
    last of them. A month is complete when every series the four taxes need
    is there (January to June 2026 hold only the general excise allocation)."""
    path = files("census_forecaster") / "data" / "dotax_monthly" / "collections.json"
    raw = json.loads(path.read_text())["monthly"]
    need = {p for parts in _BUNDLE_PARTS.values() for p in parts}
    out = {}
    for m in sorted(raw):
        if need <= set(raw[m]):
            out[m] = {tax: float(sum(raw[m][p] for p in parts)) for tax, parts in _BUNDLE_PARTS.items()}
    last = max(out)
    return out, last


def load_portal() -> dict:
    return json.loads(PORTAL_PATH.read_text())


def monthly_series(portal: dict | None = None) -> tuple[dict[str, dict[str, float]], set[str]]:
    """``({month: {tax: USD}}, preliminary months)``: the bundle through its
    last complete month, the portal after."""
    bundle, last = bundle_monthly()
    portal = portal if portal is not None else load_portal()
    series = dict(bundle)
    preliminary: set[str] = set()
    for m, vals in sorted(portal["months"].items()):
        if m > last:
            series[m] = {t: float(vals[t]) for t in TAXES}
            if vals.get("preliminary", True):
                preliminary.add(m)
    return series, preliminary


def _total(series: dict[str, dict[str, float]], tax: str):
    """``{month: value}`` for one tax, or the sum of the four."""
    if tax == "four_major":
        return {m: sum(v[t] for t in TAXES) for m, v in series.items()}
    return {m: v[tax] for m, v in series.items()}


# ---------------------------------------------------------------------------
# sums and growth
# ---------------------------------------------------------------------------

def fytd(values: dict[str, float], fy: int, n: int) -> float | None:
    """The first ``n`` months of fiscal year ``fy``; None if one is missing."""
    ms = fy_months(fy)[:n]
    if any(m not in values for m in ms):
        return None
    return sum(values[m] for m in ms)


def growth(now: float, before: float) -> float:
    return now / before - 1


def historical_band(values: dict[str, float], n: int, fys: list[int], *,
                    exclude: tuple[int, ...] = EXCLUDED_FYS) -> dict:
    """How far the full-year growth landed from growth through month ``n`` in
    past complete years (``fys``, less ``exclude`` and the year after each).

    Returns ``{"method", "n_years", "low", "high", "years"}`` with ``low`` and
    ``high`` in percentage points of the full-year minus the year-to-date
    growth, and ``years`` the per-year differences."""
    diffs: dict[int, float] = {}
    for y in fys:
        if y in exclude or y - 1 in exclude:
            # a year measured off a pandemic year's base (FY2022 off FY2021,
            # when transient accommodations collected a fraction of normal)
            # grows by an amount that says nothing about the usual gap
            continue
        a, b = fytd(values, y, n), fytd(values, y - 1, n)
        full, prior_full = fytd(values, y, 12), fytd(values, y - 1, 12)
        if None in (a, b, full, prior_full):
            continue
        diffs[y] = 100 * (growth(full, prior_full) - growth(a, b))
    if not diffs:
        raise ValueError("no complete fiscal years for the band")
    arr = np.array(list(diffs.values()))
    if len(arr) >= MIN_YEARS_FOR_PERCENTILES:
        lo, hi = (float(np.percentile(arr, p)) for p in BAND_PERCENTILES)
        method = f"{BAND_PERCENTILES[0]}th to {BAND_PERCENTILES[1]}th percentile"
    else:
        lo, hi = float(arr.min()), float(arr.max())
        method = f"minimum to maximum (fewer than {MIN_YEARS_FOR_PERCENTILES} years)"
    return {"method": method, "n_years": len(arr), "low": lo, "high": hi,
            "years": {str(y): d for y, d in sorted(diffs.items())}}


def needed_growth(values: dict[str, float], fy: int, n: int, target_growth: float) -> float | None:
    """Growth over the same months of last year that the rest of the fiscal
    year must average for the full year to grow ``target_growth``."""
    prior_full, prior_ytd, ytd = fytd(values, fy - 1, 12), fytd(values, fy - 1, n), fytd(values, fy, n)
    if None in (prior_full, prior_ytd, ytd) or prior_full == prior_ytd:
        return None
    return (prior_full * (1 + target_growth) - ytd) / (prior_full - prior_ytd) - 1


# ---------------------------------------------------------------------------
# the Council on Revenues
# ---------------------------------------------------------------------------

def _cor_level(f: CorForecast, fy: int, key: str) -> float | None:
    row = f.base.get(fy) or f.estimates.get(fy)
    return None if row is None else float(row[key])


def cor_growth(f: CorForecast, fy: int, tax: str) -> float | None:
    """The Council's general fund growth for fiscal year ``fy``, one tax or the
    four together."""
    keys = TAXES if tax == "four_major" else (tax,)
    now = [_cor_level(f, fy, k) for k in keys]
    before = [_cor_level(f, fy - 1, k) for k in keys]
    if None in now or None in before:
        return None
    return sum(now) / sum(before) - 1


def cor_actual(forecasts: tuple[CorForecast, ...], fy: int, tax: str) -> float | None:
    """The general fund's actual for ``fy`` (USD) from the latest meeting that
    carries it as a BASE year."""
    keys = TAXES if tax == "four_major" else (tax,)
    for f in reversed(forecasts):
        if fy in f.base:
            return 1000.0 * sum(f.base[fy][k] for k in keys)
    return None


def general_fund_share(values: dict[str, float], forecasts: tuple[CorForecast, ...], tax: str,
                       last_fy: int, years: int = SHARE_YEARS) -> dict:
    """The Council's general fund actual over DOTAX gross collections, for the
    last ``years`` complete fiscal years up to ``last_fy``, and whether it held."""
    shares = {}
    for fy in range(last_fy - years + 1, last_fy + 1):
        gross, gf = fytd(values, fy, 12), cor_actual(forecasts, fy, tax)
        if gross and gf:
            shares[str(fy)] = gf / gross
    stable = len(shares) == years and max(shares.values()) - min(shares.values()) <= SHARE_TOLERANCE
    return {"by_fy": shares, "stable": bool(stable)}


# ---------------------------------------------------------------------------
# the tracker
# ---------------------------------------------------------------------------

CAVEATS = (
    "Act 46 (2024) cut individual income tax brackets in steps from tax year 2025, which lowers withholding "
    "growth against earlier years; the historical band comes from years before the cuts and does not allow for it.",
    "Corporate income collections swing with refunds and large estimated payments, so its year-to-date growth "
    "says little this early in the year.",
    "Collections are cash by deposit month. The timing of estimated-tax due dates and filing season moves "
    "money between months, so a few months of year-to-date growth can mislead.",
    "Months after December 2025 are preliminary: the dashboard reports them as it receives them and DOTAX may revise them.",
    "The Council forecasts the general fund's part of each tax; these figures are gross collections. Growth "
    "rates are compared, never levels, and only where the general fund's share has held steady.",
)


def build_tracker(series: dict[str, dict[str, float]], preliminary: set[str],
                  forecasts: tuple[CorForecast, ...], *, bundle_last: str,
                  exclude: tuple[int, ...] = EXCLUDED_FYS, today: date | None = None) -> dict:
    """The tracker's numbers as a JSON-able dict."""
    as_of = max(m for m, v in series.items() if all(t in v for t in TAXES))
    fy, n = fiscal_year(as_of), fy_position(as_of)
    cor = forecasts[-1]
    # complete fiscal years of the bundle (not the preliminary portal months) whose predecessor is complete too
    complete = {y for y in range(fiscal_year(min(series)), fiscal_year(bundle_last) + 1)
                if all(m in series and m <= bundle_last for m in fy_months(y))}
    band_fys = sorted(y for y in complete if y - 1 in complete)
    last_actual_fy = band_fys[-1]
    out_taxes = {}
    for tax in (*TAXES, "four_major"):
        vals = _total(series, tax)
        now, before = fytd(vals, fy, n), fytd(vals, fy - 1, n)
        if now is None or before is None:
            raise ValueError(f"{tax}: months missing for FY{fy} or FY{fy - 1} through {as_of}")
        g = growth(now, before)
        cg = cor_growth(cor, fy, tax)
        share = general_fund_share(vals, forecasts, tax, last_actual_fy)
        band = historical_band(vals, n, band_fys, exclude=exclude)
        need = needed_growth(vals, fy, n, cg) if cg is not None else None
        out_taxes[tax] = {
            "label": LABELS[tax],
            "fytd": now,
            "prior_fytd": before,
            "growth_pct": 100 * g,
            "cor_growth_pct": None if cg is None else 100 * cg,
            "needed_growth_pct": None if need is None else 100 * need,
            "gf_share": share,
            "band": {
                **band,
                # where the full year would land if this year's gap is like a past year's
                "full_year_low_pct": 100 * g + band["low"],
                "full_year_high_pct": 100 * g + band["high"],
            },
        }
    total = _total(series, "four_major")
    cur = [total.get(m) for m in fy_months(fy)[:n]]
    prev = [total.get(m) for m in fy_months(fy - 1)]
    cum_cur = list(np.cumsum(cur))
    cum_prev = list(np.cumsum(prev))
    fy_label = f"FY{fy}"
    return {
        "generated": (today or date.today()).isoformat(),
        "as_of_month": as_of,
        "as_of_label": f"{MONTH_NAMES[n - 1]} {as_of[:4]}",
        "fytd_label": (f"July {fy - 1}" if n == 1
                       else f"July {fy - 1} to {MONTH_NAMES[n - 1]} {as_of[:4]}"),
        "fiscal_year": fy,
        "fiscal_year_label": fy_label,
        "months_in_fy": n,
        "latest_month_preliminary": as_of in preliminary,
        "preliminary_months": sorted(preliminary),
        "bundle_last_complete_month": bundle_last,
        "cor_meeting": cor.meeting.isoformat(),
        "taxes": out_taxes,
        "chart": {
            "months": [MONTH_NAMES[i][:3] for i in range(12)],
            "current_label": fy_label,
            "prior_label": f"FY{fy - 1}",
            "current_cumulative": cum_cur,
            "prior_cumulative": cum_prev,
        },
        "params": {
            "excluded_fiscal_years": list(exclude),
            "band_fiscal_years": band_fys,
            "band_percentiles": list(BAND_PERCENTILES),
            "min_years_for_percentiles": MIN_YEARS_FOR_PERCENTILES,
            "share_years": SHARE_YEARS,
            "share_tolerance": SHARE_TOLERANCE,
        },
        "caveats": list(CAVEATS),
    }


def cor_attachment_url(meeting: date) -> str | None:
    """Where DOTAX posts the line items of the Council's ``meeting``."""
    from state_revenue.cor import DATA_PATH
    for m in json.loads(DATA_PATH.read_text())["meetings"]:
        if m["meeting"] == meeting.isoformat():
            return m.get("url")
    return None


def monthly_csv(series: dict[str, dict[str, float]], preliminary: set[str]) -> str:
    """The series behind the tracker, one row per month."""
    rows = ["month,fiscal_year," + ",".join(TAXES) + ",four_major,preliminary"]
    for m in sorted(series):
        v = series[m]
        if not all(t in v for t in TAXES):
            continue
        rows.append(",".join([m, str(fiscal_year(m)), *(f"{v[t]:.2f}" for t in TAXES),
                              f"{sum(v[t] for t in TAXES):.2f}", str(m in preliminary).lower()]))
    return "\n".join(rows) + "\n"


def current_tracker(today: date | None = None) -> dict:
    series, preliminary = monthly_series()
    _, last = bundle_monthly()
    data = build_tracker(series, preliminary, load_cor_forecasts(), bundle_last=last, today=today)
    data["cor_source_url"] = cor_attachment_url(date.fromisoformat(data["cor_meeting"]))
    data["portal_fetch_date"] = load_portal()["fetch_date"]
    return data


def render(data: dict) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", metavar="DIR", help="write DIR/tracker.json (site/data/revenue-tracker)")
    args = ap.parse_args(argv)
    data = current_tracker()
    if args.write:
        out = Path(args.write)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "tracker.json"
        old = json.loads(path.read_text()) if path.exists() else None
        # keep the files (and their dates) when nothing the tracker says changed
        if old is not None:
            old_cmp, new_cmp = dict(old), dict(data)
            for k in ("generated", "portal_fetch_date"):
                old_cmp.pop(k, None), new_cmp.pop(k, None)
            if old_cmp == new_cmp:
                print(f"{path} unchanged ({data['fiscal_year_label']} through {data['as_of_label']})")
                return 0
        series, preliminary = monthly_series()
        (out / "monthly.csv").write_text(monthly_csv(series, preliminary))
        path.write_text(render(data))
        print(f"wrote {path} ({data['fiscal_year_label']} through {data['as_of_label']})")
    else:
        sys.stdout.write(render(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
