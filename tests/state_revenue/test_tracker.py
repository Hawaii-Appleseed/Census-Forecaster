"""The monthly tracker: fiscal-year arithmetic, needed growth, the historical band."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from state_revenue import tracker
from state_revenue.cor import CorForecast, load_cor_forecasts
from state_revenue.tracker import TAXES, fy_months, month_range

REPO = Path(__file__).resolve().parents[2]
MEETING = date(2026, 9, 3)


def test_fiscal_year_arithmetic():
    assert tracker.fiscal_year("2026-07") == 2027 and tracker.fiscal_year("2027-06") == 2027
    assert tracker.fy_position("2026-07") == 1 and tracker.fy_position("2027-06") == 12
    assert fy_months(2027)[0] == "2026-07" and fy_months(2027)[-1] == "2027-06"
    assert month_range("2025-11", "2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]


def flat(fy_values: dict[int, float], months_by_fy: dict[int, int] | None = None) -> dict[str, float]:
    """A monthly series where every month of a fiscal year has one value."""
    out = {}
    for fy, v in fy_values.items():
        for i, m in enumerate(fy_months(fy)):
            if months_by_fy is None or i < months_by_fy.get(fy, 12):
                out[m] = v
    return out


def test_fytd_and_needed_growth():
    # FY2026 is 100 a month; FY2027 has 4 months at 110
    vals = flat({2026: 100.0, 2027: 110.0}, {2027: 4})
    assert tracker.fytd(vals, 2027, 4) == 440 and tracker.fytd(vals, 2026, 4) == 400
    assert tracker.fytd(vals, 2027, 5) is None
    assert tracker.growth(440, 400) == pytest.approx(0.10)
    # full-year target +5% is 1260; 440 in hand; the other 8 months of last year were 800
    assert tracker.needed_growth(vals, 2027, 4, 0.05) == pytest.approx((1260 - 440) / 800 - 1)
    assert tracker.needed_growth(vals, 2027, 12, 0.05) is None      # nothing left to grow


def test_band_is_the_gap_between_full_year_and_year_to_date_growth():
    # FY2015 grows 10% in its first 4 months and 25% after, so the full year is 21.67%
    vals = flat({2014: 100.0})
    for i, m in enumerate(fy_months(2015)):
        vals[m] = 110.0 if i < 4 else 125.0
    b = tracker.historical_band(vals, 4, [2015], exclude=())
    full = (4 * 110 + 8 * 125) / 1200 - 1
    assert b["years"]["2015"] == pytest.approx(100 * (full - 0.10))
    assert b["n_years"] == 1 and b["low"] == b["high"]
    assert "minimum" in b["method"]


def series_with_gaps(first_fy: int, last_fy: int, gap):
    """FY(first-1) is 100 a month. Each later year's first 4 months run 5% over
    the same months a year earlier, and its other months run ``5% + gap(fy)``
    over theirs, so the full-year-minus-year-to-date difference is a known
    function of the year."""
    vals = flat({first_fy - 1: 100.0})
    for y in range(first_fy, last_fy + 1):
        for i, m in enumerate(fy_months(y)):
            prev = vals[fy_months(y - 1)[i]]
            vals[m] = prev * (1.05 if i < 4 else 1.05 + gap(y))
    return vals


def test_band_excludes_pandemic_years_and_the_year_after():
    vals = series_with_gaps(2015, 2025, lambda y: 0.01 * (y - 2015))
    fys = list(range(2015, 2026))
    b = tracker.historical_band(vals, 4, fys, exclude=(2020, 2021))
    assert set(b["years"]) == {str(y) for y in fys} - {"2020", "2021", "2022"}
    assert b["n_years"] == 8 and "minimum" in b["method"]
    assert b["low"] == min(b["years"].values()) and b["high"] == max(b["years"].values())


def test_band_uses_percentiles_with_ten_or_more_years():
    vals = series_with_gaps(2015, 2026, lambda y: 0.002 * ((y * 7) % 11))
    b = tracker.historical_band(vals, 4, list(range(2015, 2027)), exclude=())
    diffs = sorted(b["years"].values())
    assert b["n_years"] == 12 and "percentile" in b["method"]
    assert diffs[0] < b["low"] < b["high"] < diffs[-1]


def cor_forecast(growths: dict[str, float]) -> CorForecast:
    """A Council meeting whose FY2027 differs from FY2026 by ``growths`` per tax."""
    keys = (*TAXES, "total")
    return CorForecast(meeting=MEETING,
                       base={2026: {k: 1000 for k in keys}},
                       estimates={2027: {k: 1000 * (1 + growths.get(k, 0.0)) for k in keys}})


def test_cor_growth_for_one_tax_and_the_four_together():
    f = cor_forecast({"general_excise": 0.10, "individual_income": -0.10})
    assert tracker.cor_growth(f, 2027, "general_excise") == pytest.approx(0.10)
    assert tracker.cor_growth(f, 2027, "four_major") == pytest.approx(0.0)
    assert tracker.cor_growth(f, 2030, "general_excise") is None


def actuals_meeting(share_by_fy: dict[int, float]) -> CorForecast:
    """A meeting whose BASE general fund actuals are ``share`` of 1200 a year."""
    keys = (*TAXES, "total")
    return CorForecast(meeting=MEETING,
                       base={fy: {k: 1.2 * s for k in keys} for fy, s in share_by_fy.items()},
                       estimates={})


def test_general_fund_share_flags_a_share_that_moved():
    vals = flat({y: 100.0 for y in range(2021, 2026)})        # 1200 a year gross; COR is in thousands
    steady = actuals_meeting({y: 0.9 for y in range(2022, 2026)})
    s = tracker.general_fund_share(vals, (steady,), "general_excise", 2025)
    assert s["stable"] and list(s["by_fy"].values()) == pytest.approx([0.9] * 4)
    moving = actuals_meeting({y: 0.6 + 0.1 * (y - 2022) for y in range(2022, 2026)})
    assert not tracker.general_fund_share(vals, (moving,), "general_excise", 2025)["stable"]
    # a year the Council has no actual for cannot be called stable
    assert not tracker.general_fund_share(vals, (actuals_meeting({2025: 0.9}),), "general_excise", 2025)["stable"]


def synthetic_tracker(ytd_growth: float = 0.10):
    """Every tax grows 5% a year from 100 a month in FY2014; FY2027 has only
    four months, growing ``ytd_growth`` on the same months of FY2026."""
    series, level = {}, 100.0
    for fy in range(2014, 2027):
        for m in fy_months(fy):
            series[m] = {t: level for t in TAXES}
        level *= 1.05
    for m in fy_months(2027)[:4]:
        series[m] = {t: 100.0 * 1.05 ** 12 * (1 + ytd_growth) for t in TAXES}
    last = "2025-12"
    prelim = {m for m in series if m > last}
    forecast = cor_forecast({t: 0.05 for t in TAXES})
    return tracker.build_tracker(series, prelim, (forecast,), bundle_last=last, today=date(2026, 12, 4))


def test_build_tracker_on_a_synthetic_series():
    t = synthetic_tracker(0.10)
    assert t["fiscal_year"] == 2027 and t["months_in_fy"] == 4 and t["as_of_month"] == "2026-10"
    assert t["cor_meeting"] == "2026-09-03"
    ge, four = t["taxes"]["general_excise"], t["taxes"]["four_major"]
    assert ge["growth_pct"] == pytest.approx(10.0)
    assert ge["fytd"] == pytest.approx(4 * 100 * 1.05 ** 12 * 1.10)
    assert ge["prior_fytd"] == pytest.approx(4 * 100 * 1.05 ** 12)
    assert ge["cor_growth_pct"] == pytest.approx(5.0)
    # the year to date is ahead of a 5% year, so the other 8 months can grow less than 5%
    prior_full = 12 * 100 * 1.05 ** 12
    want = (prior_full * 1.05 - ge["fytd"]) / (prior_full - ge["prior_fytd"]) - 1
    assert ge["needed_growth_pct"] == pytest.approx(100 * want) and ge["needed_growth_pct"] < 5.0
    assert four["fytd"] == pytest.approx(sum(t["taxes"][k]["fytd"] for k in TAXES))
    # every complete year grew 5% in every month, so full-year growth never differs from early growth
    assert ge["band"]["low"] == pytest.approx(0.0, abs=1e-9) and ge["band"]["high"] == pytest.approx(0.0, abs=1e-9)
    assert ge["band"]["full_year_low_pct"] == pytest.approx(10.0)
    assert ge["gf_share"]["stable"] is False        # the synthetic Council has no actuals for these years
    assert t["chart"]["current_cumulative"][-1] == pytest.approx(four["fytd"])
    assert len(t["chart"]["current_cumulative"]) == 4 and len(t["chart"]["prior_cumulative"]) == 12
    assert t["latest_month_preliminary"] is True and t["caveats"]
    assert t["params"]["excluded_fiscal_years"] == [2020, 2021]
    assert t["params"]["band_fiscal_years"][0] == 2015 and t["params"]["band_fiscal_years"][-1] == 2025
    json.dumps(t)                                   # serialisable


def test_the_committed_tracker_data_matches_the_data_it_is_built_from():
    committed = json.loads((REPO / "site" / "data" / "revenue-tracker" / "tracker.json").read_text())
    fresh = tracker.current_tracker()
    for k in ("generated", "portal_fetch_date"):
        committed.pop(k, None), fresh.pop(k, None)
    assert committed == fresh, ("site/data/revenue-tracker/tracker.json is stale: run "
                                "`python -m state_revenue.tracker --write site/data/revenue-tracker` "
                                "and `python scripts/build_site.py`")


def test_the_real_series_joins_the_bundle_and_the_portal_without_a_gap():
    series, prelim = tracker.monthly_series()
    ms = sorted(series)
    assert ms == month_range(ms[0], ms[-1])
    assert ms[0] == "2013-07" and prelim and all(m > "2025-12" for m in prelim)
    assert load_cor_forecasts()[-1].meeting >= MEETING
