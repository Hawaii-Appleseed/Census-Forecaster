"""Scorers for the transient accommodations tax and the per-unit excises.

Each tax is a base times a rate. The base in a fiscal year is the phase 2
baseline's revenue over the rate in force (``rate_in``), or, where DOTAX
publishes it, the base itself grown with that baseline (the transient
accommodations base, fuel gallons by type, cigarettes from tobacco
collections by product). A change is the new rate
minus the old, times that base, for a whole fiscal year.

Rates come from the statute or DOTAX documents, not from memory (``python -m
tax_law check`` compares them with the statute):

- Transient accommodations: 9.25% to 2017 and 10.25% from January 1, 2018. Act
  96, SLH 2025 makes it 11% from January 1, 2026 through December 31, 2030 and
  10% after (HRS §237D-2(a)(6), (c)(4) and (e)). The Act also taxes cruise
  fares, which are not in the base.
- Rental motor vehicle surcharge: $5 a day plus 50 cents each January 1 from
  2022 through 2027, so $7.50 in 2026 and $8.00 from 2027 (HRS §251-2(a)).
  Tour vehicles and car sharing are taxed otherwise and are taken as part of
  the same base (they are small).
- Cigarettes: 16 cents each from July 1, 2011 and 18 cents from January 1,
  2026 (Act 95, SLH 2025; HRS §245-3(a)(11) and (12)).
- Fuel per gallon by type, and the environmental response tax per barrel and
  per MMBtu: each type's state tax over its gallons in DOTAX's calendar-year
  fuel report (``data/excise_bases.json``; the schedule has been unchanged
  since July 1, 2020).

Static by default. ``elasticity`` (of the taxed quantity to the tax-inclusive
price) applies where the price is known: the transient accommodations tax,
an ad valorem rate, and cigarettes and fuel at Hawaiʻi retail prices
(``retail_price``; DBEDT for fuel, CDC's Tax Burden on Tobacco for cigarettes).
Sourced low, middle and high values are in ``state_revenue.elasticities``. Liquor scores per gallon on NIAAA's gallons
(``score_liquor``). Motor vehicle and the rest take
``score_proportional``: a rate change of x% moves the line's revenue x%.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from functools import lru_cache

from state_revenue.general_excise import DATA, Score, burden_by_purchaser, shares
from state_revenue.ledger import load_ledger

#: (first day, rate). Each holds until the next one's first day.
SCHEDULES: dict[str, tuple[tuple[date, float], ...]] = {
    "transient_accommodations": (
        (date(2010, 7, 1), 0.0925),
        (date(2018, 1, 1), 0.1025),
        (date(2026, 1, 1), 0.1100),            # Act 96, SLH 2025: +0.75 points
        (date(2031, 1, 1), 0.1000),            # only the point for rail ends; Act 96's 10% has no end
    ),
    "rental_vehicle": (                        # dollars a day
        (date(2022, 1, 1), 5.50),
        (date(2023, 1, 1), 6.00),
        (date(2024, 1, 1), 6.50),
        (date(2025, 1, 1), 7.00),
        (date(2026, 1, 1), 7.50),
        (date(2027, 1, 1), 8.00),
    ),
    "cigarettes": ((date(2011, 7, 1), 0.16), (date(2026, 1, 1), 0.18)),      # dollars a cigarette
}


def rate_on(tax: str, day: date) -> float:
    """The rate in force on a day."""
    return [rate for first, rate in SCHEDULES[tax] if first <= day][-1]


def rate_in(tax: str, fiscal_year: int) -> float:
    """The rate in force over a fiscal year (July to June), weighted by days."""
    steps = SCHEDULES[tax]
    start, end = date(fiscal_year - 1, 7, 1), date(fiscal_year, 7, 1)
    total = 0.0
    for i, (first, rate) in enumerate(steps):
        until = steps[i + 1][0] if i + 1 < len(steps) else date.max
        lo, hi = max(first, start), min(until, end)
        if hi > lo:
            total += rate * (hi - lo).days
    days = (end - start).days
    if total == 0.0 and steps[0][0] >= end:
        raise ValueError(f"no {tax} rate before FY{fiscal_year}")
    return total / days


@lru_cache(maxsize=1)
def load_bases() -> dict:
    return json.loads((DATA / "excise_bases.json").read_text())


def _line(line: str, fiscal_year: int, baseline: dict[int, float] | None) -> float:
    """A line's revenue in a fiscal year, $ thousands: actual if reported, else baseline."""
    ledger = load_ledger("all")
    if fiscal_year in ledger.years and line in ledger[fiscal_year].lines:
        return float(ledger[fiscal_year].lines[line])
    if baseline is None:
        from state_revenue.baseline import build_baseline
        baseline = build_baseline("all").line(line)
    return baseline[fiscal_year]


def _growth(line: str, fiscal_year: int, data_fy: int, baseline: dict[int, float] | None) -> float:
    return _line(line, fiscal_year, baseline) / _line(line, data_fy, baseline)


# --- retail prices (for per-unit taxes) ------------------------------------------------

@lru_cache(maxsize=1)
def load_prices() -> dict:
    return json.loads((DATA / "retail_prices.json").read_text())


def retail_price(kind: str) -> tuple[float, str]:
    """The latest Hawaiʻi retail price with tax and its period: ``"gasoline"``
    and ``"diesel"`` in dollars a gallon (the mean of the last twelve months,
    DBEDT), ``"cigarettes"`` in dollars a pack (the last year CDC's Tax Burden
    on Tobacco carries). Prices are not projected: a rate change's response is
    measured against today's price."""
    d = load_prices()
    if kind == "cigarettes":
        year = max(d["cigarettes_per_pack"], key=int)
        return float(d["cigarettes_per_pack"][year]), year
    if kind not in d["fuel"]:
        raise KeyError(f"no retail price for {kind!r}; there are {sorted(d['fuel'])} and 'cigarettes'")
    months = sorted(d["fuel"][kind])[-12:]
    return sum(d["fuel"][kind][m] for m in months) / len(months), f"{months[0]} to {months[-1]}"


def response_range(kind: str, score: Callable[[float], Score]) -> dict[str, float]:
    """A change's state revenue, $ thousands, static and under the sourced low,
    middle and high elasticities for ``kind`` (``score`` takes the elasticity)."""
    from state_revenue.elasticities import get
    out = {"static": score(0.0).state}
    for name, value in get(kind).items():
        out[name] = score(value).state
    return out


def cigarette_range(per_cigarette: float, fiscal_year: int, *,
                    baseline: dict[int, float] | None = None) -> dict[str, float]:
    price, _ = retail_price("cigarettes")
    return response_range("cigarettes", lambda e: score_cigarettes(
        per_cigarette, fiscal_year, elasticity=e, pack_price=price, baseline=baseline))


def gasoline_range(new_rates: dict[str, float], fiscal_year: int) -> dict[str, float]:
    """For fuel rate changes: gasoline and highway diesel respond at the sourced
    gasoline elasticities and DBEDT's prices; other fuels stay static."""
    prices = {"gasoline": retail_price("gasoline")[0], "diesel_highway": retail_price("diesel")[0]}
    return response_range("gasoline", lambda e: score_fuel(new_rates, fiscal_year, elasticity=e,
                                                             prices=prices))


# --- transient accommodations ---------------------------------------------------

def tat_base(fiscal_year: int, *, baseline: dict[int, float] | None = None) -> dict[str, float]:
    """The transient accommodations tax base in a fiscal year, $ thousands:
    ``{"rooms", "timeshare"}``. DOTAX's reported base (gross rental proceeds,
    and timeshares' fair market rental value) for the years it publishes;
    later years grow the last one with the baseline's revenue over the rate
    in force. Collections run 1-3% above the liability on this base
    (penalties, assessments), which a rate change does not move."""
    years = {int(fy): v for fy, v in load_bases()["transient_accommodations"].items()}
    data_fy = fiscal_year if fiscal_year in years else max(years)
    row = years[data_fy]
    g = 1.0
    if fiscal_year != data_fy:
        g = ((_line("transient_accommodations", fiscal_year, baseline)
              / rate_in("transient_accommodations", fiscal_year))
             / (_line("transient_accommodations", data_fy, baseline)
                / rate_in("transient_accommodations", data_fy)))
    return {"rooms": row["base"] * g / 1e3, "timeshare": row["base_timeshare"] * g / 1e3}


def score_tat(rate: float, fiscal_year: int, *, elasticity: float = 0.0,
              baseline: dict[int, float] | None = None) -> Score:
    """Set the transient accommodations tax rate for a whole fiscal year.

    Base: :func:`tat_base` (rooms and timeshare, both taxed at the rate).
    ``elasticity`` is room nights' response to the price with tax (``-0.5``:
    a 1% higher price, 0.5% fewer nights). Who bears it: the input-output
    table's accommodation tax by final purchaser (visitors about 70%).
    """
    old = rate_in("transient_accommodations", fiscal_year)
    parts = tat_base(fiscal_year, baseline=baseline)
    base = parts["rooms"] + parts["timeshare"]
    quantity = 1.0 + elasticity * ((1 + rate) / (1 + old) - 1)
    delta = rate * base * quantity - old * base
    return Score(fiscal_year, delta, 0.0, shares(burden_by_purchaser(tax="state_tat")),
                 {"base": base, "base_timeshare": parts["timeshare"], "rate_in_force": old})


def tat_range(rate: float, fiscal_year: int, *,
              baseline: dict[int, float] | None = None) -> dict[str, float]:
    """The change in state revenue, $ thousands, with no response and under the
    sourced low, middle and high responses of room nights
    (``state_revenue.elasticities``)."""
    from state_revenue.elasticities import get
    out = {"static": score_tat(rate, fiscal_year, baseline=baseline).state}
    for name, value in get("transient_accommodations").items():
        out[name] = score_tat(rate, fiscal_year, elasticity=value, baseline=baseline).state
    return out


# --- fuel and the environmental response tax --------------------------------------

def fuel_rates() -> dict[str, float]:
    """State tax per unit by fuel type, from the calendar-year report."""
    return {k: v["state_tax"] / v["quantity"] for k, v in load_bases()["fuel"].items()
            if v["quantity"] > 0}


def score_fuel(new_rates: dict[str, float], fiscal_year: int, *,
               elasticity: float = 0.0, prices: dict[str, float] | None = None,
               baseline_fuel: dict[int, float] | None = None,
               baseline_ert: dict[int, float] | None = None) -> Score:
    """Set state rates per unit by fuel type (``{"gasoline": 0.20}``, dollars a
    gallon; ``ert_barrel`` dollars a barrel, ``ert_mmbtu`` per MMBtu).

    Quantities: the calendar-year report's, grown with the baseline of the
    line that holds them (fuel, or environmental response for ``ert_*``);
    the calendar year is read as the fiscal year that ends in the next June.
    County fuel taxes are unchanged. With ``elasticity`` and ``prices`` (the
    retail price per gallon with tax, by fuel, dollars), gallons of a fuel
    whose price is given respond to the change in that price.
    """
    bases = load_bases()
    data_fy = bases["calendar_year"] + 1
    current = fuel_rates()
    detail = {}
    for fuel, rate in new_rates.items():
        if fuel not in current:
            raise KeyError(f"unknown fuel {fuel!r}; the report has {sorted(current)}")
        line = "environmental_response" if fuel.startswith("ert_") else "fuel"
        g = _growth(line, fiscal_year, data_fy,
                    baseline_ert if fuel.startswith("ert_") else baseline_fuel)
        quantity = bases["fuel"][fuel]["quantity"] * g
        response = 1.0
        if elasticity and prices and fuel in prices:
            response = 1.0 + elasticity * (rate - current[fuel]) / prices[fuel]
        detail[fuel] = (rate * response - current[fuel]) * quantity / 1e3
    return Score(fiscal_year, sum(detail.values()), 0.0, {}, detail)


# --- cigarettes ---------------------------------------------------------------------

def cigarettes_sold(fiscal_year: int, *, baseline: dict[int, float] | None = None) -> float:
    """Cigarettes taxed in a fiscal year: the calendar-year collections over that
    year's rate, grown with the tobacco line's baseline. The baseline carries no
    jump for the 2 cents added in 2026, so its growth is read as cigarettes."""
    bases = load_bases()
    data_fy = bases["calendar_year"] + 1
    sticks = bases["tobacco"]["cigarettes"] / rate_on("cigarettes", date(bases["calendar_year"], 7, 1))
    return sticks * _growth("tobacco", fiscal_year, data_fy, baseline)


def score_cigarettes(per_cigarette: float, fiscal_year: int, *, elasticity: float = 0.0,
                     pack_price: float | None = None,
                     baseline: dict[int, float] | None = None) -> Score:
    """Set the tax per cigarette (dollars; 0.18 from 2026) for a whole fiscal year.

    With ``elasticity`` and ``pack_price`` (the price of 20 with tax, dollars),
    sales respond to the change in the pack's price.
    """
    old = rate_in("cigarettes", fiscal_year)
    sticks = cigarettes_sold(fiscal_year, baseline=baseline)
    response = 1.0
    if elasticity and pack_price:
        response = 1.0 + elasticity * (20 * (per_cigarette - old) / pack_price)
    delta = (per_cigarette * sticks * response - old * sticks) / 1e3
    return Score(fiscal_year, delta, 0.0, {}, {"cigarettes": sticks * response, "rate_in_force": old})


# --- rental vehicles ----------------------------------------------------------------

def score_rental_vehicle(per_day: float, fiscal_year: int, *,
                         baseline: dict[int, float] | None = None) -> Score:
    """Set the rental motor vehicle surcharge per day for a whole fiscal year."""
    old = rate_in("rental_vehicle", fiscal_year)
    revenue = _line("rental_vehicle", fiscal_year, baseline)
    days = revenue * 1e3 / old
    return Score(fiscal_year, (per_day - old) * days / 1e3, 0.0, {},
                 {"vehicle_days": days, "rate_in_force": old})


# --- liquor ---------------------------------------------------------------------------

#: Tax per wine gallon (DOTAX Annual Report FY2025, section 1.12.1). The gallons
#: come by spirits, wine and beer only, so each takes its main rate: still
#: wine (sparkling is $2.12, coolers $0.85) and beer other than draft ($0.54).
LIQUOR_RATES = {"spirits": 5.98, "wine": 1.38, "beer": 0.93}


def liquor_check(year: int | None = None) -> dict[str, float]:
    """Gallons times :data:`LIQUOR_RATES` beside the fiscal year's collections
    ($ thousands) for a calendar year of gallons (default: the latest)."""
    gallons = {int(y): v for y, v in load_bases()["liquor_gallons"].items()}
    year = year or max(gallons)
    implied = sum(gallons[year][k] * r for k, r in LIQUOR_RATES.items()) / 1e3
    ledger = load_ledger("all")
    fy = year + 1 if year + 1 in ledger.years else year
    return {"calendar_year": year, "implied": implied, "fiscal_year": fy,
            "collected": float(ledger[fy].lines["liquor"])}


def score_liquor(new_rates: dict[str, float], fiscal_year: int, *,
                 baseline: dict[int, float] | None = None) -> Score:
    """Set the tax per gallon on spirits, wine or beer (``{"beer": 1.03}``).

    Gallons: NIAAA's for the latest calendar year (read as the fiscal year
    ending the next June), grown with the liquor line's baseline. A category's
    change applies to all its gallons (sparkling wine and draft beer move by
    the same dollars a gallon as still wine and bottled beer).
    """
    gallons = {int(y): v for y, v in load_bases()["liquor_gallons"].items()}
    year = max(gallons)
    ledger = load_ledger("all")
    data_fy = year + 1 if year + 1 in ledger.years else year
    g = _growth("liquor", fiscal_year, data_fy, baseline)
    detail = {}
    for kind, rate in new_rates.items():
        if kind not in LIQUOR_RATES:
            raise KeyError(f"unknown beverage {kind!r}; choose from {sorted(LIQUOR_RATES)}")
        detail[kind] = (rate - LIQUOR_RATES[kind]) * gallons[year][kind] * g / 1e3
    return Score(fiscal_year, sum(detail.values()), 0.0, {}, detail)


# --- everything else ----------------------------------------------------------------

def score_proportional(line: str, multiplier: float, fiscal_year: int, *,
                       baseline: dict[int, float] | None = None) -> Score:
    """Scale a line's rates by ``multiplier`` (1.10: every rate 10% higher);
    static, so its revenue scales the same."""
    revenue = _line(line, fiscal_year, baseline)
    return Score(fiscal_year, (multiplier - 1.0) * revenue, 0.0, {}, {"revenue": revenue})


def main(argv: list[str] | None = None) -> int:
    """Print a few standard changes.

        python -m state_revenue.excise [--fiscal-year 2027]
    """
    import argparse
    ap = argparse.ArgumentParser(description="Transient accommodations and excise scorers.")
    ap.add_argument("--fiscal-year", type=int, default=2027)
    fy = ap.parse_args(argv).fiscal_year
    tat_now = rate_in("transient_accommodations", fy)
    cases = [
        (f"Transient accommodations +1 point ({tat_now:.2%} to {tat_now + 0.01:.2%})",
         score_tat(tat_now + 0.01, fy)),
        ("  same, room nights respond (Fujii, Khaled and Mak: -1.0)",
         score_tat(tat_now + 0.01, fy, elasticity=-1.0)),
        ("  same, larger response (-1.5)", score_tat(tat_now + 0.01, fy, elasticity=-1.5)),
        ("Gasoline and highway diesel +5 cents a gallon",
         score_fuel({"gasoline": fuel_rates()["gasoline"] + 0.05,
                     "diesel_highway": fuel_rates()["diesel_highway"] + 0.05}, fy)),
        ("Environmental response tax +$1 a barrel",
         score_fuel({"ert_barrel": fuel_rates()["ert_barrel"] + 1.0}, fy)),
        ("Cigarettes +5 cents each ($1 a pack)", score_cigarettes(rate_in("cigarettes", fy) + 0.05, fy)),
        ("Rental vehicle surcharge +$1 a day",
         score_rental_vehicle(rate_in("rental_vehicle", fy) + 1.0, fy)),
        ("Liquor rates +10%", score_liquor({k: r * 1.10 for k, r in LIQUOR_RATES.items()}, fy)),
        ("Beer +10 cents a gallon", score_liquor({"beer": LIQUOR_RATES["beer"] + 0.10}, fy)),
    ]
    print(f"FY{fy}, change in state revenue ($ millions):\n")
    print("| Change | State | Borne by visitors |\n|---|---|---|")
    for label, s in cases:
        v = s.borne_by.get("visitors")
        print(f"| {label} | {s.state / 1e3:,.1f} | {'' if v is None else f'{v:.0%}'} |")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
