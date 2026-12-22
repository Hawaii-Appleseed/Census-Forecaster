"""Provisions and their values in words, for the command line, the confirm screen and the fiscal note."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tax_law.corpus import Record

#: Every record id, in words.
LABELS = {
    "income_tax.brackets": "Income tax brackets",
    "income_tax.capital_gains.alternative_rate": "Highest rate on net long-term capital gains",
    "income_tax.standard_deduction": "Standard deduction",
    "income_tax.personal_exemption": "Personal exemption",
    "income_tax.personal_exemption.additional_at_65": "Additional exemption at 65",
    "income_tax.personal_exemption.disability": "Exemption for blind, deaf or totally disabled filers",
    "income_tax.itemized_deduction_limit": "Limit on itemized deductions",
    "conformity.internal_revenue_code_as_of": "Federal tax code followed, as of",
    "credits.eitc.percent": "Earned income tax credit, percent of the federal credit",
    "credits.eitc.refundable": "Earned income tax credit is refundable",
    "credits.food_excise.table": "Food/excise credit per exemption",
    "credits.care.expense_limits": "Dependent care credit, most expenses counted",
    "credits.care.percent_of_expenses": "Dependent care credit, percent of expenses by income",
    "credits.renters": "Renters credit",
    "credits.renters.multiple_at_65": "Renters credit, exemptions counted at 65",
    "credits.qualified_exemption.months_in_state_over": "Months in the state a credit exemption needs, more than",
    "credits.renewable_energy": "Solar and wind energy credit",
    "credits.film": "Film production credit",
    "credits.capital_goods": "Capital goods excise credit",
    "credits.renewable_fuels": "Renewable fuels production credit",
    "credits.technology_infrastructure": "Technology infrastructure renovation credit",
    "credits.research": "Research activities credit",
    "credits.low_income_housing": "Low-income housing credit",
    "credits.child_restraint": "Child car seat credit",
    "credits.vocational_rehabilitation": "Vocational rehabilitation hiring credit",
    "credits.school_repair": "School repair and maintenance credit",
    "credits.commercial_fishers": "Fuel tax credit for commercial fishers",
    "credits.ship_repair": "Ship repair credit",
    "credits.important_agricultural_land": "Important agricultural land credit",
    "credits.healthcare_preceptor": "Healthcare preceptor credit",
    "credits.taxes_paid_elsewhere": "Credit for taxes paid to another state or country",
    "credits.enterprise_zone": "Enterprise zone credit",
    "general_excise.rates": "General excise rates by activity",
    "general_excise.rates.real_property_leases": "General excise rate on leases of real property",
    "general_excise.county_surcharge.highest_rate": "Highest county surcharge on the general excise tax",
    "general_excise.exempt.aircraft_maintenance": "General excise exemption, aircraft maintenance",
    "general_excise.exempt.film_payroll_reimbursements": "General excise exemption, film payroll reimbursements",
    "use_tax.rate_on_goods_for_resale": "Use tax rate on goods for resale",
    "transient_accommodations.rate": "Hotel tax rate",
    "transient_accommodations.cruise_fare_rate": "Hotel tax rate on cruise fares (enjoined December 31, 2025, pending appeal)",
    "transient_accommodations.county_highest_rate": "Highest county hotel tax rate",
    "fuel.tax_cents_per_gallon": "State fuel tax per gallon",
    "fuel.naphtha_cents_per_gallon": "State fuel tax per gallon, naphtha for power plants",
    "fuel.environmental_response_dollars_per_barrel": "Environmental response tax per barrel",
    "fuel.environmental_response_cents_per_million_btu": "Environmental response tax per million Btu of coal or gas",
    "liquor.tax_dollars_per_gallon": "Liquor tax per gallon",
    "liquor.other_tax_dollars_per_gallon": "Liquor tax per gallon, other drinks",
    "tobacco.cigarette_tax_cents": "Tax per cigarette or little cigar",
    "tobacco.other_products_percent": "Tobacco products tax, percent of wholesale price",
    "tobacco.electronic_smoking_percent": "Tax on electronic smoking devices and e-liquids, percent of wholesale price",
    "rental_vehicle.surcharge_dollars_per_day": "Rental vehicle surcharge per day",
    "rental_vehicle.tour_vehicle_dollars_per_month": "Tour vehicle surcharge per month",
    "rental_vehicle.car_sharing_cents_per_half_hour": "Car-sharing surcharge per half-hour",
}
#: Records whose values are rates in percent, or words.
PERCENTS = ("general_excise.", "use_tax.", "transient_accommodations.")
ACTIVITIES = {"retailing": "retail sales", "services": "services", "contracting": "contracting",
              "transient_accommodations": "hotel rooms", "other_rentals": "other rentals",
              "other_4pct": "other activities at the general rate", "wholesaling": "wholesale sales",
              "wholesale_services": "wholesale services", "manufacturing": "manufacturing", "producing": "producing",
              "insurance_commissions": "insurance commissions"}
STATUS_WORDS = {"single": "single", "head_of_household": "head of household", "married_filing_jointly": "joint"}


def fmt(v: Any) -> str:
    """A record's value, plainly."""
    if v is None:
        return "none"
    if isinstance(v, dict):
        return "; ".join(f"{k.replace('_', ' ')} {x if 'year' in k else fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return ", ".join(f"{a:,.0f}: {b:g}" if isinstance(b, (int, float)) else str((a, b)) for a, b in v)
    if isinstance(v, bool):
        return "yes" if v else "no"
    if not isinstance(v, (int, float)):
        return str(v)
    return f"{v:,.0f}" if v == int(v) else f"{v:g}"


def _dollars(v: float) -> str:
    return f"${v:,.0f}" if float(v).is_integer() else f"${v:,.2f}"


def _unit(rid: str) -> Callable[[float], str] | None:
    """How a record's numbers are written, for the taxes whose ids name the unit."""
    if "_cents" in rid:
        return lambda v: f"{v:g} {'cent' if v == 1 else 'cents'}"
    if "_dollars" in rid:
        return lambda v: f"${v:,.2f}"
    return (lambda v: f"{v:g}%") if rid.endswith("_percent") else None


def _by_income(rows: list) -> str:
    return ", ".join(f"{_dollars(b)} under {_dollars(a)}" for a, b in rows)


def value(rid: str, v: Any) -> str:
    """The value with its units, for the provisions a bill's plan can set; :func:`fmt` for the rest."""
    if v is None:
        return "none"
    if rid == "income_tax.standard_deduction":
        return " / ".join(f"{_dollars(v[s])} {w}" for s, w in STATUS_WORDS.items())
    if rid == "income_tax.personal_exemption":
        return _dollars(v)
    if rid in ("income_tax.capital_gains.alternative_rate", "credits.eitc.percent"):
        return v if isinstance(v, str) else f"{v:g}%"
    if rid == "credits.food_excise.table":
        return "; ".join(f"{'single' if k == 'single' else 'all others'}: {_by_income(rows)}" for k, rows in v.items())
    if rid == "credits.care.expense_limits":
        return f"{_dollars(v['one'])} for one person cared for, {_dollars(v['two_or_more'])} for two or more"
    if rid == "credits.care.percent_of_expenses":
        return (", ".join(f"{p:g}% up to {_dollars(c)}" for c, p in v["up_to"]) + f", {v['above']:g}% above")
    if isinstance(v, str):
        return v
    if rid.startswith(PERCENTS):
        if not isinstance(v, dict):
            return f"{v:g}%"
        by_rate: dict[float, list[str]] = {}
        for k, x in v.items():
            by_rate.setdefault(x, []).append(ACTIVITIES[k])
        return "; ".join(f"{x:g}% on {', '.join(who)}" for x, who in by_rate.items())
    if unit := _unit(rid):
        return "; ".join(f"{k.replace('_', ' ')} {unit(x)}" for k, x in v.items()) if isinstance(v, dict) else unit(v)
    if isinstance(v, dict) and rid.startswith("credits."):
        return "; ".join(_named(k, x) for k, x in v.items())
    return fmt(v)


def _named(key: str, v: float) -> str:
    """``most_wages_dollars: 6000`` -> ``most wages $6,000``: the credits' keys carry their units."""
    words = [w for w in key.split("_") if w not in ("percent", "dollars", "cents")]
    amount = _dollars(v) if "dollars" in key else f"{v:g}%" if "percent" in key else f"{v:g} cents" if "cents" in key else f"{v:g}"
    return " ".join([*words, amount]).replace("oahu", "Oʻahu").replace(" btu", " Btu")


def rate_changes(old: list, new: list) -> list[tuple[float, float | None, float, float]]:
    """``(from, to, old rate, new rate)`` for each band of taxable income whose rate differs; ``to`` None: no ceiling."""
    def at(rows, income):
        return [float(r) for f, r in rows if f <= income][-1]

    floors = sorted({float(f) for f, _ in [*old, *new]})
    out: list[tuple[float, float | None, float, float]] = []
    for floor, end in zip(floors, [*floors[1:], None], strict=True):
        a, b = at(old, floor), at(new, floor)
        if a == b:
            continue
        if out and out[-1][1] == floor and out[-1][2:] == (a, b):
            out[-1] = (out[-1][0], end, a, b)
        else:
            out.append((floor, end, a, b))
    return out


def differences(rid: str, old: Any, new: Any) -> list[tuple[str, str]]:
    """What the change does, as ``(for whom or which side, words)``: a line per filing status for brackets."""
    if rid != "income_tax.brackets":
        a, b = value(rid, old), value(rid, new)
        return [("", f"{a} -> {b}")] if len(a) + len(b) < 200 else [("now", a), ("proposed", b)]
    lines = []
    for status, word in STATUS_WORDS.items():
        bands = [(f"{_dollars(a)} to {_dollars(b)}" if b is not None else f"over {_dollars(a)}") + f" {x:g}% -> {y:g}%"
                 for a, b, x, y in rate_changes(old[status], new[status])]
        if bands:
            lines.append((word, "; ".join(bands)))
    return lines


def cite(r: Record) -> str:
    return f"HRS §{r.section}" + (f", {r.act}" if r.act else "")


def cite_until(r: Record) -> str:
    return cite(r) + (f"; ends after TY{r.last_year}" if r.last_year else "")


def years(first: int, last: int) -> str:
    return f"TY{first}" if first == last else f"TY{first}-{last}"
