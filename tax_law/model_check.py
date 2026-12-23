"""Every current-law number the model holds, against the records. The only module here that imports the model."""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tax_law.corpus import FIRST_TAX_YEAR, Law, load

YEARS = range(FIRST_TAX_YEAR, 2032)
SITE_DATA = Path(__file__).resolve().parents[1] / "site" / "data"
#: Records marked ``scored`` that have no number in the model to compare, and why.
NOT_COMPARED = {
    "income_tax.itemized_deduction_limit": "its 2009 thresholds are federal figures; the statute only names the year",
    "credits.renters.multiple_at_65": "written into credits.hi_renters as a second exemption, not a parameter",
}


@dataclasses.dataclass(frozen=True)
class Comparison:
    where: str        # the place in the model
    id: str
    year: int
    law: Any
    model: Any

    @property
    def ok(self) -> bool:
        return self.law == self.model

    def __str__(self) -> str:
        return f"{self.id}, TY{self.year}: the law says {self.law}; {self.where} has {self.model}"


def _plain(v: Any) -> Any:
    """Numbers as rounded floats and tuples as lists, so equal schedules compare equal."""
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return round(float(v), 9)


def _system(cfg, calc) -> dict[str, Any]:
    from tax_modeler.reform.income_tax_spec import SPEC_STATUSES

    out: dict[str, Any] = {"income_tax.brackets": {}, "income_tax.standard_deduction": {}}
    for spec, csv in SPEC_STATUSES.items():
        b = calc.brackets_for(cfg, csv)
        out["income_tax.brackets"][spec] = [list(r) for r in zip(b["income_min"], b["rate"], strict=True)]
        out["income_tax.standard_deduction"][spec] = calc.standard_deduction_for(cfg, csv)
    out["income_tax.personal_exemption"] = cfg.personal_exemption
    out["income_tax.capital_gains.alternative_rate"] = cfg.capital_gains_rate_pct
    return out


def _model(year: int, calc) -> Iterator[tuple[str, dict[str, Any]]]:
    """(place, {record id: value}) for each place the model keeps the law of tax year ``year``."""
    from tax_modeler.config.tax_system_config import TaxSystemRegistry
    from tax_modeler.credits import hi_cdcc, hi_renters
    from tax_modeler.credits.hi_eitc import hawaii_eitc_parameters
    from tax_modeler.credits.hi_food_excise import hawaii_food_excise_parameters
    from tax_modeler.liability import hawaii
    from tax_modeler.poverty import impact
    from tax_modeler.projection.hawaii_tax_real import (
        _bracket_year,
        _deduction_for_year,
        _load_brackets,
    )
    from tax_modeler.reform.income_tax_spec import SPEC_STATUSES, current_law_system
    from tax_modeler.simulator.credits import current_law_eitc_percent
    from tax_modeler.solve import levers

    if year >= 2027:
        yield "current_law_system", _system(current_law_system(year), calc)
        yield "solve.levers", {"income_tax.capital_gains.alternative_rate": levers.CG_CURRENT_LAW}
        yield "simulator.credits", {"credits.eitc.percent": current_law_eitc_percent(year)}
    elif year >= 2025:
        yield "get_act46_system", _system(TaxSystemRegistry.get_act46_system(year), calc)
    else:
        cfg = _system(TaxSystemRegistry.get_2017_system(), calc)
        del cfg["income_tax.standard_deduction"]          # the 2017 system is TY2018's; Act 46's first step was TY2024
        yield "get_2017_system", cfg
    # What calculate_hawaii_tax, and so the poverty path, applies from TY2024.
    yield "hawaii_tax_real", {
        "income_tax.brackets": {s: [[lo, rate * 100] for lo, _hi, rate, _tax, _at in
                                    _load_brackets()[(_bracket_year(year), csv)]] for s, csv in SPEC_STATUSES.items()},
        "income_tax.standard_deduction": {s: _deduction_for_year(year, csv) for s, csv in SPEC_STATUSES.items()}}
    yield "liability.hawaii", {"income_tax.personal_exemption": hawaii.PERSONAL_EXEMPTION,
                               "income_tax.personal_exemption.additional_at_65": {"count": 1, "age": hawaii.ELDERLY_AGE},
                               "income_tax.capital_gains.alternative_rate": hawaii.HAWAII_CG_CAP_RATE * 100}
    if year == 2023:
        yield "liability.hawaii.HAWAII_2023", {
            "income_tax.personal_exemption": hawaii.HAWAII_2023.personal_exemption_per_unit}
    e = hawaii_eitc_parameters(year)
    yield "credits.hi_eitc", {"credits.eitc.percent": e.rate_of_federal * 100, "credits.eitc.refundable": e.refundable}
    if year == 2026:
        yield "poverty.impact", {"credits.eitc.percent": impact._HI_EITC_CURRENT_RATE * 100}
    f = hawaii_food_excise_parameters(year)
    yield "credits.hi_food_excise", {"credits.food_excise.table": {"single": f.single, "joint": f.joint}}
    one, two = hi_cdcc.caps_for_year(year)
    yield "credits.hi_cdcc", {
        "credits.care.expense_limits": {"one": one, "two_or_more": two},
        "credits.care.percent_of_expenses": {"up_to": [[c, p * 100] for c, p in hi_cdcc.PERCENT_SCHEDULE],
                                             "above": hi_cdcc.PERCENT_ABOVE * 100}}
    r = hi_renters.HawaiiRentersCreditParameters()
    yield "credits.hi_renters", {"credits.renters": {
        "per_exemption": r.per_exemption_amount, "income_under": r.income_limit, "rent_over": r.min_annual_rent}}


def _state_taxes(year: int) -> Iterator[tuple[str, dict[str, Any]]]:
    """``state_revenue``'s rates, which run by date: those of January 1 and December 31 must both be the law's."""
    from state_revenue import excise, general_excise

    for day in (dt.date(year, 1, 1), dt.date(year, 12, 31)):
        yield f"state_revenue.excise on {day}", {
            "transient_accommodations.rate": 100 * excise.rate_on("transient_accommodations", day)}
        if day.year >= 2024:                               # the scorer's surcharge starts when all four counties levy it
            yield f"state_revenue.general_excise on {day}", {
                "general_excise.county_surcharge.highest_rate": 100 * general_excise.county_rate_on(day) or None}
        yield f"state_revenue.excise on {day}", {
            "tobacco.cigarette_tax_cents": 100 * excise.rate_on("cigarettes", day)}
        if day.year >= excise.SCHEDULES["rental_vehicle"][0][0].year:
            yield f"state_revenue.excise on {day}", {
                "rental_vehicle.surcharge_dollars_per_day": excise.rate_on("rental_vehicle", day)}
    if year >= excise.load_bases()["calendar_year"]:
        yield "state_revenue.excise.LIQUOR_RATES", {"liquor.tax_dollars_per_gallon": excise.LIQUOR_RATES}
        # The scorer's fuel rates are what was collected over the gallons, so they match the law to the cent, not exactly.
        cents = {k: round(100 * v) for k, v in excise.fuel_rates().items()}
        yield "state_revenue.excise.fuel_rates", {
            "fuel.tax_cents_per_gallon": {
                "gasoline": cents["gasoline"], "diesel_off_highway": cents["diesel_off_highway"],
                "diesel_highway_additional": cents["diesel_highway"] - cents["diesel_off_highway"],
                "aviation": cents["aviation"]},
            "fuel.environmental_response_dollars_per_barrel": cents["ert_barrel"] / 100,
            "fuel.environmental_response_cents_per_million_btu": cents["ert_mmbtu"]}
    table_year, row = general_excise._latest_activity()
    if year >= table_year:
        pct = {k: 100 * v for k, v in row["rates"].items()}
        yield "state_revenue Table 1.1", {
            "general_excise.rates": {k: v for k, v in pct.items() if k not in ("other_rentals", "use")},
            "general_excise.rates.real_property_leases": pct["other_rentals"],
            "use_tax.rate_on_goods_for_resale": pct["use"]}
        yield "state_revenue.general_excise", {
            "general_excise.rates.real_property_leases": 100 * general_excise.STATE_RATE}


def _published(year: int) -> Iterator[tuple[str, dict[str, Any]]]:
    """The current law the site's pages carry."""
    from tax_modeler.reform.income_tax_spec import SPEC_STATUSES

    def values(system: dict) -> dict[str, Any]:
        return {"income_tax.brackets": {s: system["brackets"][c] for s, c in SPEC_STATUSES.items()},
                "income_tax.standard_deduction": {s: system["standard_deduction"][c] for s, c in SPEC_STATUSES.items()},
                "income_tax.personal_exemption": system["personal_exemption"],
                "income_tax.capital_gains.alternative_rate": system["capital_gains_rate"]}

    sim = json.loads((SITE_DATA / "tax-simulator" / "population.json").read_text())["current_law"]
    if str(year) in sim:
        yield "site tax-simulator", values(sim[str(year)])
    receipt = json.loads((SITE_DATA / "tax-receipt" / "receipt.json").read_text())["income_tax"]
    if receipt["tax_year"] == year:
        yield "site tax-receipt", values(receipt["system"])


def compare(years=YEARS) -> list[Comparison]:
    from tax_modeler.config.tax_system_config import TaxCalculator

    calc, corpus, out = TaxCalculator(), load(), []
    for year in years:
        law: Law = corpus.at(year)
        for source in (_model(year, calc), _state_taxes(year), _published(year)):
            for where, values in source:
                out += [Comparison(where, rid, year, _plain(law[rid] if rid in law else None), _plain(v)) for rid, v in values.items()]
    return out
