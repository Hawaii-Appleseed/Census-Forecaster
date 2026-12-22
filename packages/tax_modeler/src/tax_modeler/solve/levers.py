"""The parts of a reform a search can move.

A lever takes a reform (a spec mapping, ``reform.income_tax_spec``) and a setting and returns the reform with that
setting; everything else in the reform stays. Where the reform leaves the brackets at current law, a bracket lever edits
current law's own vintages (TY2027 and TY2029), so only the part it names moves. Rates are percentages; dollar
thresholds are the joint filer's, with single filers at half and heads of household at three quarters, as in Act 24.
"""
from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

from tax_modeler import current_law
from tax_modeler.errors import ConfigError
from tax_modeler.reform.income_tax_spec import SPEC_STATUSES, IncomeTaxSpec
from tax_modeler.simulator.credits import current_law_eitc_percent
from tax_modeler.simulator.presets import current_law_vintages

JOINT = "married_filing_jointly"
#: A status's threshold as a share of the joint filer's (HRS §235-51).
STATUS_SHARE = {"single": 0.5, "head_of_household": 0.75, JOINT: 1.0}
CG_CURRENT_LAW = current_law.GAINS_LIMIT_PERCENT
TOP_RATE_LIMIT = 20.0     # searches stop here: beyond any rate a state has had, the response is extrapolation


@dataclasses.dataclass(frozen=True)
class Lever:
    """``start(spec)``: the setting the reform has now. ``bounds(spec)``: from there to the far end of the search."""

    name: str
    label: str
    unit: str                                   # "%", "points" or "$"
    step: float                                 # settings are reported on this grid
    apply: Callable[[Mapping[str, Any], float], dict]
    bounds: Callable[[Mapping[str, Any]], tuple[float, float]]

    def format(self, value: float) -> str:
        if self.unit == "$":
            return f"${value:,.0f}"
        return f"{value:g}%" if self.unit == "%" else f"+{value:g} points"


def _spec_dict(spec: Mapping[str, Any]) -> dict:
    """A checked, fully written-out copy (derived schedules expanded)."""
    return IncomeTaxSpec.from_dict(spec).to_dict()


def _vintages(spec: Mapping[str, Any]) -> list[dict]:
    """The reform's bracket vintages, or current law's from its first year."""
    d = _spec_dict(spec)
    it, first = d["income_tax"], d["first_year"]
    if "bracket_vintages" in it:
        return copy.deepcopy(it["bracket_vintages"])
    if it["brackets"] != "current_law":
        return [{"from": first, "brackets": copy.deepcopy(it["brackets"])}]
    law = current_law_vintages()
    started = [v for v in law if v["from"] <= first][-1]
    return [{**started, "from": first}] + [v for v in law if v["from"] > first]


def _with_vintages(spec: Mapping[str, Any], vintages: list[dict]) -> dict:
    d = _spec_dict(spec)
    d["income_tax"].pop("brackets", None)
    d["income_tax"]["bracket_vintages"] = vintages
    return d


def _top_rate(spec) -> float:
    return max(rows[-1][1] for v in _vintages(spec) for rows in v["brackets"].values())


def _set_top_rate(spec, rate: float) -> dict:
    vintages = _vintages(spec)
    for v in vintages:
        for rows in v["brackets"].values():
            rows[-1][1] = float(rate)
    return _with_vintages(spec, vintages)


def _set_top_start(spec, joint_floor: float) -> dict:
    vintages = _vintages(spec)
    for v in vintages:
        for fs, rows in v["brackets"].items():
            rows[-1][0] = float(joint_floor) * STATUS_SHARE[fs]
    return _with_vintages(spec, vintages)


def _top_start_bounds(spec) -> tuple[float, float]:
    vs = _vintages(spec)
    now = min(v["brackets"][JOINT][-1][0] for v in vs)
    # stay above the bracket below it, for every status
    below = max(rows[-2][0] / STATUS_SHARE[fs] for v in vs for fs, rows in v["brackets"].items() if len(rows) > 1)
    return now, below + 10_000.0


def raise_rates_above(joint_floor: float) -> Lever:
    """The same number of points on every bracket that starts at or above ``joint_floor`` (joint dollars)."""
    def apply(spec, points: float) -> dict:
        vintages = _vintages(spec)
        hit = False
        for v in vintages:
            for fs, rows in v["brackets"].items():
                for row in rows:
                    if row[0] >= joint_floor * STATUS_SHARE[fs] - 0.5:
                        row[1] = float(row[1] + points)
                        hit = True
        if not hit:
            raise ConfigError(f"rates_above:{joint_floor:g}: no bracket starts at or above it")
        return _with_vintages(spec, vintages)

    return Lever(f"rates_above:{joint_floor:g}", f"added to every bracket from ${joint_floor:,.0f} (joint)", "points",
                 0.05, apply, lambda spec: (0.0, max(0.0, TOP_RATE_LIMIT - _top_rate(spec))))


def _set_gains_rate(spec, rate: float) -> dict:
    d = _spec_dict(spec)
    d["income_tax"]["capital_gains_rate"] = float(rate)
    return d


def _gains_bounds(spec) -> tuple[float, float]:
    now = _spec_dict(spec)["income_tax"]["capital_gains_rate"]
    if now == "ordinary":
        raise ConfigError("capital_gains_rate: the reform already taxes gains as ordinary income")
    return (CG_CURRENT_LAW if now == "current_law" else float(now)), _top_rate(spec)   # no effect above the top rate


def _set_eitc(spec, percent: float) -> dict:
    d = _spec_dict(spec)
    d.setdefault("credits", {"food_excise": "current_law"})["eitc_percent"] = float(percent)
    return d


def _eitc_bounds(spec) -> tuple[float, float]:
    d = _spec_dict(spec)
    now = d.get("credits", {}).get("eitc_percent", "current_law")
    return (current_law_eitc_percent(d["first_year"]) if now == "current_law" else float(now)), 100.0


LEVERS = {lv.name: lv for lv in (
    Lever("capital_gains_rate", "top rate on long-term capital gains", "%", 0.05, _set_gains_rate, _gains_bounds),
    Lever("top_rate", "top bracket rate", "%", 0.05, _set_top_rate, lambda s: (_top_rate(s), TOP_RATE_LIMIT)),
    Lever("top_bracket_start", "where the top bracket starts (joint)", "$", 5_000.0, _set_top_start, _top_start_bounds),
    Lever("eitc_percent", "state EITC, share of the federal credit", "%", 1.0, _set_eitc, _eitc_bounds),
)}


def get_lever(name: str) -> Lever:
    """A lever by name; ``rates_above:350000`` names :func:`raise_rates_above`."""
    if name in LEVERS:
        return LEVERS[name]
    head, _, arg = name.partition(":")
    if head == "rates_above":
        try:
            floor = float(arg.replace(",", "").replace("_", ""))
        except ValueError:
            floor = -1.0
        if floor > 0:
            return raise_rates_above(floor)
    raise ConfigError(f"unknown lever {name!r}", available=[*LEVERS, "rates_above:<joint dollars>"])


assert set(STATUS_SHARE) == set(SPEC_STATUSES)
