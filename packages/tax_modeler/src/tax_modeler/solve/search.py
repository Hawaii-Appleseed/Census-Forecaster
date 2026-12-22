"""Searches over reforms (see :mod:`tax_modeler.solve`). Revenue is $M a year against current law, credits included."""
from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

from tax_modeler.reform.income_tax_spec import IncomeTaxSpec
from tax_modeler.scenarios.behavioral_response import BehavioralParams

from .levers import Lever
from .scorer import Scorer

REACHED, ALREADY, OUT_OF_REACH = "reached", "already_met", "out_of_reach"
SCAN_POINTS = 9      # settings scored across the range before narrowing: revenue can peak and fall


@dataclasses.dataclass(frozen=True)
class Goal:
    """``amount`` $M a year in ``years``: the average, or with ``every_year`` the worst year."""

    amount: float
    years: tuple[int, ...]
    every_year: bool = False
    response: bool = True
    scenario: str = "mid"

    def measure(self, scores: Mapping[int, Any]) -> float:
        nets = [scores[y].net(response=self.response) for y in self.years]
        return min(nets) if self.every_year else math.fsum(nets) / len(nets)


@dataclasses.dataclass(frozen=True)
class Solution:
    status: str
    lever: Lever
    setting: float             # on the lever's grid; the best one when out of reach
    exact: float | None        # before rounding
    value: float               # the goal's measure at ``setting``
    by_year: dict[int, float]
    spec: dict
    tries: int


def solve(scorer: Scorer, spec: Mapping[str, Any], lever: Lever, goal: Goal, *,
          bounds: tuple[float, float] | None = None) -> Solution:
    """The smallest move of ``lever`` from where ``spec`` has it that reaches ``goal``.

    The range is scanned first and the first crossing narrowed by bisection-safe secant steps, so a revenue curve that
    peaks (people leave, or realize fewer gains) gives the answer on the near side of the peak, or says that no setting
    reaches the goal. The answer is rounded to the lever's step on the side that still meets it.
    """
    start, end = bounds or lever.bounds(spec)
    sign = 1.0 if end >= start else -1.0
    seen: dict[float, tuple[float, dict]] = {}
    before = scorer.count

    def f(x: float) -> float:
        if x not in seen:
            scores = scorer.score(IncomeTaxSpec.from_dict(lever.apply(spec, x)), goal.years, scenario=goal.scenario)
            seen[x] = goal.measure(scores) - goal.amount, {y: s.net(response=goal.response) for y, s in scores.items()}
        return seen[x][0]

    def result(status: str, x: float, exact: float | None) -> Solution:
        miss = f(x)
        return Solution(status, lever, x, exact, miss + goal.amount, seen[x][1], lever.apply(spec, x), scorer.count - before)

    if f(start) >= 0:
        return result(ALREADY, start, start)
    grid = [start + (end - start) * i / (SCAN_POINTS - 1) for i in range(SCAN_POINTS)]
    lo = start
    for hi in grid[1:]:
        if f(hi) >= 0:
            break
        lo = hi
    else:
        return result(OUT_OF_REACH, max(grid, key=f), None)
    a, b = lo, hi
    tol = lever.step / 100
    for i in range(60):
        if abs(b - a) <= tol:
            break
        fa, fb = f(a), f(b)
        x = a + (b - a) * (-fa / (fb - fa)) if i % 3 != 2 else (a + b) / 2      # every third step halves the bracket
        x = min(max(x, min(a, b) + tol / 4), max(a, b) - tol / 4)
        a, b = (x, b) if f(x) < 0 else (a, x)
    # round to the step, moving on (never back) until the goal is met
    k = math.floor(sign * b / lever.step + 1e-9)
    for j in range(4):
        x = round(sign * (k + j) * lever.step, 10)
        if sign * (x - start) >= 0 and sign * (end - x) >= -1e-9 and sign * (x - a) >= -lever.step and f(x) >= 0:
            return result(REACHED, x, b)
    return result(REACHED, b, b)      # the step skips past the range: report the exact setting


def afford(scorer: Scorer, spec: Mapping[str, Any], lever: Lever, goal: Goal) -> Solution:
    """The furthest a lever that costs money (the EITC) can go with ``goal`` still met: :func:`solve` from the far end."""
    start, end = lever.bounds(spec)
    return solve(scorer, spec, lever, goal, bounds=(end, start))


# ---------------------------------------------------------------------------------------------------------------------
# who pays
# ---------------------------------------------------------------------------------------------------------------------

#: A fifth is unharmed when its average income tax change is under this many dollars a household...
HARM_AVG_DOLLARS = 1.0
#: ...and no more than this share of its households pay more.
HARM_SHARE_PCT = 1.0


def who_pays(scorer: Scorer, spec: Mapping[str, Any], year: int) -> list[dict]:
    """Income tax change by fifth of households (MID, static; credits have no distribution here)."""
    rows = scorer.distribution(IncomeTaxSpec.from_dict(spec), year)
    return [{"group": r["group"], "avg_change_$": r["avg_per_hh_bracket_change"], "pct_pay_more": r["pct_pay_more"],
             "total_change_$M": r["total_bracket_$M"]} for r in rows]


def harmed(rows: Sequence[Mapping[str, Any]], protect_pct: int) -> list[str]:
    """The fifths within the bottom ``protect_pct`` percent that pay more."""
    if protect_pct not in (20, 40, 60, 80):
        raise ValueError("protect: 20, 40, 60 or 80 (the tables are by fifth)")
    return [r["group"] for r in rows[:protect_pct // 20]
            if r["avg_change_$"] >= HARM_AVG_DOLLARS or r["pct_pay_more"] > HARM_SHARE_PCT]


# ---------------------------------------------------------------------------------------------------------------------
# menus
# ---------------------------------------------------------------------------------------------------------------------

def menu(scorer: Scorer, spec: Mapping[str, Any], grid_lever: Lever, solve_lever: Lever, goal: Goal, *, points: int = 9,
         protect_pct: int | None = None, low_gains: Scorer | None = None, dist_year: int | None = None) -> list[dict]:
    """Combinations of two levers that reach ``goal``: ``grid_lever`` at each setting, ``solve_lever`` solved for the rest.

    Each row has who pays and, with ``low_gains`` (a :class:`Scorer` at a low level of gains), what the same plan raises
    in a poor year for gains. ``best``: no other row that passes ``protect_pct`` both touches fewer households and holds
    up better in the poor year. The choice among those is a judgement, not the model's.
    """
    start, end = grid_lever.bounds(spec)
    settings = sorted({round(round((start + (end - start) * i / (points - 1)) / grid_lever.step) * grid_lever.step, 10)
                       for i in range(points)}, reverse=end < start)
    lo, hi = min(start, end), max(start, end)
    year = dist_year or goal.years[0]
    rows = []
    for g in settings:
        g = min(max(g, lo), hi)
        base = grid_lever.apply(spec, g)
        s = solve(scorer, base, solve_lever, goal)
        if s.status == OUT_OF_REACH:
            continue
        fifths = who_pays(scorer, s.spec, year)
        row = {grid_lever.name: g, solve_lever.name: s.setting, "raises_$M": s.value,
               "pct_households_pay_more": math.fsum(r["pct_pay_more"] for r in fifths) / len(fifths),
               "top_fifth_avg_$": fifths[-1]["avg_change_$"], "spec": s.spec}
        if protect_pct is not None:
            row["protected"] = not harmed(fifths, protect_pct)
        if low_gains is not None:
            row["low_gains_raises_$M"] = goal.measure(low_gains.score(IncomeTaxSpec.from_dict(s.spec), goal.years,
                                                                    scenario=goal.scenario))
        rows.append(row)
        if s.status == ALREADY:
            break                                  # the grid lever alone now does it; further settings only overshoot
    return mark_best(rows)


def mark_best(rows: list[dict]) -> list[dict]:
    def key(r):
        return r["pct_households_pay_more"], -r.get("low_gains_raises_$M", 0.0)

    ok = [r for r in rows if r.get("protected", True)]
    for r in rows:
        r["best"] = r in ok and not any(all(a <= b for a, b in zip(key(o), key(r), strict=True)) and key(o) != key(r)
                                       for o in ok)
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# how firm
# ---------------------------------------------------------------------------------------------------------------------

def stress(scorers: Mapping[str, Scorer], spec: Mapping[str, Any], goal: Goal,
           responses: Sequence[str] = ("low", "mid", "high"),
           populations: Sequence[str] = ("low", "mid", "high")) -> list[dict]:
    """The goal's measure under every combination of gains level (one scorer each), response strength and top-income path.

    The combinations are cases, not draws: how many reach the goal says how much the plan leans on the assumptions, and
    is not a probability, because nothing here says how likely each case is.
    """
    parsed = IncomeTaxSpec.from_dict(spec)
    return [{"gains_level": level, "response": resp, "top_incomes": p,
             "raises_$M": goal.measure(sc.score(parsed, goal.years, scenario=p, params=BehavioralParams.named(resp)))}
            for (level, sc), resp, p in itertools.product(scorers.items(), responses, populations)]


# ---------------------------------------------------------------------------------------------------------------------
# two drafts
# ---------------------------------------------------------------------------------------------------------------------

def _bands(spec: IncomeTaxSpec, year: int):
    """The schedules in force, current law's where the draft leaves them."""
    from tax_modeler.simulator.presets import current_law_vintages

    if spec.brackets is not None and year >= spec.first_year:
        return spec.brackets_for_year(year)
    law = [v for v in current_law_vintages() if v["from"] <= year][-1]["brackets"]
    return {fs: tuple((float(a), float(b)) for a, b in rows) for fs, rows in law.items()}


def text_changes(a: IncomeTaxSpec, b: IncomeTaxSpec, years: Sequence[int]) -> list[str]:
    """What differs between two drafts, in words; joint-filer brackets, with a note when only another status differs."""
    out = []
    if a.first_year != b.first_year:
        out.append(f"first tax year: {a.first_year} -> {b.first_year}")
    last = None
    for y in years:
        x, z = _bands(a, y), _bands(b, y)
        if x == z or (x, z) == last:
            continue
        last = (x, z)
        jx, jz = dict(x["married_filing_jointly"]), dict(z["married_filing_jointly"])
        lines = [f"joint bracket from ${f:,.0f}: "
                 + (f"{jx[f]:g}% -> {jz[f]:g}%" if f in jx and f in jz else f"new, {jz[f]:g}%" if f in jz
                    else f"removed (was {jx[f]:g}%)")
                 for f in sorted(set(jx) | set(jz)) if jx.get(f) != jz.get(f)]
        others = [fs for fs in x if fs != "married_filing_jointly" and x[fs] != z[fs]]
        out += [f"TY{y}: {ln}" for ln in lines or [f"brackets change for {', '.join(others)} only"]]
    for name, label in (("capital_gains_rate", "capital gains rate"), ("standard_deduction", "standard deduction"),
                        ("personal_exemption", "personal exemption"), ("eitc_percent", "EITC, % of federal"),
                        ("food_excise", "food/excise credit")):
        u, v = getattr(a, name), getattr(b, name)
        if u != v:
            out.append(f"{label}: {'current law' if u is None else u} -> {'current law' if v is None else v}")
    return out
