"""The facts about a goal, or the lack of one, that a reader has to be warned about.

One dict (:func:`solved` or :func:`unsolved`) is carried to the console, the note and the report, and
:func:`sentence` is the only place it is put into words, so the three cannot differ.

A goal dict: ``amount`` ($M a year; None with no goal), ``every_year``, ``setting`` (the figure filled;
None when nothing is blank), ``name`` / ``figure`` / ``plan`` (that figure in words), ``by_year`` ($M by
tax year), ``total`` ($M, the sum), ``missed`` (``[year, shortfall]`` below the goal), ``opposite`` (years
whose sign goes against the total's) and ``alternative`` (the answer that meets the goal every year; its
``setting`` is None when none does).
"""
from __future__ import annotations

import math

from fiscal_notes.note import millions

#: $M: a shortfall or a sign smaller than this is rounding, not a miss
TOLERANCE = 0.05


def _by_year(by_year: dict) -> dict[str, float]:
    return {str(y): float(v) for y, v in by_year.items()}


def solved(amount: float, every_year: bool, setting: float, words: dict, by_year: dict) -> dict:
    """``words``: ``name``, ``figure`` and ``plan`` of the filled figure."""
    years = _by_year(by_year)
    missed = [[y, amount - v] for y, v in years.items() if amount - v > TOLERANCE]
    return {"amount": float(amount), "every_year": every_year, "setting": setting, **words, "by_year": years,
            "total": math.fsum(years.values()), "missed": missed, "opposite": [], "alternative": None}


def unsolved(by_year: dict, setting: float | None = None, words: dict | None = None) -> dict:
    """No goal (``--set``, or nothing blank): only the signs can surprise."""
    years = _by_year(by_year)
    total = math.fsum(years.values())
    opposite = [y for y, v in years.items() if abs(v) > TOLERANCE and v * total < 0] \
        if abs(total) > TOLERANCE else []
    return {"amount": None, "every_year": False, "setting": setting,
            **(words or {"name": None, "figure": None, "plan": None}), "by_year": years, "total": total,
            "missed": [], "opposite": opposite, "alternative": None}


def alternative(setting: float | None, words: dict, by_year: dict) -> dict:
    """``setting`` None: no setting meets the goal every year, and ``words``/``by_year`` are the closest."""
    return {"setting": setting, **words, "by_year": _by_year(by_year)}


def goal_words(amount: float) -> str:
    """What the goal asks, after "to"."""
    a = round(amount, 1)
    if a > 0:
        return f"bring in {millions(a)} a year"
    if a < 0:
        return f"cost no more than {millions(a)} a year"
    return "break even"


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def sentence(goal: dict | None) -> str | None:
    """The warning, as one sentence; None when there is nothing to warn about."""
    if not goal:
        return None
    if goal["missed"]:
        short = _and([f"{y} (by {millions(v)})" for y, v in goal["missed"]])
        out = f"The goal is met only as a yearly average: the plan falls short of it in {short}"
        alt = goal["alternative"]
        if alt is None:
            return out + "."
        if alt["setting"] is None:
            return f"{out}; no setting meets it in every year (the closest is {alt['plan']})."
        return f"{out}; {alt['plan']} would meet it in every year."
    if goal["opposite"]:
        gain = goal["total"] > 0
        return (f"The five-year total is a {'gain' if gain else 'cost'} of {millions(goal['total'])}, but the "
                f"plan {'loses' if gain else 'brings in'} money in {_and(goal['opposite'])}.")
    return None
