"""Hawaiʻi's current income tax law, by tax year: the numbers the model scores.

``data/policy/current_law.json`` is written by ``python -m tax_law export`` from the dated, cited records in ``tax_law/``
at the repo root. Change the law there, never here or in the file: a test fails when the two differ. The file holds
values only, so a corrected citation leaves the model's caches alone and a changed number does not.

``projection.hawaii_tax_real`` (and so ``calculate_hawaii_tax``) reads the brackets here. ``TaxCalculator`` reads them
from ``data/raw/*.csv``, which also hold proposals and earlier law (its untagged 2027 and 2029 rows are Act 46, the
``get_act46_system`` baseline). The deduction CSV serves both. ``python -m tax_law check`` compares each with the same
records.
"""
from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from tax_modeler.errors import ConfigError

PATH = Path(__file__).with_name("data") / "policy" / "current_law.json"
#: The tax year whose law a function gives when its caller names none.
DEFAULT_YEAR = 2026


@cache
def _provisions() -> dict[str, list[dict[str, Any]]]:
    return json.loads(PATH.read_text(encoding="utf-8"))["provisions"]


def _run(provision: str, year: int | None) -> dict[str, Any]:
    try:
        runs = _provisions()[provision]
    except KeyError:
        raise ConfigError(f"no current law for {provision!r}", available=sorted(_provisions())) from None
    y = DEFAULT_YEAR if year is None else year
    # The records start at TY2018; an earlier year gets their first value, as the credit modules always did.
    return next((r for r in runs if r["to"] is None or y <= r["to"]), runs[-1])


@cache
def value(provision: str, year: int | None = None) -> Any:
    """The provision's value for ``year``, read-only: lists come back as tuples and tables as mapping proxies."""
    return _frozen(_run(provision, year)["value"])


def fraction(provision: str, year: int | None = None) -> float:
    """A percentage as a decimal: 7.25 -> 0.0725."""
    return as_fraction(value(provision, year))


def as_fraction(percent: float) -> float:
    """``percent / 100`` as the decimal a person would write (7.2 / 100 is 0.07200000000000001)."""
    return round(percent / 100.0, 10)


def years_of(provision: str, year: int) -> tuple[int, int | None]:
    """The first and last tax year of the value in force in ``year``; the last is None when no end is set."""
    r = _run(provision, year)
    return r["from"], r["to"]


def _frozen(v: Any) -> Any:
    if isinstance(v, list):
        return tuple(_frozen(x) for x in v)
    if isinstance(v, dict):
        return MappingProxyType({k: _frozen(x) for k, x in v.items()})
    return v


GAINS_LIMIT_PERCENT = float(value("income_tax.capital_gains.alternative_rate"))   # HRS §235-51(f)
GAINS_LIMIT = as_fraction(GAINS_LIMIT_PERCENT)
#: The tax years of Act 163's credits (L 2023, c 163), and a year on each side of their end.
ACT163_FIRST_YEAR, ACT163_LAST_YEAR = years_of("credits.eitc.percent", 2023)
AFTER_ACT163 = ACT163_LAST_YEAR + 1
