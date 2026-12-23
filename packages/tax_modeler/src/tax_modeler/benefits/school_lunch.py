"""NSLP (National School Lunch Program) and Hawaiʻi's free school meals.

Census SPM Technical Documentation §4.3.1 counts the value of free and
reduced-price school meals as an SPM resource::

    annual_value = value per meal × 180 school days × students eligible

Who is counted
--------------
Dependents enrolled in kindergarten to grade 12, from the person records
(PUMS ``SCHG`` 02-14), split by ``SCH``: 2 is public school, 3 is private
school or home school. PUMS counts a charter school as public (the ACS asks
"public school or public college": a school controlled and supported
primarily by government). Preschool is left out. Filers and children no tax
unit claims are not counted (about 1% of Hawaiʻi's K-12 students).

Callers pass ``persons``. A frame that already carries the count columns
(``SCHOOL_COLUMNS``, written by an earlier call) needs nothing more. Without
either, a fallback counts dependents aged 5 to 17 from
``dependents_details`` (else every dependent) as public-school students, and
logs a warning. No forecast script relies on it.

Eligibility
-----------
By the school year that ends in the tax year (TY2027 is school year 2026-27):

  * Federal rule, public and private school students alike: free to 130% of
    poverty, reduced price to 185% (categorical eligibility and CEP schools
    are not modelled). NSLP is open to public and nonprofit private schools;
    which private schools take part is not modelled, so all are.
  * Act 139, SLH 2025 (HRS §302A-404), public school students only:
    2025-26, free to 185% (students who qualify for reduced price);
    2026-27 on, free to 300% (every student enrolled in a department school).
    The statute says "department school"; PUMS cannot tell a charter school
    from a department school, so charter students are treated alike.

``tax_year`` picks the reimbursement rates and the FPL guidelines;
``law_year`` (default ``tax_year``) picks the eligibility rule. The rate
tables stop at 2025, so a run that models a later year with 2025 rates must
pass ``law_year``, or it gets the old rule.

Value of a meal
---------------
  * To 185% of poverty: the federal reimbursement for the federal tier (free
    or reduced), the SPM convention. A reduced-price student Act 139 makes
    free takes the free rate.
  * Above 185%, made free by Act 139: what the family would otherwise pay,
    HIDOE's student lunch price ($2.50 in PreK-8, $2.75 in grades 9-12;
    school years 2025-26 and 2026-27). Breakfast ($1.10) is free too and is
    not counted, as for every other tier.

So the value per child steps down at 185% although a public-school family
pays nothing on either side. ``public_free_as_price`` values every meal
Act 139 makes free or keeps free at the price, for measures of what a family
gains or loses with a raise (``analyses/benefit_cliff_map.py``).

Hawaii operates on a separate USDA reimbursement schedule (higher than the
contiguous-US rate under 42 U.S.C. §1759a).

Sources:
https://data.capitol.hawaii.gov/sessions/sessionlaws/Years/SLH2025/SLH2025_Act139.pdf
https://hawaiipublicschools.org/school-services/school-food-services/free-and-reduced-priced-meals-program/

No participation adjustment: every eligible student is assumed to eat.

Reform DSL (``Reform.benefit_overrides["school_lunch"]``):

  * ``free_reimbursement_pct``         multiplier on per-meal free rate
  * ``reduced_reimbursement_pct``      multiplier on per-meal reduced rate
  * ``school_days``                    school-year length (default 180)
  * ``income_threshold_factor``        multiplier on the eligibility ratios
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from tax_modeler.errors import ConfigError

from ._fpl import fpl_year_for, hawaii_fpl

LOG = logging.getLogger(__name__)

# USDA Food & Nutrition Service "National School Lunch Program Hawaii
# reimbursement rates" — annual notices in the Federal Register. Values
# below are the per-meal federal reimbursement (children eligible at
# severe-need / free / reduced-price tiers, blended; Hawaii rates differ
# from contiguous-US rates per 42 U.S.C. §1759a).
_HAWAII_FREE_RATE_PER_MEAL = {
    2022: 4.21, 2023: 4.51, 2024: 4.74, 2025: 4.87,
}
_HAWAII_REDUCED_RATE_PER_MEAL = {
    2022: 3.81, 2023: 4.11, 2024: 4.34, 2025: 4.47,
}
_SCHOOL_DAYS_PER_YEAR = 180  # HI DOE standard

_FREE_FPL_RATIO = 1.30
_REDUCED_FPL_RATIO = 1.85
# Act 139, SLH 2025: the first tax year of each rule for public-school students.
_ACT139_REDUCED_FREE_YEAR = 2026         # school year 2025-26
_ACT139_FIRST_300_YEAR = 2027            # school year 2026-27 on
_ACT139_FPL_RATIO = 3.00
# HIDOE student lunch prices, school years 2025-26 and 2026-27 (see the module docstring).
_PAID_LUNCH_PRICE_K8 = 2.50
_PAID_LUNCH_PRICE_HIGH = 2.75

#: Students per tax unit: public school PreK-8 price band (K-8), public 9-12, private or home school K-12.
SCHOOL_COLUMNS = ("school_students_public_k8", "school_students_public_high", "school_students_private")


def act139_public_free_ratio(law_year: int) -> float:
    """The multiple of poverty to which Act 139 makes meals free in public schools; 0 before the act."""
    if law_year >= _ACT139_FIRST_300_YEAR:
        return _ACT139_FPL_RATIO
    if law_year >= _ACT139_REDUCED_FREE_YEAR:
        return _REDUCED_FPL_RATIO
    return 0.0


@dataclass(frozen=True)
class SchoolLunchParameters:
    free_rate_per_meal: float = _HAWAII_FREE_RATE_PER_MEAL[2024]
    reduced_rate_per_meal: float = _HAWAII_REDUCED_RATE_PER_MEAL[2024]
    school_days: int = _SCHOOL_DAYS_PER_YEAR
    free_fpl_ratio: float = _FREE_FPL_RATIO
    reduced_fpl_ratio: float = _REDUCED_FPL_RATIO
    free_reimbursement_pct: float = 1.0
    reduced_reimbursement_pct: float = 1.0
    income_threshold_factor: float = 1.0
    public_free_fpl_ratio: float = 0.0               # Act 139's limit for public-school students
    paid_price_k8: float = _PAID_LUNCH_PRICE_K8
    paid_price_high: float = _PAID_LUNCH_PRICE_HIGH
    public_free_as_price: bool = False               # value Act 139 meals at the price at every income


def hawaii_school_lunch_parameters(tax_year: int = 2024, *, law_year: int | None = None) -> SchoolLunchParameters:
    """Hawaii school meal parameters: ``tax_year``'s rates, the eligibility rule of ``law_year`` (else ``tax_year``)."""
    if tax_year not in _HAWAII_FREE_RATE_PER_MEAL:
        raise ConfigError(
            f"School-lunch parameters not defined for tax year {tax_year}",
            available=sorted(_HAWAII_FREE_RATE_PER_MEAL),
        )
    return SchoolLunchParameters(
        public_free_fpl_ratio=act139_public_free_ratio(tax_year if law_year is None else law_year),
        free_rate_per_meal=_HAWAII_FREE_RATE_PER_MEAL[tax_year],
        reduced_rate_per_meal=_HAWAII_REDUCED_RATE_PER_MEAL[tax_year],
    )


def with_school_lunch_overrides(
    base: SchoolLunchParameters, overrides: Mapping[str, object] | None
) -> SchoolLunchParameters:
    if not overrides:
        return base
    valid = set(base.__dataclass_fields__)
    bad = set(overrides) - valid
    if bad:
        raise ConfigError(
            f"unknown school-lunch override keys: {sorted(bad)}",
            available=sorted(valid),
        )
    return replace(base, **dict(overrides))


def count_students(units: pd.DataFrame, persons: pd.DataFrame) -> pd.DataFrame:
    """``units`` with ``SCHOOL_COLUMNS``, counted from each unit's dependents in ``persons``.

    ``persons`` needs ``SCH``, ``SCHG`` and ``person_id`` (or ``SERIALNO`` and ``SPORDER``); ``units`` the
    dependents' person ids (``dependent_person_ids``, or ``dependents`` before it becomes records).
    """
    ids = _dependent_ids(units)
    keys = (persons["person_id"].astype(str) if "person_id" in persons.columns
            else persons["SERIALNO"].astype(str) + "_" + persons["SPORDER"].astype(int).astype(str))
    sector = pd.to_numeric(persons["SCH"], errors="coerce")
    grade = pd.to_numeric(persons["SCHG"], errors="coerce")
    public = sector == 2
    groups = (public & grade.between(2, 10), public & grade.between(11, 14), (sector == 3) & grade.between(2, 14))
    out = units.copy()
    for column, mask in zip(SCHOOL_COLUMNS, groups, strict=True):
        members = set(keys[mask.to_numpy()])
        out[column] = [sum(str(i) in members for i in unit) for unit in ids]
    return out


def _dependent_ids(units: pd.DataFrame) -> list:
    for column in ("dependent_person_ids", "dependents"):
        if column not in units.columns:
            continue
        values = [v if isinstance(v, (list, tuple, np.ndarray)) else [] for v in units[column]]
        if not any(isinstance(x, dict) for v in values for x in v):
            return values
    raise KeyError("units carry no dependent person ids")


def _fallback_students(units: pd.DataFrame) -> pd.DataFrame:
    """``SCHOOL_COLUMNS`` without person records: ages 5 to 17 from ``dependents_details``, else every
    dependent, all as public-school students."""
    n_dep = units["num_dependents"].fillna(0).astype(int).clip(lower=0).to_numpy()
    records = units["dependents_details"] if "dependents_details" in units.columns else [None] * len(units)
    k8, high = [], []
    for n, unit in zip(n_dep, records, strict=True):
        if isinstance(unit, (list, tuple)) and len(unit) == n and all(isinstance(d, dict) and "age" in d for d in unit):
            k8.append(sum(5 <= d["age"] <= 13 for d in unit))
            high.append(sum(14 <= d["age"] <= 17 for d in unit))
        else:
            k8.append(int(n))
            high.append(0)
    return units.assign(**dict(zip(SCHOOL_COLUMNS, (k8, high, np.zeros(len(units), dtype=int)), strict=True)))


def _with_students(units: pd.DataFrame, persons: pd.DataFrame | None) -> pd.DataFrame:
    if persons is not None:
        try:
            return count_students(units, persons)
        except KeyError as missing:
            LOG.warning("school meals: cannot count students from the person records (%s); using the fallback", missing)
    elif set(SCHOOL_COLUMNS) <= set(units.columns):
        return units
    else:
        LOG.warning("school meals: no person records passed; counting dependents by age as public-school students")
    return _fallback_students(units)


def compute_school_lunch_for_units(
    units: pd.DataFrame,
    *,
    tax_year: int = 2024,
    law_year: int | None = None,
    persons: pd.DataFrame | None = None,
    params: SchoolLunchParameters | None = None,
    overrides: Mapping[str, object] | None = None,
    out_col: str = "school_lunch_amount",
) -> pd.DataFrame:
    """Compute the annual school meal resource per tax unit.

    Students come from ``persons`` (see the module docstring). Eligibility is
    the tax unit's income over the ``tax_year`` poverty guideline against the
    limits of ``law_year`` (default ``tax_year``). Pass ``params`` or
    ``law_year``, not both.

    The output is a positive column read by
    :func:`tax_modeler.poverty.spm.compute_spm_resources`; the student counts
    are left on the frame.
    """
    if params is not None and law_year is not None:
        raise ConfigError("pass params or law_year, not both: params already holds the eligibility limits")
    p = with_school_lunch_overrides(
        params or hawaii_school_lunch_parameters(tax_year, law_year=law_year), overrides
    )
    df = _with_students(units.copy(), persons)

    is_joint = (df["filing_status"] == "married_filing_jointly").to_numpy()
    n_dep = df["num_dependents"].fillna(0).astype(int).clip(lower=0).to_numpy()
    hh_size = 1 + is_joint.astype(int) + n_dep
    income = df["income"].fillna(0).astype(float).to_numpy() if "income" in df.columns else (
        df["total_cash_income"].fillna(0).astype(float).to_numpy()
    )
    fpl = np.array([hawaii_fpl(fpl_year_for(tax_year), household_size=int(s)) for s in hh_size])
    ratio = np.where(fpl > 0, income / fpl, 0.0)

    factor = p.income_threshold_factor
    free = ratio <= p.free_fpl_ratio * factor
    reduced = ~free & (ratio <= p.reduced_fpl_ratio * factor)
    state_free = ratio <= p.public_free_fpl_ratio * factor

    annual_free = p.free_rate_per_meal * p.free_reimbursement_pct * p.school_days
    annual_reduced = p.reduced_rate_per_meal * p.reduced_reimbursement_pct * p.school_days
    federal = np.where(free, annual_free, np.where(reduced, annual_reduced, 0.0))

    k8, high, private = (df[c].to_numpy(dtype=float) for c in SCHOOL_COLUMNS)
    amount = federal * private
    for count, price in ((k8, p.paid_price_k8), (high, p.paid_price_high)):
        public = np.where(state_free & (free | reduced), annual_free,
                          np.where(state_free, price * p.school_days, federal))
        if p.public_free_as_price:
            public = np.where(state_free, price * p.school_days, public)
        amount = amount + public * count
    df[out_col] = amount
    return df


__all__ = [
    "SCHOOL_COLUMNS",
    "SchoolLunchParameters",
    "act139_public_free_ratio",
    "compute_school_lunch_for_units",
    "count_students",
    "hawaii_school_lunch_parameters",
    "with_school_lunch_overrides",
]
