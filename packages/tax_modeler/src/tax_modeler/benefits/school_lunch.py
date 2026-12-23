"""NSLP (National School Lunch Program) — free / reduced-price school meals.

Census SPM Technical Documentation §4.3.1 specifies that the cash-equivalent
value of free and reduced-price school meals is counted as an SPM resource.
The value is computed as::

    annual_value = USDA per-meal reimbursement × school days × eligible_children

Eligibility, by the school year that ends in the tax year (TY2027 is school
year 2026-27; a calendar year takes the rule of the school year ending in it):

  * Through 2024-25, the federal rule: free to 130% FPL, reduced price to
    185% FPL (categorical eligibility and CEP schools are not modelled).
  * 2025-26: free to 185% FPL. Act 139, SLH 2025 (HRS §302A-404(b)): students
    who qualify for reduced price receive free meals.
  * 2026-27 on: free to 300% FPL (§302A-404(c): every student enrolled in a
    department school with family income not more than 300% of the federal
    poverty level).

``tax_year`` picks the reimbursement rates and the FPL guidelines;
``law_year`` (default ``tax_year``) picks the eligibility rule. The rate
tables stop at 2025, so a run that models a later year with 2025 rates must
pass ``law_year``, or it gets the old rule.

A meal made free by Act 139 is valued like any free meal: the FY2025 federal
free-meal reimbursement ($4.87) a day of school. The State, not the federal
program, pays the difference for these students, and what a family saves is the
price it would have paid, so this is a convention, not a measured saving.

https://data.capitol.hawaii.gov/sessions/sessionlaws/Years/SLH2025/SLH2025_Act139.pdf

Hawaii operates on a separate USDA reimbursement schedule (higher than the
contiguous-US rate under 42 U.S.C. §1759a). For FY2022 the Hawaii free-meal
federal reimbursement rate was $4.21/meal; reduced-price was $3.81/meal.

The model here imputes per-tax-unit annual value from filing-unit income +
dependent count, with a flat 180-day school year (HI DOE standard).

Implementation notes:

  * Dependents are counted as "children" — slight overcount for college-age
    dependents (~5% over) but conservative for SPM-targeting accuracy.
  * Public and private school are not told apart: every dependent counts, so
    Act 139's department-school rule also reaches private-school children.
  * No school-day participation rate adjustment — Census uses a "usually
    eats at school" CPS ASEC question; we assume eligible kids participate
    in school lunch (CPS take-up rate for free-eligible kids is ~95%).
  * The amount is added to SPM resources (gross-up positive), mirroring
    how SNAP / housing / LIHEAP are treated.

Reform DSL (``Reform.benefit_overrides["school_lunch"]``):

  * ``free_reimbursement_pct``         multiplier on per-meal free rate
  * ``reduced_reimbursement_pct``      multiplier on per-meal reduced rate
  * ``school_days``                    school-year length (default 180)
  * ``income_threshold_factor``        multiplier on the eligibility ratios
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from tax_modeler.errors import ConfigError

from ._fpl import fpl_year_for, hawaii_fpl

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
# Act 139, SLH 2025: the last tax year of each rule (see the module docstring).
_ACT139_REDUCED_FREE_YEAR = 2026         # school year 2025-26
_ACT139_FIRST_300_YEAR = 2027            # school year 2026-27 on
_ACT139_FPL_RATIO = 3.00


def school_meal_fpl_ratios(law_year: int) -> tuple[float, float]:
    """The income limits, as multiples of poverty, for ``(free, reduced price)`` meals in Hawaiʻi."""
    if law_year >= _ACT139_FIRST_300_YEAR:
        return _ACT139_FPL_RATIO, _ACT139_FPL_RATIO
    if law_year >= _ACT139_REDUCED_FREE_YEAR:
        return _REDUCED_FPL_RATIO, _REDUCED_FPL_RATIO
    return _FREE_FPL_RATIO, _REDUCED_FPL_RATIO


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


def hawaii_school_lunch_parameters(tax_year: int = 2024, *, law_year: int | None = None) -> SchoolLunchParameters:
    """Hawaii school meal parameters: ``tax_year``'s rates, the eligibility rule of ``law_year`` (else ``tax_year``)."""
    if tax_year not in _HAWAII_FREE_RATE_PER_MEAL:
        raise ConfigError(
            f"School-lunch parameters not defined for tax year {tax_year}",
            available=sorted(_HAWAII_FREE_RATE_PER_MEAL),
        )
    free_ratio, reduced_ratio = school_meal_fpl_ratios(tax_year if law_year is None else law_year)
    return SchoolLunchParameters(
        free_fpl_ratio=free_ratio,
        reduced_fpl_ratio=reduced_ratio,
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


def compute_school_lunch_for_units(
    units: pd.DataFrame,
    *,
    tax_year: int = 2024,
    law_year: int | None = None,
    params: SchoolLunchParameters | None = None,
    overrides: Mapping[str, object] | None = None,
    out_col: str = "school_lunch_amount",
) -> pd.DataFrame:
    """Compute annual free/reduced-price school meal resource per tax unit.

    Eligibility is the tax unit's income over the ``tax_year`` poverty
    guideline against the limits of ``law_year`` (default ``tax_year``; see
    :func:`school_meal_fpl_ratios`): the free rate up to the free limit, the
    reduced-price rate up to the reduced limit, else $0. Pass ``params`` or
    ``law_year``, not both.

    The output is added as a positive column read by
    :func:`tax_modeler.poverty.spm.compute_spm_resources` (via the
    ``school_lunch_col`` parameter).
    """
    if params is not None and law_year is not None:
        raise ConfigError("pass params or law_year, not both: params already holds the eligibility limits")
    p = with_school_lunch_overrides(
        params or hawaii_school_lunch_parameters(tax_year, law_year=law_year), overrides
    )
    df = units.copy()

    is_joint = (df["filing_status"] == "married_filing_jointly").to_numpy()
    n_dep = df["num_dependents"].fillna(0).astype(int).clip(lower=0).to_numpy()
    hh_size = 1 + is_joint.astype(int) + n_dep
    income = df["income"].fillna(0).astype(float).to_numpy() if "income" in df.columns else (
        df["total_cash_income"].fillna(0).astype(float).to_numpy()
    )
    fpl = np.array([hawaii_fpl(fpl_year_for(tax_year), household_size=int(s)) for s in hh_size])
    fpl_ratio = np.where(fpl > 0, income / fpl, 0.0)

    free_cap = p.free_fpl_ratio * p.income_threshold_factor
    reduced_cap = p.reduced_fpl_ratio * p.income_threshold_factor

    annual_free = (
        p.free_rate_per_meal * p.free_reimbursement_pct * p.school_days
    )
    annual_reduced = (
        p.reduced_rate_per_meal * p.reduced_reimbursement_pct * p.school_days
    )

    has_kids = n_dep > 0
    per_child = np.where(
        fpl_ratio <= free_cap, annual_free,
        np.where(fpl_ratio <= reduced_cap, annual_reduced, 0.0),
    )
    amt = np.where(has_kids, per_child * n_dep, 0.0)
    df[out_col] = amt
    return df


__all__ = [
    "SchoolLunchParameters",
    "compute_school_lunch_for_units",
    "hawaii_school_lunch_parameters",
    "school_meal_fpl_ratios",
    "with_school_lunch_overrides",
]
