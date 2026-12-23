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

Callers pass ``persons``. A frame that already carries the count and
certification columns (written by an earlier call) needs nothing more.
Without either, a fallback counts dependents aged 5 to 17 from
``dependents_details`` (else every dependent) as public-school students, and
logs a warning. No forecast script relies on it.

Who is certified, and who eats
------------------------------
Eligibility by income is not receipt. Two things are anchored to
administrative figures (``data/admin_caseload/hawaii_school_meals.csv``,
public and charter schools), and kept apart:

  * **Certification** (approved for free or reduced price), pinned by the NCES
    Common Core of Data counts HIDOE reports: 63,107 free and 14,919 reduced,
    SY2023-24. Certified places go to the lowest income band first (to 130% of
    poverty, 130-185%, 185-300%, above), and every student within a band has
    the same chance, by a hash of the person id. The counts exceed the model's
    students at or below 185% (direct certification and categorical
    eligibility do not use this income test), so all of those are certified and
    the rest come from 185-300%.
  * **Participation** (share of school days a student eats a school lunch),
    pinned by HIDOE's SY2024-25 student meals by category. HIDOE reports
    breakfasts and lunches together; lunches are taken as the same share of
    each category as of all meals in USDA's Hawaiʻi figures for FY2025 (75%).
    Lunches a day over certified students gives the free and reduced rates;
    paid lunches over students not certified gives the paid rate.

The certification draw is made once, on the statewide population passed in,
and kept in ``SCHOOL_CERT_COLUMNS``: for each income band, how many of the
unit's students would be certified at that income. A later call on the same
frame with a changed income reads them, so nothing is redrawn or re-ranked.
The counts are held at SY2023-24 whatever year is modelled.

Act 139 makes meals free to students who were paying, whose participation
has not been observed. Public students at 185-300% who are not certified take
``newly_free_participation``: by default the paid rate (the floor), with
``NEWLY_FREE_HIGH`` the rate of a reduced-price student outside Community
Eligibility schools.

Community Eligibility Provision (CEP) schools feed every student free at any
income (46,836 enrolled in SY2023-24, 15,580 of them not certified). The model
cannot place students in schools and ignores it: those not certified get no
value. Their meals are still inside HIDOE's free and paid counts.

Private and home-school students get no value: the administrative figures
cover public and charter schools, whose meals are about 98% of USDA's total
for the state.

``full_participation`` turns all of this off: every student eligible by income
takes a lunch every day, private school students included.

Eligibility
-----------
By the school year that ends in the tax year (TY2027 is school year 2026-27):

  * Federal rule: free to 130% of poverty, reduced price to 185%.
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
  * Certified students: the federal reimbursement for their category (free or
    reduced), the SPM convention. A reduced-price student Act 139 makes free
    takes the free rate.
  * Not certified, made free by Act 139: what the family would otherwise pay,
    HIDOE's student lunch price ($2.50 in PreK-8, $2.75 in grades 9-12;
    school years 2025-26 and 2026-27). Breakfast ($1.10) is free too and is
    not counted, as for every other category.

``public_free_as_price``, for measures of what a family gains or loses with a
raise (``analyses/benefit_cliff_map.py``), values every meal Act 139 makes
free or keeps free at the price, with the unit's participation held at its
baseline: no step while the meals stay free, and the whole value lost above
the limit.

Hawaii operates on a separate USDA reimbursement schedule (higher than the
contiguous-US rate under 42 U.S.C. §1759a).

Sources (the anchors' own are in the CSV):
https://data.capitol.hawaii.gov/sessions/sessionlaws/Years/SLH2025/SLH2025_Act139.pdf
https://hawaiipublicschools.org/school-services/school-food-services/free-and-reduced-priced-meals-program/

Reform DSL (``Reform.benefit_overrides["school_lunch"]``):

  * ``free_reimbursement_pct``         multiplier on per-meal free rate
  * ``reduced_reimbursement_pct``      multiplier on per-meal reduced rate
  * ``school_days``                    school-year length (default 180)
  * ``income_threshold_factor``        multiplier on the eligibility ratios
  * ``newly_free_participation``       share of days newly free students eat
  * ``full_participation``             every eligible student eats every day
  * ``spread_certification``           certify at one rate to 300% of poverty, not lowest band first
                                       (a sensitivity; takes effect when the draw is made)
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from tax_modeler.errors import ConfigError

from ._fpl import fpl_year_for, hawaii_fpl
from .snap import _hash_uniform

LOG = logging.getLogger(__name__)

_ANCHORS = Path(__file__).resolve().parents[1] / "data" / "admin_caseload" / "hawaii_school_meals.csv"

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

#: Income bands of the certification draw: to the free limit, to the reduced limit, to Act 139's, above.
_BANDS = 4
#: Per income band, a unit's public students certified free, and certified at all, were its income in that band.
SCHOOL_CERT_COLUMNS = tuple(f"school_certified_{kind}_{band}" for kind in ("free", "any") for band in range(_BANDS))
#: The income band the unit was in when the draw was made.
SCHOOL_BASE_BAND = "school_meal_base_band"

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
class SchoolMealAnchors:
    """Hawaiʻi public and charter school figures: certified students, and meals served in the year."""

    certified_free: float
    certified_reduced: float
    enrollment: float
    cep_certified_free: float
    cep_certified_reduced: float
    cep_enrollment: float
    meals_free: float                    # breakfasts and lunches
    meals_reduced: float
    meals_paid: float
    lunches_all_schools: float           # USDA, every Hawaiʻi school in the program
    breakfasts_all_schools: float
    school_days: int = _SCHOOL_DAYS_PER_YEAR

    @property
    def lunch_share(self) -> float:
        return self.lunches_all_schools / (self.lunches_all_schools + self.breakfasts_all_schools)

    def lunches_a_day(self, category: str) -> float:
        return getattr(self, f"meals_{category}") * self.lunch_share / self.school_days

    @property
    def free_participation(self) -> float:
        return self.lunches_a_day("free") / self.certified_free

    @property
    def reduced_participation(self) -> float:
        return self.lunches_a_day("reduced") / self.certified_reduced

    @property
    def paid_participation(self) -> float:
        return self.lunches_a_day("paid") / (self.enrollment - self.certified_free - self.certified_reduced)

    @property
    def reduced_participation_outside_cep(self) -> float:
        """Reduced-price lunches are claimed only outside CEP schools."""
        return self.lunches_a_day("reduced") / (self.certified_reduced - self.cep_certified_reduced)


@lru_cache(maxsize=1)
def school_meal_anchors() -> SchoolMealAnchors:
    t = pd.read_csv(_ANCHORS).set_index(["measure", "category"])["value"]
    return SchoolMealAnchors(
        certified_free=float(t["certified", "free"]), certified_reduced=float(t["certified", "reduced"]),
        enrollment=float(t["enrollment", "all"]),
        cep_certified_free=float(t["cep_certified", "free"]),
        cep_certified_reduced=float(t["cep_certified", "reduced"]), cep_enrollment=float(t["cep_enrollment", "all"]),
        meals_free=float(t["student_meals", "free"]), meals_reduced=float(t["student_meals", "reduced"]),
        meals_paid=float(t["student_meals", "paid"]), lunches_all_schools=float(t["lunches_served", "all"]),
        breakfasts_all_schools=float(t["breakfasts_served", "all"]),
    )


#: The high case for students Act 139 newly makes free; the default is the paid rate.
NEWLY_FREE_HIGH = school_meal_anchors().reduced_participation_outside_cep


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
    free_participation: float = 1.0                  # share of school days a free-certified student eats
    reduced_participation: float = 1.0
    newly_free_participation: float = 1.0            # public 185-300%, not certified, once Act 139 reaches them
    full_participation: bool = False                 # every eligible student, every day
    spread_certification: bool = False               # sensitivity: one chance for all students to Act 139's limit


def hawaii_school_lunch_parameters(tax_year: int = 2024, *, law_year: int | None = None) -> SchoolLunchParameters:
    """Hawaii school meal parameters: ``tax_year``'s rates, the eligibility rule of ``law_year`` (else ``tax_year``)."""
    if tax_year not in _HAWAII_FREE_RATE_PER_MEAL:
        raise ConfigError(
            f"School-lunch parameters not defined for tax year {tax_year}",
            available=sorted(_HAWAII_FREE_RATE_PER_MEAL),
        )
    anchors = school_meal_anchors()
    return SchoolLunchParameters(
        free_participation=anchors.free_participation,
        reduced_participation=anchors.reduced_participation,
        newly_free_participation=anchors.paid_participation,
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
    return _count(units, persons)[0]


def _count(units: pd.DataFrame, persons: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:
    """:func:`count_students`, and each unit's public-school students' person ids."""
    ids = _dependent_ids(units)
    keys = (persons["person_id"].astype(str) if "person_id" in persons.columns
            else persons["SERIALNO"].astype(str) + "_" + persons["SPORDER"].astype(int).astype(str))
    sector = pd.to_numeric(persons["SCH"], errors="coerce")
    grade = pd.to_numeric(persons["SCHG"], errors="coerce")
    public = sector == 2
    groups = (public & grade.between(2, 10), public & grade.between(11, 14), (sector == 3) & grade.between(2, 14))
    out = units.drop(columns=[*SCHOOL_CERT_COLUMNS, SCHOOL_BASE_BAND], errors="ignore").copy()
    for column, mask in zip(SCHOOL_COLUMNS, groups, strict=True):
        members = set(keys[mask.to_numpy()])
        out[column] = [sum(str(i) in members for i in unit) for unit in ids]
    members = set(keys[(public & grade.between(2, 14)).to_numpy()])
    return out, [[str(i) for i in unit if str(i) in members] for unit in ids]


def _dependent_ids(units: pd.DataFrame) -> list:
    for column in ("dependent_person_ids", "dependents"):
        if column not in units.columns:
            continue
        values = [v if isinstance(v, (list, tuple, np.ndarray)) else [] for v in units[column]]
        if not any(isinstance(x, dict) for v in values for x in v):
            return values
    raise KeyError("units carry no dependent person ids")


def _placeholder_keys(units: pd.DataFrame, students: np.ndarray) -> list[list[str]]:
    """A key per public student without person ids: the unit's ``filer_id`` (else index) and a number."""
    ids = units["filer_id"] if "filer_id" in units.columns else units.index
    return [[f"{u}:{i}" for i in range(int(n))] for u, n in zip(ids, students, strict=True)]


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
    out = units.drop(columns=[*SCHOOL_CERT_COLUMNS, SCHOOL_BASE_BAND], errors="ignore")
    return out.assign(**dict(zip(SCHOOL_COLUMNS, (k8, high, np.zeros(len(units), dtype=int)), strict=True)))


def _with_students(units: pd.DataFrame, persons: pd.DataFrame | None) -> tuple[pd.DataFrame, list | None]:
    """The frame with its student counts, and the public students' ids where they are known."""
    if persons is not None:
        try:
            return _count(units, persons)
        except KeyError as missing:
            LOG.warning("school meals: cannot count students from the person records (%s); using the fallback", missing)
    elif set(SCHOOL_COLUMNS) <= set(units.columns):
        return units, None
    else:
        LOG.warning("school meals: no person records passed; counting dependents by age as public-school students")
    return _fallback_students(units), None


def _income_ratio(df: pd.DataFrame, tax_year: int) -> np.ndarray:
    is_joint = (df["filing_status"] == "married_filing_jointly").to_numpy()
    n_dep = df["num_dependents"].fillna(0).astype(int).clip(lower=0).to_numpy()
    hh_size = 1 + is_joint.astype(int) + n_dep
    income = df["income"].fillna(0).astype(float).to_numpy() if "income" in df.columns else (
        df["total_cash_income"].fillna(0).astype(float).to_numpy()
    )
    fpl = np.array([hawaii_fpl(fpl_year_for(tax_year), household_size=int(s)) for s in hh_size])
    return np.where(fpl > 0, income / fpl, 0.0)


def _band(ratio: np.ndarray, p: SchoolLunchParameters) -> np.ndarray:
    edges = np.array([p.free_fpl_ratio, p.reduced_fpl_ratio, _ACT139_FPL_RATIO]) * p.income_threshold_factor
    return np.searchsorted(edges, ratio, side="left")          # an income on an edge is in the band below


def certification_rates(pool: np.ndarray, free: float, reduced: float, *,
                        spread: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Per income band (lowest first), the chance a student is certified free, and certified at all, when
    ``free`` then ``reduced`` places fill ``pool`` students from the bottom. ``spread``: instead every band but
    the top one has the same chance."""
    if spread:
        below = float(pool[:-1].sum())
        share_free = min(1.0, free / below) if below > 0 else float(free > 0)
        share_any = min(1.0, (free + reduced) / below) if below > 0 else float(free + reduced > 0)
        top = np.r_[np.ones(len(pool) - 1), 0.0]
        return share_free * top, share_any * top
    free_rate, any_rate = np.zeros(len(pool)), np.zeros(len(pool))
    for band, size in enumerate(pool):
        for target_left, into in ((free, "free"), (reduced, "reduced")):
            room = size if into == "free" else size * (1.0 - free_rate[band])
            placed = min(room, max(target_left, 0.0))
            share = placed / size if size > 0 else 0.0
            if into == "free":
                free_rate[band], any_rate[band], free = share, share, free - placed
            else:
                any_rate[band], reduced = free_rate[band] + share, reduced - placed
        if size <= 0:                                  # nobody here: the band takes the rate of the one below
            free_rate[band] = free_rate[band - 1] if band else float(free > 0)
            any_rate[band] = any_rate[band - 1] if band else float(free + reduced > 0)
    return free_rate, any_rate


def calibrate_certification(
    units: pd.DataFrame,
    student_ids: list | None,
    *,
    tax_year: int,
    params: SchoolLunchParameters,
    anchors: SchoolMealAnchors | None = None,
) -> pd.DataFrame:
    """``units`` (with ``SCHOOL_COLUMNS``) with ``SCHOOL_CERT_COLUMNS`` and ``SCHOOL_BASE_BAND``.

    Pass the statewide population: the admin counts are placed on whatever is passed. Weights are
    ``hh_weight``, else ``weight``, else 1. ``student_ids``: each unit's public students' ids.
    """
    a = anchors or school_meal_anchors()
    students = (units[SCHOOL_COLUMNS[0]] + units[SCHOOL_COLUMNS[1]]).to_numpy(dtype=float)
    ids = student_ids if student_ids is not None else _placeholder_keys(units, students)
    column = next((c for c in ("hh_weight", "weight") if c in units.columns), None)
    weight = units[column].fillna(0).to_numpy(dtype=float) if column else np.ones(len(units))
    band = _band(_income_ratio(units, tax_year), params)
    pool = np.bincount(band, weights=weight * students, minlength=_BANDS)
    free_rate, any_rate = certification_rates(pool, a.certified_free, a.certified_reduced,
                                              spread=params.spread_certification)

    draws = [_hash_uniform(unit, "school_meal_certification") for unit in ids]
    out = units.copy()
    for kind, rates in (("free", free_rate), ("any", any_rate)):
        for b in range(_BANDS):
            out[f"school_certified_{kind}_{b}"] = [int((u < rates[b]).sum()) for u in draws]
    out[SCHOOL_BASE_BAND] = band
    return out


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
    """Compute the annual school meal resource per tax unit (the expected value over school days).

    Students come from ``persons``, who is certified from the draw described in
    the module docstring (made here unless the frame already carries it, so
    pass the statewide population). Eligibility is the tax unit's income over
    the ``tax_year`` poverty guideline against the limits of ``law_year``
    (default ``tax_year``). Pass ``params`` or ``law_year``, not both.

    The output is a positive column read by
    :func:`tax_modeler.poverty.spm.compute_spm_resources`; the student counts
    and certification columns are left on the frame.
    """
    if params is not None and law_year is not None:
        raise ConfigError("pass params or law_year, not both: params already holds the eligibility limits")
    p = with_school_lunch_overrides(
        params or hawaii_school_lunch_parameters(tax_year, law_year=law_year), overrides
    )
    df, student_ids = _with_students(units.copy(), persons)
    ratio = _income_ratio(df, tax_year)

    factor = p.income_threshold_factor
    state_free = ratio <= p.public_free_fpl_ratio * factor
    annual_free = p.free_rate_per_meal * p.free_reimbursement_pct * p.school_days
    annual_reduced = p.reduced_rate_per_meal * p.reduced_reimbursement_pct * p.school_days
    k8, high, private = (df[c].to_numpy(dtype=float) for c in SCHOOL_COLUMNS)
    public = k8 + high
    # The family's saving a year on one lunch a day, averaged over the unit's public students.
    price = np.where(public > 0, (k8 * p.paid_price_k8 + high * p.paid_price_high) / np.maximum(public, 1), 0.0)
    price = price * p.school_days

    if p.full_participation:
        free = ratio <= p.free_fpl_ratio * factor
        reduced = ~free & (ratio <= p.reduced_fpl_ratio * factor)
        federal = np.where(free, annual_free, np.where(reduced, annual_reduced, 0.0))
        each = np.where(state_free & (free | reduced), annual_free, np.where(state_free, price, federal))
        if p.public_free_as_price:
            each = np.where(state_free, price, each)
        df[out_col] = federal * private + each * public
        return df

    if not set(SCHOOL_CERT_COLUMNS) <= set(df.columns):
        df = calibrate_certification(df, student_ids, tax_year=tax_year, params=p)
    certified_free = np.stack([df[f"school_certified_free_{b}"].to_numpy(float) for b in range(_BANDS)])
    certified_any = np.stack([df[f"school_certified_any_{b}"].to_numpy(float) for b in range(_BANDS)])
    band, row = _band(ratio, p), np.arange(len(df))
    free_n = certified_free[band, row]
    reduced_n = certified_any[band, row] - free_n

    # Act 139 reaches students who are not certified only above the federal reduced limit, from 2026-27.
    newly = state_free & (ratio > p.reduced_fpl_ratio * factor)
    others = np.where(newly, public - free_n - reduced_n, 0.0)
    amount = (free_n * p.free_participation * annual_free
              + reduced_n * p.reduced_participation * np.where(state_free, annual_free, annual_reduced)
              + others * p.newly_free_participation * price)

    if p.public_free_as_price:
        base = df[SCHOOL_BASE_BAND].to_numpy(dtype=int)
        base_free = certified_free[base, row]
        base_reduced = certified_any[base, row] - base_free
        reaches_300 = p.public_free_fpl_ratio >= _ACT139_FPL_RATIO
        base_others = np.where(reaches_300 & (base == 2), public - base_free - base_reduced, 0.0)
        eating = (base_free * p.free_participation + base_reduced * p.reduced_participation
                  + base_others * p.newly_free_participation)
        amount = np.where(state_free, eating * price, amount)
    df[out_col] = amount
    return df


__all__ = [
    "NEWLY_FREE_HIGH",
    "SCHOOL_BASE_BAND",
    "SCHOOL_CERT_COLUMNS",
    "SCHOOL_COLUMNS",
    "SchoolLunchParameters",
    "SchoolMealAnchors",
    "act139_public_free_ratio",
    "calibrate_certification",
    "certification_rates",
    "compute_school_lunch_for_units",
    "count_students",
    "hawaii_school_lunch_parameters",
    "school_meal_anchors",
    "with_school_lunch_overrides",
]
