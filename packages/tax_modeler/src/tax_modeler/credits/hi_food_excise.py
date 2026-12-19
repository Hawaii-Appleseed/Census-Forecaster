"""Hawaii Refundable Food/Excise Tax Credit (HRS §235-55.85).

The Food/Excise Tax Credit offsets the regressive burden of the Hawaii
General Excise Tax (GET) on food and basic goods. It is refundable and is
claimed per qualified exemption, at a flat amount set by an AGI table.

Statutory schedules (§235-55.85(b); AGI is federal AGI, §235-55.85(g)):

* **Act 163, SLH 2023** — taxable years 2023 through 2027. Act 163 is
  repealed on December 31, 2027 and subsection (b) is reenacted as it read
  before (L 2023, c 163, §5), so the earlier table returns for 2028 onward.
* **Prior law** (L 2015, c 223) — taxable years before 2023 and from 2028.

Computation::

    credit = amount(AGI band, filing-status table) × qualified exemptions

Qualified exemptions = filer + spouse (joint) + dependents. The statute's
further limits on who may claim and which exemptions count are applied when the
units carry ``food_qualified_share`` (:func:`qualified_exemption_share`, from
the person file): a filer who could be claimed as someone else's dependent gets
nothing (§235-55.85(a)), and each member counts only if present in Hawaii more
than nine months of the year (§235-55.85(c)). There is no extra exemption for
age 65+ or disability, as the statute provides.

This supersedes three approximations that matched neither schedule: a linear
phase-out ($110 per exemption fading out over $30K-$50K single / $50K-$70K
joint) here and in adjustments/hawaii_credits.py, and a flat $110 per
exemption below $20K / $30K in liability/hawaii.py. Both of those now call
:func:`food_excise_credit`.

Reform DSL (``Reform.benefit_overrides["hi_food_excise"]``):

  * ``single`` / ``joint``    replacement tables: tuples of (AGI ceiling, amount)
  * ``amount_pct``            multiplier on every amount (default 1.0)
  * ``income_threshold_factor`` multiplier on every AGI ceiling (default 1.0)
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
import pandas as pd

from tax_modeler.errors import ConfigError

Schedule = tuple[tuple[float, float], ...]   # ((AGI ceiling, credit per exemption), ...)

# §235-55.85(b) as amended by Act 163 (2023): "Under $15,000 ... $220" etc.
ACT163_SINGLE: Schedule = (
    (15_000, 220), (20_000, 200), (25_000, 170), (30_000, 140), (40_000, 110),
)
ACT163_JOINT: Schedule = ACT163_SINGLE + ((50_000, 90), (60_000, 70))

# §235-55.85(b) before Act 163 (L 2015, c 223), reenacted from TY2028.
PRIOR_SINGLE: Schedule = (
    (5_000, 110), (10_000, 100), (15_000, 85), (20_000, 70), (30_000, 55),
)
PRIOR_JOINT: Schedule = PRIOR_SINGLE + ((40_000, 45), (50_000, 35))

ACT163_FIRST_YEAR = 2023
ACT163_LAST_YEAR = 2027           # repealed December 31, 2027

# The "joint" table covers heads of household, surviving spouses, spouses
# filing separately and married couples filing jointly.
_JOINT_TABLE_STATUSES = frozenset({
    "married_filing_jointly", "head_of_household", "married_filing_separately",
    "qualifying_widow", "qualifying_surviving_spouse",
})


@dataclass(frozen=True)
class HawaiiFoodExciseParameters:
    """Food/excise credit schedules. Defaults are the Act 163 (TY2023-2027) law."""

    single: Schedule = ACT163_SINGLE
    joint: Schedule = ACT163_JOINT
    amount_pct: float = 1.0
    income_threshold_factor: float = 1.0


def hawaii_food_excise_parameters(tax_year: int | None = None) -> HawaiiFoodExciseParameters:
    """Year-aware parameters: Act 163 for TY2023-2027, prior law otherwise.

    With ``tax_year`` omitted, returns the Act 163 schedule (law in effect
    when this was written, 2026).
    """
    return _food_excise_parameters(tax_year)


@cache
def _food_excise_parameters(tax_year: int | None) -> HawaiiFoodExciseParameters:
    # Cached: the parameters are frozen, and the scalar credit asks for them
    # once per tax unit.
    if tax_year is None or ACT163_FIRST_YEAR <= tax_year <= ACT163_LAST_YEAR:
        return HawaiiFoodExciseParameters()
    return HawaiiFoodExciseParameters(single=PRIOR_SINGLE, joint=PRIOR_JOINT)


def with_food_excise_overrides(
    base: HawaiiFoodExciseParameters, overrides: Mapping[str, object] | None
) -> HawaiiFoodExciseParameters:
    if not overrides:
        return base
    valid = set(base.__dataclass_fields__)
    bad = set(overrides) - valid
    if bad:
        raise ConfigError(
            f"unknown HI food/excise override keys: {sorted(bad)}",
            available=sorted(valid),
        )
    return replace(base, **dict(overrides))


def _per_exemption(agi: np.ndarray, schedule: Schedule, factor: float) -> np.ndarray:
    """Amount per exemption from a bracket table; 0 at or above the last ceiling."""
    ceilings = np.array([c for c, _ in schedule], dtype=float) * factor
    amounts = np.append(np.array([a for _, a in schedule], dtype=float), 0.0)
    return amounts[np.searchsorted(ceilings, agi, side="right")]


def food_excise_credit(
    agi: float,
    filing_status: str,
    n_exemptions: int,
    tax_year: int | None = None,
    params: HawaiiFoodExciseParameters | None = None,
) -> float:
    """Scalar §235-55.85 credit for one tax unit (the per-filer liability and
    legacy credit paths). ``n_exemptions`` = filer + spouse + dependents."""
    p = params or hawaii_food_excise_parameters(tax_year)
    table = p.joint if filing_status in _JOINT_TABLE_STATUSES else p.single
    ceilings, amounts = _schedule_lists(table, p.income_threshold_factor)
    # _per_exemption for one value: the same float comparisons and products.
    per_ex = amounts[bisect_right(ceilings, max(float(agi), 0.0))]
    return float(per_ex * max(int(n_exemptions), 0) * p.amount_pct)


@cache
def _schedule_lists(schedule: Schedule, factor: float) -> tuple[list[float], list[float]]:
    """``_per_exemption``'s ceilings and amounts as Python floats."""
    return ([float(c) * factor for c, _ in schedule], [float(a) for _, a in schedule] + [0.0])


def compute_hi_food_excise_for_units(
    units: pd.DataFrame,
    *,
    tax_year: int | None = None,
    params: HawaiiFoodExciseParameters | None = None,
    overrides: Mapping[str, object] | None = None,
    out_col: str = "hi_food_excise_amount",
) -> pd.DataFrame:
    """Compute the HI Food/Excise Tax Credit per tax unit.

    ``tax_year`` selects the statutory schedule when ``params`` is not given.
    The AGI tested is ``federal_agi`` when the frame has it (§235-55.85(g):
    federal adjusted gross income, which leaves out untaxed Social Security),
    and ``income`` otherwise. Until December 2026 it was always ``income``,
    the unit's total income, which counted all Social Security and so left
    out eligible households living mostly on benefits. When the frame carries
    ``food_qualified_share`` (:func:`qualified_exemption_share`) the credit is
    scaled by it.
    """
    p = with_food_excise_overrides(
        params or hawaii_food_excise_parameters(tax_year), overrides
    )
    df = units.copy()

    agi_col = "federal_agi" if "federal_agi" in df.columns else "income"
    agi = df[agi_col].fillna(0).astype(float).clip(lower=0).to_numpy()
    status = df["filing_status"].to_numpy()
    is_joint_table = np.isin(status, list(_JOINT_TABLE_STATUSES))
    n_exemptions = (
        1
        + (status == "married_filing_jointly").astype(int)
        + df["num_dependents"].fillna(0).astype(int).to_numpy()
    )

    per_ex = np.where(
        is_joint_table,
        _per_exemption(agi, p.joint, p.income_threshold_factor),
        _per_exemption(agi, p.single, p.income_threshold_factor),
    )
    df[out_col] = per_ex * n_exemptions * p.amount_pct
    if "food_qualified_share" in df.columns:
        df[out_col] = df[out_col] * df["food_qualified_share"].fillna(1.0).to_numpy()
    return df


# Qualifying-relative gross income limit (IRC §152(d)(1)(B)) for 2024, the ACS dollar year of the population.
QUALIFYING_RELATIVE_LIMIT_2024 = 5_050
# PUMS RELSHIPP: householder, spouse and unmarried partner (opposite and same sex).
_HOUSEHOLDER_OR_PARTNER = frozenset({20, 21, 22, 23, 24})
# A qualifying child of the householder: child, adopted, stepchild, sibling, grandchild, foster child.
_CHILD_LIKE = frozenset({25, 26, 27, 28, 30, 35})
# A qualifying relative: those, plus parent, parent-in-law, child-in-law and other relatives.
_RELATIVE = _CHILD_LIKE | {29, 31, 32, 33}


def qualified_exemption_share(units: pd.DataFrame, persons: pd.DataFrame, *,
                              qualifying_relative_limit: float = QUALIFYING_RELATIVE_LIMIT_2024,
                              present_if_moved: float = 0.25) -> np.ndarray:
    """Each unit's share of its exemptions that §235-55.85 lets it claim, 0 to 1.

    * **0** when the primary filer could be claimed as someone else's dependent (§235-55.85(a)): not the
      householder or a partner, no dependents of its own, not filing jointly, and either a qualifying child
      of the householder (a child, sibling, grandchild or foster child under 19, or under 24 and in school) or
      a relative whose gross income (``PINCP`` less Social Security, SSI and public assistance, in ACS dollars)
      is under ``qualifying_relative_limit``. The support tests cannot be checked in the ACS and are assumed met.
    * Otherwise the share of the unit's members expected to have been in Hawaii more than nine months of the
      year (§235-55.85(c)): a member who lived in another state or abroad a year before the survey (``MIG`` 2,
      or 3 with ``MIGSP`` not Hawaii) counts ``present_if_moved`` (0.25: arrivals spread evenly over the year
      leave a quarter with more than nine months); everyone else counts 1.

    ``units`` needs ``primary_filer_id``, ``secondary_filer_id``, ``dependent_person_ids``, ``filing_status``
    and ``num_dependents``; ``persons`` needs ``person_id``, ``RELSHIPP``, ``AGEP``, ``SCH``, ``PINCP``,
    ``SSP``, ``SSIP``, ``PAP``, ``MIG``, ``MIGSP`` and, when present, ``ADJINC``.
    """
    p = persons.set_index("person_id")
    adj = p["ADJINC"].astype(float) / 1e6 if "ADJINC" in p.columns else 1.0
    gross = ((p["PINCP"].fillna(0) - p["SSP"].fillna(0) - p["SSIP"].fillna(0) - p["PAP"].fillna(0)) * adj).clip(lower=0)
    moved = (p["MIG"] == 2) | ((p["MIG"] == 3) & p["MIGSP"].notna() & (p["MIGSP"] != 15))
    present = pd.Series(np.where(moved, present_if_moved, 1.0), index=p.index)

    prim = p.reindex(units["primary_filer_id"])
    rel = prim["RELSHIPP"].to_numpy(dtype=float)
    age = prim["AGEP"].to_numpy(dtype=float)
    student = prim["SCH"].isin([2, 3]).to_numpy()
    joint = units["filing_status"].to_numpy() == "married_filing_jointly"
    no_dependents = units["num_dependents"].fillna(0).to_numpy() == 0
    qualifying_child = np.isin(rel, list(_CHILD_LIKE)) & ((age < 19) | ((age < 24) & student))
    qualifying_relative = np.isin(rel, list(_RELATIVE)) & (
        gross.reindex(units["primary_filer_id"]).to_numpy() < qualifying_relative_limit)
    dependent = ~np.isin(rel, list(_HOUSEHOLDER_OR_PARTNER)) & no_dependents & ~joint & (
        qualifying_child | qualifying_relative)

    members_present = present.reindex(units["primary_filer_id"]).fillna(1.0).to_numpy()
    members_present = members_present + np.where(
        joint, present.reindex(units["secondary_filer_id"]).fillna(1.0).to_numpy(), 0.0)
    members_present = members_present + np.array(
        [float(present.reindex(list(ids)).fillna(1.0).sum()) if len(ids) else 0.0
         for ids in units["dependent_person_ids"]])
    n_exemptions = 1 + joint + units["num_dependents"].fillna(0).to_numpy()
    share = np.clip(members_present / n_exemptions, 0.0, 1.0)
    return np.where(dependent, 0.0, share)
