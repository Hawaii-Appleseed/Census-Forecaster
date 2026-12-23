#!/usr/bin/env python3
"""What a raise does to real Hawaiʻi households: marginal effective tax rates and benefit cliffs, counted.

For every ACS household with an earner (2020-24 PUMS, TY2027), add gross pay to its highest earner in $500 steps to
$10,000, recompute taxes, credits and benefit formulas, and read off the marginal effective tax rate
(1 - change in net resources / change in pay) and the cliffs (steps at which net resources fall). Net resources are
the SPM resource sum (:func:`tax_modeler.poverty.spm.compute_spm_resources`). Everything assigned by rank, draw or
calibration on the baseline (who receives a benefit, who claims a credit, imputed expenses, itemized deductions) is
held fixed, and every change is measured against the same recomputation at a raise of zero. Method and gaps:
``BENEFIT_CLIFF_METHODOLOGY.md``. Not on the chain or the site.

    .venv/bin/python analyses/benefit_cliff_map.py            # writes reports/cliff_map/

Variants: ``as_received`` (the headline: the baseline's recipients), ``rules`` (every eligible household takes every
program up) and ``spread`` (a sensitivity: as received, but child care, WIC and LIHEAP recipients drawn at random
from the eligible instead of lowest income first).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "analyses"))

from forecast_hr1_snap_medicaid import (  # noqa: E402
    BENEFIT_YEAR,
    GEOGRAPHIES,
    PUMS_DIR,
    _other_resources,
    _population,
    _sdr_se,
    geo_frames,
)
from tax_modeler import current_law  # noqa: E402
from tax_modeler.benefits._fpl import hawaii_fpl  # noqa: E402
from tax_modeler.benefits.childcare import compute_childcare_for_units  # noqa: E402
from tax_modeler.benefits.housing import compute_housing_for_units  # noqa: E402
from tax_modeler.benefits.liheap import compute_liheap_for_units  # noqa: E402
from tax_modeler.benefits.medicaid_hi_quest import (  # noqa: E402
    compute_medicaid_for_units,
    hawaii_medicaid_parameters,
)
from tax_modeler.benefits.school_lunch import (  # noqa: E402
    compute_school_lunch_for_units,
    hawaii_school_lunch_parameters,
)
from tax_modeler.benefits.snap import (  # noqa: E402
    _compute_household_snap,
    _hash_uniform,
    qc_average_benefit_by_size,
)
from tax_modeler.benefits.wic import compute_wic_for_units  # noqa: E402
from tax_modeler.credits.eitc import calculate_eitc_for_tax_units  # noqa: E402
from tax_modeler.credits.hi_eitc import compute_hi_eitc_for_units  # noqa: E402
from tax_modeler.credits.hi_renters import renters_credit_for_frame  # noqa: E402
from tax_modeler.liability.federal import (  # noqa: E402
    FEDERAL_W2_WAGE_FACTOR,
    compute_federal_income_tax_for_units,
)
from tax_modeler.liability.hawaii import NO_ITEMIZING, calculate_hawaii_tax_for_units  # noqa: E402
from tax_modeler.poverty.spm import compute_spm_resources  # noqa: E402
from tax_modeler.projection.tax_unit_projector import _recalculate_ctc  # noqa: E402

TAX_YEAR = 2027
OUT_DIR = REPO / "reports" / "cliff_map"
RUN_DIR = REPO / "runs" / "cliff_map"              # household-level output, not committed
STEP = 500
GRID = tuple(range(0, 10_000 + STEP, STEP))
METR_WINDOWS = (1_000, 2_000, 5_000, 10_000)
METR_THRESHOLDS = (0.5, 0.8, 1.0)
DISTANCES = (1_000, 2_000, 5_000, 10_000)
CLIFF_TOLERANCE = 1.0                              # a fall of net resources smaller than this is rounding
VARIANTS = ("as_received", "rules", "spread")
LABELS = {"as_received": "As received (the baseline's recipients)", "rules": "Rules (full take-up among the eligible)",
          "spread": "Sensitivity: child care, WIC and LIHEAP recipients spread at random"}
TAKEUP_PROGRAMS = ("childcare", "wic", "liheap")
# Components of net resources, signed as they enter it. Money income and the imputed expenses are not listed:
# income rises with the raise and the expenses are held fixed.
COMPONENTS = ("eitc", "ctc_refundable", "hi_eitc", "hi_renters", "food_excise_credit", "snap", "school_lunch", "wic",
              "liheap", "childcare", "housing", "medicaid", "state_tax", "federal_tax", "payroll_tax")
# Taxes rise smoothly with pay; a cliff is put down to one of them only if no benefit or credit fell.
SMOOTH = ("state_tax", "federal_tax", "payroll_tax")
CTC_COLUMNS = ("ctc_total", "ctc_refundable", "ctc_nonrefundable")
# CV rule for a geography cell (the Census Bureau's ACS convention).
CV_CAUTION, CV_SUPPRESS, MIN_SAMPLE = 0.12, 0.40, 30
# Act 139 (SLH 2025): from school year 2026-27, school breakfast and lunch are free to public-school students with
# family income up to 300% of the federal poverty level. The package's module has the federal rule only (free to
# 130%, reduced price to 185%), so the law is applied here.
ACT139_FPL_RATIO = 3.0
# A cliff at least this deep, measured from the highest net resources reached so far.
DEEP_CLIFF = 500.0

log = logging.getLogger("cliff")


# --------------------------------------------------------------------------------------------------------------
# The baseline, built once
# --------------------------------------------------------------------------------------------------------------


def school_lunch(units: pd.DataFrame) -> pd.DataFrame:
    """``units`` with ``school_lunch_amount`` under Act 139: the module's free-meal value up to 300% of poverty."""
    from dataclasses import replace

    params = replace(hawaii_school_lunch_parameters(BENEFIT_YEAR), free_fpl_ratio=ACT139_FPL_RATIO,
                     reduced_fpl_ratio=ACT139_FPL_RATIO)
    return compute_school_lunch_for_units(units, tax_year=BENEFIT_YEAR, params=params)


def state_tax_before_credits(units: pd.DataFrame, itemized_excess: np.ndarray) -> np.ndarray:
    """Hawaiʻi tax before credits under current law (``income_tax.brackets``, Act 24 of 2026 included).

    The package's per-year table still holds the Act 46 rates for TY2027, so the schedule comes from the
    ``tax_law`` export. ``itemized_excess`` is what a unit deducts above the standard deduction.
    """
    x = calculate_hawaii_tax_for_units(units, tax_year=TAX_YEAR, deduction_params=NO_ITEMIZING)
    taxable = np.maximum(units["income"].to_numpy(float) - itemized_excess
                         - x["hi_standard_deduction"].to_numpy(float) - x["hi_personal_exemptions"].to_numpy(float), 0.0)
    status = units["filing_status"].astype(str).replace(
        {"married_filing_separately": "single", "qualifying_widow": "married_filing_jointly"}).to_numpy()
    tax = np.zeros(len(units))
    for name, schedule in current_law.value("income_tax.brackets", TAX_YEAR).items():
        floors = np.array([f for f, _ in schedule], dtype=float)
        rates = np.array([r for _, r in schedule], dtype=float) / 100.0
        ceilings = np.append(floors[1:], np.inf)
        mine = status == name
        tax[mine] = (np.clip(taxable[mine, None] - floors, 0.0, ceilings - floors) * rates).sum(axis=1)
    return tax


def current_law_state_tax(units: pd.DataFrame) -> pd.DataFrame:
    """A baseline frame with ``hi_tax_liability`` under current law, its deductions and credit unchanged."""
    std = calculate_hawaii_tax_for_units(units, tax_year=TAX_YEAR,
                                         deduction_params=NO_ITEMIZING)["hi_standard_deduction"].to_numpy(float)
    excess = np.maximum(units["hi_standard_deduction"].to_numpy(float) - std, 0.0)
    before = state_tax_before_credits(units, excess)
    return units.assign(hi_tax_before_credits=before,
                        hi_tax_liability=before - units["hi_low_income_credit"].to_numpy(float))


def build_population(pums_dir: Path):
    """The HR1 script's TY2027 population with every SPM resource, SNAP placed by ``calibrate_snap_receipt``.

    ``poverty_impact_report._load_units`` falls back to a synthetic fixture without a PUMS directory, so the files
    are checked here first.
    """
    from tax_modeler.programs import hr1_safety_net as hr1

    pums_dir = Path(pums_dir)
    for stem in ("psam_p15", "psam_h15"):
        if not any((pums_dir / f"{stem}.{ext}").exists() for ext in ("parquet", "csv")):
            raise FileNotFoundError(f"PUMS file {stem}.parquet/.csv not found in {pums_dir}")
    u, persons, households = _population(pums_dir)
    params = hr1.Hr1Parameters()
    base = hr1.acs_snap_baseline(
        u, households, persons, target_households=params.snap_households_2027,
        target_dollars=params.snap_annual_benefits_2027,
        fallback_benefit_by_size=qc_average_benefit_by_size(2027))
    return current_law_state_tax(school_lunch(_other_resources(base.units, persons))), persons, base


def prepare(units: pd.DataFrame, *, snap_dollar_scale: float) -> pd.DataFrame:
    """``units`` with everything that must not move when pay does, as ``frz_*`` columns.

    The input is a baseline frame: taxes, credits and benefits computed and take-up applied. Sets ``raise_unit``,
    the one tax unit per household that gets the raise (the one with the highest earnings; households with no
    earnings have none).
    """
    u = units.reset_index(drop=True).copy()
    u["hh_id"] = u["hh_id"].astype(str)

    earner = u[u["earned_income"] > 0].sort_values(["earned_income", "filer_id"], ascending=[False, True])
    u["raise_unit"] = u.index.isin(earner.drop_duplicates("hh_id").index)

    # Credits: the stored amount is the formula after take-up (and, for EITC, poverty scaling).
    eitc0 = calculate_eitc_for_tax_units(u, tax_year=TAX_YEAR, extrapolate=True)["eitc_amount"].to_numpy(float)
    u["frz_eitc_factor"] = np.where(eitc0 > 0, u["eitc_amount"].to_numpy(float) / np.where(eitc0 > 0, eitc0, 1), 0.0)
    ctc0 = _recalculate_ctc(u.drop(columns=list(CTC_COLUMNS), errors="ignore"), tax_year=TAX_YEAR,
                            extrapolate=True)["ctc_refundable"].to_numpy(float)
    # A unit with no refundable credit at baseline had no claim to truncate: it claims if a raise creates one.
    u["frz_actc_claim"] = np.where((ctc0 > 0) & (u["ctc_refundable"].to_numpy(float) <= 0), 0.0, 1.0)
    # The food/excise credit is poverty-scaled like EITC (scale_eitc_for_poverty): keep the same factor.
    hi = calculate_hawaii_tax_for_units(u, tax_year=TAX_YEAR, deduction_params=NO_ITEMIZING)
    food0 = hi["hi_low_income_credit"].to_numpy(float)
    u["frz_food_factor"] = np.where(food0 > 0, u["hi_low_income_credit"].to_numpy(float)
                                    / np.where(food0 > 0, food0, 1), 1.0)
    rent0 = renters_credit_for_frame(u, u["income"].to_numpy(float), takeup=1.0)
    u["frz_renters_factor"] = np.where(rent0 > 0, u["hi_renters_amount"].to_numpy(float)
                                       / np.where(rent0 > 0, rent0, 1), 0.0)

    # Hawaiʻi itemized deductions step by AGI tier: hold the amount over the standard deduction.
    std = hi["hi_standard_deduction"].to_numpy(float)
    u["frz_itemized_excess"] = np.maximum(u["hi_standard_deduction"].to_numpy(float) - std, 0.0)

    # Benefit take-up. ``spread`` keeps each program's weighted count but draws it at random from the eligible.
    weight = u["weight"].to_numpy(float)
    for name in TAKEUP_PROGRAMS:
        got = u[f"{name}_receives_imputed"].to_numpy(bool)
        fn = {"childcare": compute_childcare_for_units, "wic": compute_wic_for_units,
              "liheap": compute_liheap_for_units}[name]
        eligible = fn(u, tax_year=BENEFIT_YEAR)[f"{name}_amount"].to_numpy(float) > 0
        rate = min(1.0, float(weight[got].sum() / weight[eligible].sum())) if eligible.any() else 0.0
        u[f"frz_{name}"] = got
        u[f"frz_{name}_spread"] = eligible & (_hash_uniform(u["filer_id"].astype(str), f"cliff_{name}") < rate)

    u["frz_snap_recipient"] = u["snap_recipient_hh"].to_numpy(bool)
    u["frz_snap_scale"] = float(snap_dollar_scale)
    u["frz_housing_prob"] = u.groupby("hh_id")["housing_takeup_prob"].transform("max")
    return u


# --------------------------------------------------------------------------------------------------------------
# Net resources at a raise
# --------------------------------------------------------------------------------------------------------------


def bump(units: pd.DataFrame, delta: float) -> pd.DataFrame:
    """``units`` with ``delta`` of gross annual pay added to each household's ``raise_unit``.

    The federal columns count W-2 wages, ``FEDERAL_W2_WAGE_FACTOR`` of gross pay. ``total_cash_income`` holds an
    imputed employer payroll tax; only the pay itself is added.
    """
    u = units.copy()
    add = np.where(u["raise_unit"].to_numpy(bool), float(delta), 0.0)
    for col in ("income", "earned_income", "total_cash_income", "spm_money_income"):
        if col in u.columns:
            u[col] = u[col].to_numpy(float) + add
    for col in ("federal_agi", "federal_earned_income"):
        u[col] = u[col].to_numpy(float) + FEDERAL_W2_WAGE_FACTOR * add
    return u


def _snap_households(u: pd.DataFrame) -> pd.DataFrame:
    """Monthly SNAP formula by household, sizes and incomes as :func:`compute_snap_for_units` counts them."""
    from tax_modeler.benefits.snap import hawaii_snap_parameters

    params = hawaii_snap_parameters(2027)
    members = 1 + (u["filing_status"] == "married_filing_jointly").astype(int) + u["num_dependents"].fillna(0).astype(int)
    h = pd.DataFrame({"hh_id": u["hh_id"], "size": members, "income": u["income"].fillna(0),
                      "earned": u["earned_income"].fillna(0), "recipient": u["frz_snap_recipient"]}
                     ).groupby("hh_id", sort=True).agg(
        size=("size", "sum"), income=("income", "sum"), earned=("earned", "sum"), recipient=("recipient", "max"))
    h["formula"] = [_compute_household_snap(g / 12.0, e / 12.0, int(n), params)
                    for g, e, n in zip(h["income"], h["earned"], h["size"], strict=True)]
    return h


def net_resources(units: pd.DataFrame, delta: float, *, variants: tuple[str, ...] = VARIANTS
                  ) -> dict[str, pd.DataFrame]:
    """Net resources of every household at a raise of ``delta``, one frame per variant, indexed by ``hh_id``.

    ``units`` comes from :func:`prepare`. Columns: ``net`` (SPM resources without the housing subsidy),
    ``housing`` (the subsidy's value if the household has it), ``housing_prob`` and every component in
    ``COMPONENTS``. Only formulas are recomputed; recipients and fixed amounts are the ``frz_*`` columns.
    """
    u = bump(units, delta)
    u = calculate_eitc_for_tax_units(u, tax_year=TAX_YEAR, extrapolate=True)
    u = _recalculate_ctc(u.drop(columns=list(CTC_COLUMNS), errors="ignore"), tax_year=TAX_YEAR, extrapolate=True)
    true_tax = calculate_hawaii_tax_for_units(u, tax_year=TAX_YEAR, deduction_params=NO_ITEMIZING)
    food_formula = true_tax["hi_low_income_credit"].to_numpy(float)
    tax_before = state_tax_before_credits(u, u["frz_itemized_excess"].to_numpy(float))
    renters = renters_credit_for_frame(u, u["income"].to_numpy(float), takeup=1.0)

    formula = {
        "childcare": compute_childcare_for_units(u, tax_year=BENEFIT_YEAR)["childcare_amount"].to_numpy(float),
        "wic": compute_wic_for_units(u, tax_year=BENEFIT_YEAR)["wic_amount"].to_numpy(float),
        "liheap": compute_liheap_for_units(u, tax_year=BENEFIT_YEAR)["liheap_amount"].to_numpy(float),
    }
    lunch = school_lunch(u)["school_lunch_amount"].to_numpy(float)
    housing = compute_housing_for_units(u, tax_year=BENEFIT_YEAR)
    housing_value = housing["housing_subsidy_amount"].groupby(u["hh_id"]).sum()
    snap = _snap_households(u)

    eitc_formula = u["eitc_amount"].to_numpy(float)
    actc_formula = u["ctc_refundable"].to_numpy(float)
    # A reporting household that fails the gross test at baseline keeps its size-average benefit at any income
    # (decided on the baseline, so it needs the formula at a raise of zero).
    snap0 = _snap_households(units)["formula"] if delta else snap["formula"]
    fallback = qc_average_benefit_by_size(2027)
    # The module sizes that average by the household's PUMS persons, not by the members of its tax units.
    persons_in = u.groupby("hh_id")["hh_n_persons"].max().reindex(snap.index).fillna(snap["size"])
    held = np.array([fallback[int(min(n, 6))] for n in persons_in])

    out = {}
    for variant in variants:
        full = variant == "rules"
        v = u.copy()
        v["eitc_amount"] = eitc_formula * (1.0 if full else v["frz_eitc_factor"])
        v["ctc_refundable"] = actc_formula * (1.0 if full else v["frz_actc_claim"])
        v = compute_hi_eitc_for_units(v, tax_year=TAX_YEAR)
        v["hi_low_income_credit"] = food_formula * (1.0 if full else v["frz_food_factor"])
        v["hi_tax_liability"] = tax_before - v["hi_low_income_credit"]
        v["hi_renters_amount"] = renters * (1.0 if full else v["frz_renters_factor"])
        for name in TAKEUP_PROGRAMS:
            flag = None if full else v[f"frz_{name}" + ("_spread" if variant == "spread" else "")].to_numpy(bool)
            v[f"{name}_amount"] = formula[name] if full else np.where(flag, formula[name], 0.0)
        v["school_lunch_amount"] = lunch
        v = compute_federal_income_tax_for_units(v, tax_year=TAX_YEAR, extrapolate=True)

        if full:
            annual = snap["formula"] * 12.0
        else:
            monthly = np.where(snap0.to_numpy() > 0, snap["formula"], held)
            annual = pd.Series(np.where(snap["recipient"], monthly, 0.0), index=snap.index) * 12.0
            annual *= float(u["frz_snap_scale"].iloc[0])
        # Spread over the household's units evenly: only the household sum is used.
        v["snap_amount"] = v["hh_id"].map(annual / v["hh_id"].value_counts().reindex(annual.index))
        v["housing_subsidy_amount"] = 0.0
        v, _ = compute_spm_resources(v, tax_year=TAX_YEAR, extrapolate=True)

        cols = pd.DataFrame({
            "eitc": v["eitc_amount"], "ctc_refundable": v["ctc_refundable"], "hi_eitc": v["hi_eitc_amount"],
            "hi_renters": v["hi_renters_amount"], "food_excise_credit": v["hi_low_income_credit"],
            "snap": v["snap_amount"], "school_lunch": v["school_lunch_amount"], "wic": v["wic_amount"],
            "liheap": v["liheap_amount"], "childcare": v["childcare_amount"],
            "state_tax": -(v["hi_tax_liability"] + v["hi_low_income_credit"]),
            "federal_tax": -v["federal_tax_liability"], "payroll_tax": -v["earned_income"] * 0.0765,
            "net": v["spm_resources"],
        }).groupby(v["hh_id"]).sum()
        cols["medicaid"] = 0.0                  # not an SPM resource: only the labelled variant fills it
        cols["housing"] = housing_value
        cols["housing_prob"] = (1.0 if full else u.groupby("hh_id")["frz_housing_prob"].max())
        cols.loc[cols["housing"] <= 0, "housing_prob"] = 0.0
        out[variant] = cols
    return out


def recipient_sets(frame: pd.DataFrame) -> dict[str, set]:
    """Households with a positive amount of each benefit."""
    return {name: set(frame.index[frame[name] > 0]) for name in ("snap", "childcare", "wic", "liheap", "housing")}


def run_grid(units: pd.DataFrame, grid=GRID, *, variants: tuple[str, ...] = VARIANTS
             ) -> dict[str, list[pd.DataFrame]]:
    """:func:`net_resources` at every point of ``grid`` for households with an earner.

    Stops if anyone who did not receive a benefit at a raise of zero receives it at a larger one.
    """
    keep = units.groupby("hh_id")["raise_unit"].transform("any")
    u = units[keep].reset_index(drop=True)
    out: dict[str, list[pd.DataFrame]] = {v: [] for v in variants}
    for delta in grid:
        t = time.perf_counter()
        res = net_resources(u, delta, variants=variants)
        for v, frame in res.items():
            if out[v]:
                first = recipient_sets(out[v][0])
                for name, who in recipient_sets(frame).items():
                    if not who <= first[name]:
                        raise AssertionError(f"{v}: {len(who - first[name])} households gain {name} at +${delta:,}")
            out[v].append(frame)
        log.info("raise $%s done (%.1fs)", f"{delta:,}", time.perf_counter() - t)
    return out


def check_reproduces_baseline(units: pd.DataFrame, zero: pd.DataFrame) -> float:
    """The largest household difference between the recomputation at a raise of zero (as received, housing at its
    expected value) and the calibrated baseline's SPM resources, in dollars."""
    base, _ = compute_spm_resources(units, tax_year=TAX_YEAR, extrapolate=True)
    base = base["spm_resources"].groupby(base["hh_id"]).sum().reindex(zero.index)
    return float((zero["net"] + zero["housing_prob"] * zero["housing"] - base).abs().max())


# --------------------------------------------------------------------------------------------------------------
# Per-household results
# --------------------------------------------------------------------------------------------------------------


def household_results(frames: list[pd.DataFrame], grid=GRID) -> pd.DataFrame:
    """METR and the nearest cliff for each household and housing state.

    A household eligible for a housing subsidy that it has with probability p becomes two rows, with
    (``state_weight`` p) and without (1 - p) it. ``distance`` is the raise at which net resources first fall below
    the step before; ``depth`` the fall from that step to the lowest point before they recover (or the end of the
    grid); ``recovery`` the raise at which they are back (NaN if not within the grid).
    """
    ids = frames[0].index
    net = np.stack([f.loc[ids, "net"].to_numpy(float) for f in frames])                  # grid x households
    housing = np.stack([f.loc[ids, "housing"].to_numpy(float) for f in frames])
    comps = {c: np.stack([f.loc[ids, c].to_numpy(float) for f in frames]) for c in COMPONENTS}
    prob = frames[0].loc[ids, "housing_prob"].to_numpy(float)

    states = []
    for has in (0, 1):
        share = prob if has else 1.0 - prob
        idx = np.flatnonzero(share > 0)
        r = net[:, idx] + (housing[:, idx] if has else 0.0)
        k_comps = {c: (comps[c][:, idx] if c != "housing" else (housing[:, idx] if has else np.zeros_like(r)))
                   for c in COMPONENTS}
        states.append(_state_results(ids[idx], share[idx], r, k_comps, grid).assign(has_housing=bool(has)))
    return pd.concat(states, ignore_index=True)


def _state_results(ids, share, r: np.ndarray, comps: dict[str, np.ndarray], grid) -> pd.DataFrame:
    g = np.asarray(grid)
    n = r.shape[1]
    out = {"hh_id": np.asarray(ids), "state_weight": share}
    for w in METR_WINDOWS:
        if w in grid:
            out[f"metr_{w}"] = 1.0 - (r[list(grid).index(w)] - r[0]) / w
    falls = np.diff(r, axis=0) < -CLIFF_TOLERANCE                 # steps x households
    has = falls.any(axis=0)
    first = np.where(has, falls.argmax(axis=0) + 1, 0)            # grid index of the first point after a fall
    distance, depth, recovery = (np.full(n, np.nan) for _ in range(3))
    driver, drivers = np.full(n, "", dtype=object), np.full(n, "", dtype=object)
    for i in np.flatnonzero(has):
        k = int(first[i])
        pre = r[k - 1, i]
        back = np.flatnonzero(r[k:, i] >= pre - CLIFF_TOLERANCE)
        end = k + int(back[0]) if len(back) else len(g)
        trough = k + int(np.argmin(r[k:end, i]))
        distance[i], depth[i] = g[k], pre - r[trough, i]
        if len(back):
            recovery[i] = g[end]
        change = {c: comps[c][trough, i] - comps[c][k - 1, i] for c in COMPONENTS}
        fell = {c: d for c, d in change.items() if c not in SMOOTH and d < -CLIFF_TOLERANCE}
        fell = fell or {c: d for c, d in change.items() if d < -CLIFF_TOLERANCE}
        ordered = sorted(fell, key=fell.get)
        driver[i], drivers[i] = ordered[0], "+".join(sorted(ordered))
    deep = np.maximum.accumulate(r, axis=0) - r >= DEEP_CLIFF
    out.update(distance=distance, depth=depth, recovery=recovery, driver=driver, drivers=drivers,
               distance_deep=np.where(deep.any(axis=0), g[deep.argmax(axis=0)], np.nan))
    return pd.DataFrame(out)


def medicaid_results(units: pd.DataFrame, grid=GRID) -> pd.DataFrame:
    """For each household: members of the raised tax unit eligible for Med-QUEST at each raise, and their value.

    Eligibility only, by :func:`compute_medicaid_for_units` at tax-unit grain (MAGI households follow tax filing).
    Columns ``eligible_<delta>`` (persons) and ``value_<delta>`` (the module's annual dollars).
    """
    from dataclasses import replace

    p = hawaii_medicaid_parameters()
    counting = replace(p, pmpm_adult_annual=1.0, pmpm_child_annual=1.0, pmpm_aged_disabled_annual=1.0)
    keep = units["raise_unit"].to_numpy(bool)
    cols = {}
    for delta in grid:
        u = bump(units[keep], delta)
        cols[f"eligible_{delta}"] = compute_medicaid_for_units(
            u, tax_year=BENEFIT_YEAR, params=counting)["medicaid_amount"].to_numpy(float)
        cols[f"value_{delta}"] = compute_medicaid_for_units(
            u, tax_year=BENEFIT_YEAR, params=p)["medicaid_amount"].to_numpy(float)
    return pd.DataFrame(cols, index=pd.Index(units.loc[keep, "hh_id"], name="hh_id"))


def with_medicaid_value(frames: list[pd.DataFrame], medicaid: pd.DataFrame, grid=GRID) -> list[pd.DataFrame]:
    """``frames`` with the raised unit's Med-QUEST value added to net resources (the labelled variant only)."""
    out = []
    for delta, f in zip(grid, frames, strict=True):
        value = medicaid[f"value_{delta}"].reindex(f.index).fillna(0.0)
        out.append(f.assign(net=f["net"] + value, medicaid=value))
    return out


# --------------------------------------------------------------------------------------------------------------
# Who the households are
# --------------------------------------------------------------------------------------------------------------


def household_traits(units: pd.DataFrame, persons: pd.DataFrame) -> pd.DataFrame:
    """One row per household: type, FPL band, PUMA, weights (full and 80 replicates)."""
    p = persons.assign(SERIALNO=persons["SERIALNO"].astype(str))
    g = p.groupby("SERIALNO")
    n_persons = g.size()
    kids = (p["AGEP"] < 18).groupby(p["SERIALNO"]).sum()
    partnered = p["RELSHIPP"].isin((21, 22, 23, 24)).groupby(p["SERIALNO"]).any()
    head_age = p[p["RELSHIPP"] == 20].groupby("SERIALNO")["AGEP"].max()

    ids = pd.Index(units["hh_id"].unique(), name="hh_id")
    t = pd.DataFrame(index=ids)
    k = kids.reindex(ids).fillna(0).to_numpy()
    t["persons"] = n_persons.reindex(ids).fillna(1).to_numpy()
    t["household_type"] = np.select(
        [head_age.reindex(ids).to_numpy() >= 65, k == 0, partnered.reindex(ids).fillna(False).to_numpy(bool)],
        ["kupuna-headed", "no children", "couple with children"], default="single parent")
    income = units.groupby("hh_id")["income"].sum().reindex(ids).to_numpy()
    fpl = np.array([hawaii_fpl(BENEFIT_YEAR, household_size=int(n)) for n in t["persons"]])
    t["fpl_ratio"] = income / fpl
    t["fpl_band"] = np.select([t["fpl_ratio"] < x for x in (1, 1.5, 2, 2.5, 3, 4)],
                              ["under 100%", "100-150%", "150-200%", "200-250%", "250-300%", "300-400%"], "400% and up")
    first = units.drop_duplicates("hh_id").set_index("hh_id")
    t["PUMA"] = first["PUMA"].reindex(ids)
    weights = ["WGTP"] + [f"WGTP{i}" for i in range(1, 81)]
    missing = [c for c in weights if c not in p.columns]
    if missing:
        raise KeyError(f"persons frame has no household replicate weights ({missing[:3]} ...)")
    t = t.join(p.drop_duplicates("SERIALNO").set_index("SERIALNO")[weights])
    return t


# --------------------------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------------------------


class Weights:
    """Household-state weights, full sample and 80 replicates, as an (81, rows) matrix."""

    def __init__(self, results: pd.DataFrame, traits: pd.DataFrame):
        cols = ["WGTP"] + [f"WGTP{i}" for i in range(1, 81)]
        w = traits.loc[results["hh_id"], cols].to_numpy(float).T
        self.w = w * results["state_weight"].to_numpy(float)

    def estimate(self, hit: np.ndarray, within: np.ndarray | None = None) -> dict[str, float]:
        """Households with ``hit`` and their share of ``within`` (default all rows), with SDR standard errors."""
        within = np.ones(len(hit), dtype=bool) if within is None else within
        count = self.w @ (hit & within).astype(float)
        total = self.w @ within.astype(float)
        share = np.divide(count, total, out=np.zeros_like(count), where=total > 0)
        return {"households": count[0], "households_se": float(_sdr_se(count[0], count[1:])),
                "share": share[0], "share_se": float(_sdr_se(share[0], share[1:])),
                "base_households": total[0], "sample_households": int((hit & within).sum())}


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    ok = ~np.isnan(x) & (w > 0)
    if not ok.any():
        return float("nan")
    order = np.argsort(x[ok])
    cum = np.cumsum(w[ok][order])
    return float(x[ok][order][np.searchsorted(cum, cum[-1] / 2)])


def reliability(est: float, se: float, sample: int) -> str:
    """"", "use with caution" or "unreliable", by the coefficient of variation and the sample behind the cell."""
    cv = se / est if est > 0 else np.inf
    if cv > CV_SUPPRESS or sample < MIN_SAMPLE:
        return "unreliable"
    return "use with caution" if cv > CV_CAUTION else ""


def measures(results: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for window in (2_000, 5_000):
        for t in METR_THRESHOLDS:
            out[f"metr_{int(t * 100)}plus_next_{window}"] = results[f"metr_{window}"].to_numpy() >= t - 1e-9
    return {**out, **measures_cliff(results)}


def tables(variant: str, results: pd.DataFrame, traits: pd.DataFrame) -> dict[str, pd.DataFrame]:
    w = Weights(results, traits)
    m = measures(results)
    info = traits.loc[results["hh_id"]]
    depth = results["depth"].to_numpy(float)

    state = []
    for name, hit in m.items():
        row = {"variant": variant, "measure": name, **w.estimate(hit)}
        if name.startswith("cliff"):
            row["median_depth_usd"] = weighted_median(np.where(hit, depth, np.nan), w.w[0])
        state.append(row)
    for window in METR_WINDOWS:
        state.append({"variant": variant, "measure": f"median_metr_next_{window}",
                      "value": weighted_median(results[f"metr_{window}"].to_numpy(), w.w[0])})

    groups = []
    for dim in ("household_type", "fpl_band"):
        col = info[dim].to_numpy()
        for group in pd.unique(col):
            within = col == group
            for name, hit in m.items():
                est = w.estimate(hit, within)
                row = {"variant": variant, "dimension": dim, "group": group, "measure": name, **est,
                       "flag": reliability(est["households"], est["households_se"], est["sample_households"])}
                if name.startswith("cliff"):
                    row["median_depth_usd"] = weighted_median(np.where(hit & within, depth, np.nan), w.w[0])
                groups.append(row)

    drivers = []
    near = results["distance"].notna().to_numpy()
    for kind in ("driver", "drivers"):
        col = results[kind].to_numpy()
        for name in pd.unique(col[near]):
            mine = near & (col == name)
            for d in DISTANCES:
                hit = mine & (results["distance"].to_numpy() <= d)
                est = w.estimate(hit, near & (results["distance"].to_numpy() <= d))
                rec = results["recovery"].to_numpy(float)
                drivers.append({
                    "variant": variant, "attribution": "largest" if kind == "driver" else "combination",
                    "program": name, "within_usd": d, **est,
                    "median_depth_usd": weighted_median(np.where(hit, depth, np.nan), w.w[0]),
                    "median_recovery_raise_usd": weighted_median(np.where(hit, rec, np.nan), w.w[0]),
                    "share_recovered_in_grid": float((w.w[0][hit & ~np.isnan(rec)].sum()) / w.w[0][hit].sum())
                    if w.w[0][hit].sum() > 0 else np.nan})
    return {"statewide": pd.DataFrame(state), "groups": pd.DataFrame(groups), "drivers": pd.DataFrame(drivers)}


GEO_MEASURES = ("metr_50plus_next_2000", "metr_80plus_next_2000", "metr_100plus_next_2000", "metr_50plus_next_5000",
                "cliff_within_2000", "cliff_within_5000", "cliff_within_10000")


def geography(variant: str, results: pd.DataFrame, traits: pd.DataFrame) -> pd.DataFrame:
    """County and district shares and counts, apportioned from PUMAs by :func:`geo_frames`."""
    from tax_modeler.analysis.puma_crosswalk import normalize_puma

    w = Weights(results, traits).w
    puma = normalize_puma(traits.loc[results["hh_id"], "PUMA"].to_numpy()).to_numpy()
    m = measures(results)
    cols = {f"total_{r}": w[r] for r in range(81)}
    for name in GEO_MEASURES:
        cols.update({f"{name}_{r}": w[r] * m[name] for r in range(81)})
        cols[f"sample_{name}"] = m[name].astype(float)
    frames = geo_frames(puma, cols)
    codes = np.array(sorted(pd.unique(puma[~pd.isna(puma)])))
    rows = []
    for level, kind in GEOGRAPHIES:
        g = frames[level]
        total = g[[f"total_{r}" for r in range(81)]].to_numpy().T
        for name in GEO_MEASURES:
            count = g[[f"{name}_{r}" for r in range(81)]].to_numpy().T
            share = count / total
            sample = _sample_in_area(level, puma, m[name], codes).reindex(g.index).to_numpy()
            for i, area in enumerate(g.index):
                est, se = share[0, i], float(_sdr_se(share[0, i], share[1:, i]))
                cse = float(_sdr_se(count[0, i], count[1:, i]))
                flag = reliability(est, se, int(sample[i]))
                flag = "suppressed" if flag == "unreliable" else flag
                hide = flag == "suppressed"
                rows.append({
                    "variant": variant, "geography_type": kind, "geography": area, "measure": name,
                    "share": np.nan if hide else est, "share_se": np.nan if hide else se,
                    "households": np.nan if hide else count[0, i], "households_se": np.nan if hide else cse,
                    "base_households": total[0, i], "sample_households": int(sample[i]), "flag": flag,
                    "note": "ACS identifies nothing below the PUMA: areas inside one PUMA share a rate. "
                            "SE is sampling error only."})
    return pd.DataFrame(rows)


def _sample_in_area(level: str, puma: np.ndarray, hit: np.ndarray, codes: np.ndarray) -> pd.Series:
    """Unweighted sample households behind a cell: those with ``hit`` in any PUMA that touches the area."""
    from tax_modeler.analysis.puma_crosswalk import apportionment_matrix

    a = apportionment_matrix(level).loc[codes]
    n = np.array([(hit & (puma == c)).sum() for c in codes])
    return pd.Series(n @ (a.to_numpy() > 0), index=a.columns)


def medicaid_tables(units: pd.DataFrame, medicaid: pd.DataFrame, traits: pd.DataFrame) -> pd.DataFrame:
    """Households and persons with a member who loses Med-QUEST eligibility within each distance."""
    hh = medicaid.index
    cols = ["WGTP"] + [f"WGTP{i}" for i in range(1, 81)]
    w = traits.loc[hh, cols].to_numpy(float).T
    lost = {d: (medicaid["eligible_0"] - medicaid[f"eligible_{d}"]).to_numpy(float) for d in DISTANCES}
    rows = []
    for d, n in lost.items():
        for unit, x in (("households", (n > 0).astype(float)), ("persons", np.maximum(n, 0.0))):
            count = w @ x
            rows.append({"variant": "eligibility only", "within_usd": d, "unit": unit, "count": count[0],
                         "se": float(_sdr_se(count[0], count[1:])), "sample_households": int((n > 0).sum()),
                         "note": "Eligibility by the module's FPL caps, not enrollment."})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------------


def _fmt_pct(x: float) -> str:
    return f"{x:.1%}"


def step_section(steps: pd.DataFrame) -> list[str]:
    """The summary's table of cliff counts by step size."""
    shown = [f"{kind}_within_{d}" for kind in ("cliff", "deep_cliff") for d in (2_000, 10_000)]
    by = steps.set_index(["variant", "measure", "step_usd"])["households"]
    sizes = sorted(steps["step_usd"].unique())
    lines = ["", "## How much the step size matters", "",
             "A fall smaller than one step's after-tax raise does not show as a cliff, so the count of cliffs depends "
             "on the step. Deep cliffs depend on it less.", "",
             "| Variant | Measure | " + " | ".join(f"${x:,} steps" for x in sizes) + " |",
             "|---|---|" + "---:|" * len(sizes)]
    for variant in ("as_received", "rules"):
        for name in shown:
            lines.append(f"| {variant} | {name.replace('_', ' ')} | "
                         + " | ".join(f"{by[(variant, name, x)]:,.0f}" for x in sizes) + " |")
    return lines


def summary_md(t: dict[str, pd.DataFrame], checks: pd.DataFrame, medicaid: pd.DataFrame) -> str:
    s = t["statewide"].set_index(["variant", "measure"])
    lines = ["# Hawaiʻi benefit cliff map", "",
             f"Households with an earner, ACS 2020-24 population at TY{TAX_YEAR}. A raise is gross annual pay added to "
             f"the highest earner, in ${STEP} steps to $10,000. Standard errors are ACS sampling error only. "
             "Method and gaps: `BENEFIT_CLIFF_METHODOLOGY.md`. Written by `analyses/benefit_cliff_map.py`.", "",
             f"A cliff is a ${STEP} step at which net resources fall. A deep cliff is a fall of ${DEEP_CLIFF:,.0f} or "
             "more from the highest point reached.", ""]
    for variant in (*VARIANTS, "medicaid_valued"):
        label = LABELS.get(variant, "As received, plus Med-QUEST valued at the module's dollars for everyone eligible "
                                    "(labelled variant, not the headline)")
        lines += [f"## {label}", "", "| Measure | Households (SE) | Share (SE) | Median cliff depth |",
                  "|---|---:|---:|---:|"]
        for name in measures_names():
            r = s.loc[(variant, name)]
            depth = f"${r.median_depth_usd:,.0f}" if name.startswith("cliff") else ""
            lines.append(f"| {name.replace('_', ' ')} | {r.households:,.0f} ({r.households_se:,.0f}) | "
                         f"{_fmt_pct(r.share)} ({r.share_se * 100:.2f} pts) | {depth} |")
        lines += ["", "Median METR: " + ", ".join(
            f"next ${w:,} {_fmt_pct(s.loc[(variant, f'median_metr_next_{w}'), 'value'])}" for w in METR_WINDOWS) + ".", ""]
    d = t["drivers"]
    d = d[(d["attribution"] == "largest") & (d["within_usd"] == 5_000)]
    lines += ["## What drives the nearest cliff (within $5,000)", "",
              "| Variant | Program | Households (SE) | Share of cliffs | Median depth | Median raise to recover |",
              "|---|---|---:|---:|---:|---:|"]
    for _, r in d.sort_values(["variant", "households"], ascending=[True, False]).iterrows():
        rec = "" if np.isnan(r.median_recovery_raise_usd) else f"${r.median_recovery_raise_usd:,.0f}"
        lines.append(f"| {r.variant} | {r.program} | {r.households:,.0f} ({r.households_se:,.0f}) | "
                     f"{_fmt_pct(r.share)} | ${r.median_depth_usd:,.0f} | {rec} |")
    lines += ["", "## Med-QUEST eligibility lost (not in the figures above except the labelled variant)", "",
              "| Raise | Households (SE) | Persons (SE) |", "|---|---:|---:|"]
    for within, g in medicaid.groupby("within_usd"):
        g = g.set_index("unit")
        lines.append(f"| ${within:,} | {g.loc['households', 'count']:,.0f} ({g.loc['households', 'se']:,.0f}) | "
                     f"{g.loc['persons', 'count']:,.0f} ({g.loc['persons', 'se']:,.0f}) |")
    lines += step_section(t["step_sensitivity"])
    lines += ["", "## Checks", "", "| Check | Value |", "|---|---:|"]
    lines += [f"| {r.check} | {r.value:,.3f} |" for r in checks.itertuples()]
    return "\n".join(lines) + "\n"


def measures_names() -> list[str]:
    return ([f"metr_{int(t * 100)}plus_next_{w}" for w in (2_000, 5_000) for t in METR_THRESHOLDS]
            + [f"cliff_within_{d}" for d in DISTANCES] + [f"deep_cliff_within_{d}" for d in DISTANCES])


def measures_cliff(results: pd.DataFrame) -> dict[str, np.ndarray]:
    """Which rows have a cliff, and a deep one, within each distance."""
    return {f"{kind}_within_{d}": results[col].to_numpy() <= d
            for kind, col in (("cliff", "distance"), ("deep_cliff", "distance_deep")) for d in DISTANCES}


def step_sensitivity(units: pd.DataFrame, traits: pd.DataFrame, steps=(100, 500, 1_000)) -> pd.DataFrame:
    """The cliff counts with other step sizes: a fall smaller than a step's after-tax raise is invisible to it."""
    rows = []
    for size in steps:
        grid = tuple(range(0, GRID[-1] + size, size))
        frames = run_grid(units, grid, variants=("as_received", "rules"))
        for variant, f in frames.items():
            results = household_results(f, grid)
            w = Weights(results, traits)
            for name, hit in measures_cliff(results).items():
                rows.append({"step_usd": size, "variant": variant, "measure": name, **w.estimate(hit)})
    return pd.DataFrame(rows)


def checks_table(units, base, traits, zero, gap: float) -> pd.DataFrame:
    """Counts a reader needs to judge the figures."""
    w = traits["WGTP"]
    earner = units.groupby("hh_id")["raise_unit"].any()
    snap = base.households.assign(hh_id=lambda d: d["hh_id"].astype(str)).set_index("hh_id")
    ssp = units[[c for c in ("primary_ssp", "secondary_ssp") if c in units.columns]].sum(axis=1)
    with_ss = ssp.groupby(units["hh_id"]).sum() > 0
    rows = {
        "households (sample)": len(traits),
        "households, weighted": w.sum(),
        "households with an earner, weighted": w[earner.reindex(w.index).to_numpy(bool)].sum(),
        "households with no earner (out of scope), weighted": w[~earner.reindex(w.index).to_numpy(bool)].sum(),
        "largest household gap between raise-0 recomputation and baseline, $": gap,
        "SNAP dollar scale applied to the formula": base.dollar_scale,
        "SNAP recipient households, weighted": float(snap.loc[snap["recipient"], "weight"].sum()),
        "SNAP reporters failing the gross test (benefit held flat), weighted": base.reported_ineligible,
        "earner households with Social Security (tax on it not raised), weighted":
            w[(earner & with_ss).reindex(w.index).to_numpy(bool)].sum(),
    }
    ids = zero["as_received"].index
    for v in VARIANTS:
        f = zero[v]
        for name in ("snap", "childcare", "wic", "liheap"):
            rows[f"{v}: earner households receiving {name}, weighted"] = w.reindex(f.index)[f[name] > 0].sum()
        rows[f"{v}: earner households receiving housing, weighted expected"] = float(
            (w.reindex(f.index) * f["housing_prob"]).sum())
    # Where the lowest-income-first recipients sit: how many are near the income limit at all.
    ratio = traits["fpl_ratio"].reindex(ids)
    for name in TAKEUP_PROGRAMS:
        who = zero["as_received"][name] > 0
        rows[f"as_received: median household income of {name} recipients, share of FPL"] = weighted_median(
            ratio[who].to_numpy(), w.reindex(ids)[who].to_numpy())
        rows[f"rules: median household income of {name} eligibles, share of FPL"] = weighted_median(
            ratio[zero["rules"][name] > 0].to_numpy(), w.reindex(ids)[zero["rules"][name] > 0].to_numpy())
    return pd.DataFrame({"check": list(rows), "value": [float(x) for x in rows.values()]})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pums-data-dir", type=Path, default=PUMS_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)
    t0 = time.perf_counter()

    units, persons, base = build_population(args.pums_data_dir)
    log.info("population built (%.0fs)", time.perf_counter() - t0)
    units = prepare(units, snap_dollar_scale=base.dollar_scale)
    units = units[units["hh_id"].isin(set(persons.loc[persons["WGTP"] > 0, "SERIALNO"].astype(str)))]
    units = units.reset_index(drop=True)
    traits = household_traits(units, persons)

    frames = run_grid(units)
    zero = {v: f[0] for v, f in frames.items()}
    earners = units[units.groupby("hh_id")["raise_unit"].transform("any")]
    gap = check_reproduces_baseline(earners, zero["as_received"])
    if gap > 1.0:
        raise AssertionError(f"the recomputation at a raise of zero differs from the baseline by ${gap:,.2f}")
    log.info("raise-0 gap to baseline $%.6f", gap)

    medicaid = medicaid_results(earners)
    frames["medicaid_valued"] = with_medicaid_value(frames["as_received"], medicaid)

    args.out.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[pd.DataFrame]] = {"statewide": [], "groups": [], "drivers": [], "geography": []}
    for variant, f in frames.items():
        results = household_results(f)
        results.to_csv(RUN_DIR / f"households_{variant}.csv", index=False, float_format="%.6g")
        for name, table in tables(variant, results, traits).items():
            out[name].append(table)
        if variant in VARIANTS:
            out["geography"].append(geography(variant, results, traits))
        log.info("%s tabulated (%.0fs)", variant, time.perf_counter() - t0)
    t = {k: pd.concat(v, ignore_index=True) for k, v in out.items()}
    t["medicaid"] = medicaid_tables(earners, medicaid, traits)
    t["checks"] = checks_table(units, base, traits, zero, gap)
    # The valued variant's one artifact: the module moves a 65+ adult from the aged figure to the adult one above
    # 100% of poverty, which lowers the value with no one losing eligibility.
    last = GRID[-1]
    switched = ((medicaid[f"value_{last}"] < medicaid["value_0"])
                & (medicaid[f"eligible_{last}"] >= medicaid["eligible_0"]))
    t["checks"].loc[len(t["checks"])] = [
        "Med-QUEST value falls within $10,000 with no one losing eligibility (65+ category switch), weighted",
        float(traits.loc[medicaid.index[switched], "WGTP"].sum())]
    t["step_sensitivity"] = step_sensitivity(earners, traits)
    log.info("step sizes tabulated (%.0fs)", time.perf_counter() - t0)
    for name, table in t.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.6g")
    (args.out / "summary.md").write_text(summary_md(t, t["checks"], t["medicaid"]))
    log.info("done (%.0fs)", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
