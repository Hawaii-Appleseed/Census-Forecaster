"""The Rust kernel for ``TaxCalculator.unit_liabilities`` (``packages/units_rs``, ``rust/taxcalc.rs``, which
wraps the pure arithmetic in ``rust/taxcalc_core.rs``).

``CF_TAX_ENGINE=python|rust`` picks who runs the per-unit tax (default ``rust``). Both return the same
arrays bit for bit (the sign of a zero aside, which numpy itself does not fix across CPUs); the Python kernel is the
reference and the oracle (``tests/tax_modeler/test_rust_taxcalc.py``). If the ``units_rs`` extension is missing or was
built from other sources than the checkout's (:mod:`tax_modeler.rust_ext`), Python runs, and the log says so once.

The boundary is numeric arrays and a resolved system:

* :func:`extract` reads the frame's columns **once** into a :class:`UnitArrays` (income, status codes, dependents and
  exemptions with their NaN masks, itemized deduction, capital-gains share, the care credit's children and earnings,
  the renters credit's exemptions). Nothing in it depends on a system, so one extraction serves every system scored on
  the frame; ``TaxCalculator.unit_liabilities(..., arrays=...)`` takes it.
* :func:`system_dict` resolves a ``TaxSystemConfig`` for the frame's filing statuses: each status's bracket schedule
  (the calculator's own cached ``floors, rates, cum``, so the cumulative sums are Python's), standard deduction and
  food/excise table, and the care and renters parameters. The Rust side holds no statute constants of its own beyond
  the ones the Python code spells inline.
  ``simulator.systems.system_to_json`` is not reused: it feeds the browser kernel, raises for the stacked
  capital-gains shortcut, credit scenarios and surcharges, and carries rates in percent.

The same extraction serves the behavioural response (``scenarios.behavioral_response``, ``rust/response_core.rs``):
``score_with_response`` reads the frame once, scores both systems and responds on it, and :func:`responded` derives the
responded population's arrays from the same extraction (only ``income`` and ``synthetic_cg_share`` differ), so the
re-score after the response and the sampling-error sums (``uncertainty.revenue.act24_delta_sdr``) read no frame again.

Rows with a non-finite income or tax are the ones Python hands to its scalar credit method; Rust returns their indices
and :func:`unit_liabilities` runs that same method on them. Rows whose exemptions or dependents are NaN get no credits,
as in Python.
"""
from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tax_modeler import rust_ext

logger = logging.getLogger(__name__)

ENGINE_ENV = "CF_TAX_ENGINE"  # (spelled out here and nowhere else: the one place that reads it)
ENGINES = ("python", "rust")

_warned: set[str] = set()


def _warn_once(msg: str, *, warn: bool = True) -> None:
    if msg not in _warned:
        _warned.add(msg)
        logger.log(logging.WARNING if warn else logging.INFO, msg)


def requested_engine() -> str:
    """The engine ``CF_TAX_ENGINE`` names (``rust`` when unset); anything else is an error."""
    value = os.environ.get("CF_TAX_ENGINE", "").strip().lower() or "rust"
    if value not in ENGINES:
        raise ValueError(f"{ENGINE_ENV} must be one of {ENGINES}, got {value!r}")
    return value


def extension():
    """The compiled ``units_rs`` module if it has the tax kernel, else None."""
    try:
        import units_rs
    except ImportError:
        return None
    return units_rs if hasattr(units_rs, "unit_liabilities") else None


def response_extension():
    """The compiled ``units_rs`` module if it has the behavioural-response kernel, else None."""
    ext = extension()
    return ext if ext is not None and hasattr(ext, "apply_response") else None


def resolve_engine() -> str:
    """The engine that will run: the requested one, or ``python`` when the extension is missing or was built from other
    sources. That is said once: as a warning if ``rust`` was asked for by name or the build is out of date."""
    engine = requested_engine()
    if engine == "rust":
        ext = extension()
        why = rust_ext.problem(ext)
        if why is not None:
            named = bool(os.environ.get("CF_TAX_ENGINE", "").strip())
            _warn_once(f"{ENGINE_ENV}=rust: {why}; using the python engine", warn=named or ext is not None)
            return "python"
    return engine


@dataclass(frozen=True)
class UnitArrays:
    """A tax-unit frame's columns as ``unit_liabilities`` reads them. Built by :func:`extract`; reusable across
    systems as long as the frame's columns are unchanged."""

    frame: pd.DataFrame          # only for the scalar fallback rows
    incomes: np.ndarray
    statuses: np.ndarray         # object array of filing-status strings
    status_names: tuple[str, ...]  # distinct statuses, sorted (``groups_by_value`` order)
    status_codes: np.ndarray     # int64 index into status_names
    deps: np.ndarray             # int64 (NaN counted as 0)
    nan_dep: np.ndarray
    nan_exemp: np.ndarray
    num_exemptions: np.ndarray   # NaN counted as 1
    itemized: np.ndarray | None
    cg_share: np.ndarray
    care_children: np.ndarray | None
    care_earned: np.ndarray | None
    renter_ex: np.ndarray


def extract(tax_units: pd.DataFrame, *, filing_status_col: str = "filing_status", income_col: str = "income",
            num_exemptions_col: str = "num_exemptions", num_dependents_col: str = "num_dependents",
            ) -> UnitArrays | None:
    """The frame's columns for the kernel, by the same reads and conversions the Python kernel makes (so the same
    errors, too). ``None`` when the filing statuses are not all strings: Python then runs the frame."""
    from tax_modeler.config.tax_system_config import care_credit_inputs, itemized_deductions
    from tax_modeler.credits.hi_renters import renter_exemptions_for_frame
    from tax_modeler.liability.hawaii import statutory_exemption_counts

    n = len(tax_units)
    incomes = tax_units[income_col].to_numpy(dtype=float)
    statuses = tax_units[filing_status_col].to_numpy()

    if num_dependents_col in tax_units.columns:
        raw_dep = tax_units[num_dependents_col].to_numpy(dtype=float)
    else:
        raw_dep = np.zeros(n, dtype=float)
    nan_dep = np.isnan(raw_dep)
    deps = np.where(nan_dep, 0, raw_dep).astype(int).astype(np.int64)

    if num_exemptions_col in tax_units.columns:
        raw_exemp = tax_units[num_exemptions_col].to_numpy(dtype=float)
    else:
        raw_exemp = statutory_exemption_counts(statuses, raw_dep)
    nan_exemp = np.isnan(raw_exemp)
    num_exemptions = np.where(nan_exemp, 1.0, raw_exemp)

    codes, uniques = pd.factorize(statuses)   # as groups_by_value does
    if (codes < 0).any() or not all(isinstance(u, str) for u in uniques):
        return None
    order = sorted(range(len(uniques)), key=lambda k: uniques[k])
    rank = np.empty(len(uniques), dtype=np.int64)
    rank[order] = np.arange(len(order))
    status_codes = rank[codes] if len(uniques) else np.zeros(0, dtype=np.int64)

    itemized = itemized_deductions(tax_units)
    cg_share = (tax_units["synthetic_cg_share"].fillna(0.0).to_numpy(dtype=float)
                if "synthetic_cg_share" in tax_units.columns else np.zeros(n, dtype=float))
    care_children, care_earned = care_credit_inputs(tax_units)
    renter_ex = renter_exemptions_for_frame(tax_units, filing_status=statuses)

    def c(a):
        return None if a is None else np.ascontiguousarray(a, dtype=np.float64)

    return UnitArrays(
        frame=tax_units, incomes=c(incomes), statuses=statuses,
        status_names=tuple(uniques[k] for k in order), status_codes=np.ascontiguousarray(status_codes),
        deps=np.ascontiguousarray(deps), nan_dep=nan_dep, nan_exemp=nan_exemp, num_exemptions=c(num_exemptions),
        itemized=c(itemized), cg_share=c(cg_share), care_children=c(care_children), care_earned=c(care_earned),
        renter_ex=c(renter_ex))


def responded(arrays: UnitArrays, adjusted: pd.DataFrame, *, income_col: str = "income") -> UnitArrays:
    """``arrays`` for the responded frame ``adjusted``, from the frame ``arrays`` was extracted from.

    The behavioural response (``scenarios.behavioral_response.apply_behavioral_response``) changes a unit's
    ``income`` and ``synthetic_cg_share``, its ``weight`` (not an input of the kernel) and adds ``_``-prefixed
    columns, and nothing else the kernel reads: filing status, dependents and exemptions, the itemized deduction,
    the care credit's children and earnings, the renters' exemptions. So only those two arrays are read again.
    Use it for that frame and no other.
    """
    n = len(adjusted)
    cg_share = (adjusted["synthetic_cg_share"].fillna(0.0).to_numpy(dtype=float)
                if "synthetic_cg_share" in adjusted.columns else np.zeros(n, dtype=float))
    return dataclasses.replace(
        arrays, frame=adjusted, incomes=np.ascontiguousarray(adjusted[income_col].to_numpy(dtype=float)),
        cg_share=np.ascontiguousarray(cg_share))


def extract_if_enabled(tax_units: pd.DataFrame, **cols) -> UnitArrays | None:
    """:func:`extract` when ``CF_TAX_ENGINE`` resolves to ``rust``, else None: for a caller that scores one frame
    under several systems and would pass the result as ``arrays=``."""
    if resolve_engine() != "rust":
        return None
    return extract(tax_units, **cols)


def _food_table(schedule, factor: float) -> dict:
    # credits.hi_food_excise._per_exemption's ceilings and amounts
    return {"ceilings": np.array([c for c, _ in schedule], dtype=float) * factor,
            "amounts": np.append(np.array([a for _, a in schedule], dtype=float), 0.0)}


def system_dict(calc, config, arrays: UnitArrays) -> dict:
    """``config`` resolved for the frame's filing statuses (see the module docstring)."""
    from tax_modeler.credits import hi_cdcc
    from tax_modeler.credits.hi_food_excise import (
        _JOINT_TABLE_STATUSES,
        hawaii_food_excise_parameters,
    )
    from tax_modeler.credits.hi_renters import FALLBACK_TAKEUP, hawaii_renters_credit_parameters

    names = arrays.status_names
    sds = [calc.standard_deduction_for(config, fs) for fs in names]   # raises for an unknown status, as Python does
    statuses = []
    for fs, sd in zip(names, sds, strict=True):
        floors, rates, cum = calc._bracket_schedule(config, fs)
        statuses.append({"floors": np.ascontiguousarray(floors, dtype=np.float64),
                         "rates": np.ascontiguousarray(rates, dtype=np.float64),
                         "cum": np.ascontiguousarray(cum, dtype=np.float64),
                         "sd": float(sd), "joint_table": fs in _JOINT_TABLE_STATUSES,
                         "mfj": fs == "married_filing_jointly"})

    fp = hawaii_food_excise_parameters(config.year)
    caps = hi_cdcc.caps_for_year(config.year)
    pay = hi_cdcc.pay_rates()
    donors = hi_cdcc.default_donors()
    empty = (np.zeros(0), np.zeros(0))

    def donor(b):
        x, p = donors.get(b, empty)
        return {"x": np.ascontiguousarray(x, dtype=np.float64), "p": np.ascontiguousarray(p, dtype=np.float64)}

    rp = hawaii_renters_credit_parameters()
    return {
        "personal_exemption": float(config.personal_exemption),
        "cg_alt_tax": config.cg_alt_tax,
        "cap": config.cg_alt_rate,
        "stacked_rate": float(calc.HAWAII_CG_CAP_RATE),
        "statuses": statuses,
        "food": {"single": _food_table(fp.single, fp.income_threshold_factor),
                 "joint": _food_table(fp.joint, fp.income_threshold_factor), "amount_pct": float(fp.amount_pct)},
        "care": {"scenario": config.credit_scenario, "cap0": float(caps[0]), "cap1": float(caps[1]),
                 "pct_ceilings": np.array([c for c, _ in hi_cdcc.PERCENT_SCHEDULE], dtype=float),
                 "pct_values": np.array([p for _, p in hi_cdcc.PERCENT_SCHEDULE] + [hi_cdcc.PERCENT_ABOVE]),
                 "pay_edges": np.asarray(pay["edges"], dtype=float), "pay_rates": np.asarray(pay["rates"], dtype=float),
                 "donors1": donor(1), "donors2": donor(2)},
        "renters": {"per_exemption": float(rp.per_exemption_amount), "income_limit": float(rp.income_limit),
                    "takeup": float(FALLBACK_TAKEUP)},
    }


def unit_liabilities(calc, tax_units: pd.DataFrame, config, *, arrays: UnitArrays | None = None,
                     **cols) -> dict[str, np.ndarray] | None:
    """``TaxCalculator.unit_liabilities`` on the Rust kernel, or None for a frame it leaves to Python.
    ``arrays`` is a previous :func:`extract` of the same frame."""
    from tax_modeler.adjustments.hawaii_credits import HawaiiTaxCredits
    from tax_modeler.credits.hi_renters import renters_credit_for_frame

    ext = extension()
    if ext is None:
        return None
    if arrays is None:
        arrays = extract(tax_units, **cols)
        if arrays is None:
            _warn_once(f"{ENGINE_ENV}=rust: using the python engine for a frame whose filing statuses are not strings")
            return None
    out = ext.unit_liabilities(
        arrays.incomes, arrays.status_codes, arrays.deps, arrays.nan_dep, arrays.nan_exemp, arrays.num_exemptions,
        arrays.itemized, arrays.cg_share, arrays.care_children, arrays.care_earned, arrays.renter_ex,
        system_dict(calc, config, arrays))
    liabilities, total_credits, total_cdcc = out["before_credits"], out["credits"], out["child_care"]

    slow = out["slow"]
    if len(slow):
        # Non-finite income or tax: the scalar credit method, as TaxCalculator.unit_liabilities runs it.
        incomes, statuses = arrays.incomes, arrays.statuses
        credit_calc = HawaiiTaxCredits(year=config.year)
        renters = renters_credit_for_frame(arrays.frame, incomes, filing_status=statuses)
        for i in slow:
            try:
                cr = credit_calc.calculate_total_credits(
                    agi=float(incomes[i]), filing_status=str(statuses[i]), num_dependents=int(arrays.deps[i]),
                    tax_before_credits=float(liabilities[i]), credit_scenario=config.credit_scenario,
                    care_children=None if arrays.care_children is None else float(arrays.care_children[i]),
                    care_earned=None if arrays.care_earned is None else float(arrays.care_earned[i]),
                    renters=float(renters[i]))
                total_credits[i] = cr["total"]
                total_cdcc[i] = cr["child_care"]
            except Exception:
                pass

    return {"before_credits": liabilities, "credits": total_credits, "child_care": total_cdcc,
            "net": liabilities - total_credits}
