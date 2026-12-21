"""The Act 24 base's calibration: every target at once, by bounded generalized raking.

The base used to be raked one margin at a time (``IPFCalibrationOrchestrator.calibrate_via_rake``): filer counts and
filing status jointly, then tax by class, then SOI AGI, round after round, until the misses stopped changing. Because
those targets cannot all be met by one margin at a time, it ended at a "compromise fixed-point" with its worst
filer-count class 18.8% over and tax by class 10% over, and said so only in a log line. This module states all the
targets as linear constraints on the weights and solves them together (:mod:`.bounded_raking`), with the weight
ratios to the raw PUMS weights held inside bounds (``[0.2, 5]`` by default; see ``DEFAULT_BOUNDS``).

Targets (each ``sum_i w_i x_ic = t_c``, units under $1M of AGI; the $1M+ class is the synthetic tail's), all from
the Department of Taxation's resident returns on Hawaiʻi AGI, so no universe scaling is needed, except the AGI
margin, which has no resident table and is the IRS's, scaled class by class:

* **filer counts** by the Department's Table A-8 AGI classes;
* **filing status**: single, joint, head of household and married filing separately, to Table 4's resident counts
  scaled to the same total as the class counts (the status targets include the $1M+ filers the tail stands for).
  Married filing separately is a target because left free it absorbs weight: the solver loads high-income separate
  filers (whose bracket schedule is half a joint filer's) to meet the AGI and tax classes;
* **tax before credits** by class (A-8) against the model's ``hi_tax_before_credits`` (before 2026-11-20 the net
  ``hi_state_tax`` was matched to these before-credits targets, which cannot be met in the classes where refundable
  credits exceed tax). Tax after credits (A-8) is not a target: with the before-credits targets and the family
  margins it conflicts by up to 12% (it needs the model's food/excise credit mass by class to match the
  Department's), so it is validation (``tax_after=True`` adds it);
* **AGI** by class from $50,000 up (``AGI_EDGES``) is optional (``agi_margin=True``) and off by default. The target is
  the Department's own resident taxable-return AGI (:func:`.dotax_base.agi_targets_M`), the same universe and AGI as the
  model's. With it on, the system cannot be solved at [0.2, 5] (AGI $500k-$1M +11.7%, $200k-$500k +9.2%): at the class
  counts and tax the Department reports, the model's units carry too much AGI per filer above $200,000, and the solver
  trades the other margins for it. Off, every other target is within 0.7% and AGI by class is validation (above
  $200,000 it is still 11-23% high, as it was under the old rake, 14-24%: a property of the PUMS income, not of the
  weights). The IRS's Table 2 AGI, scaled by class as #82 did, agrees with the Department's to 0.5% at $100k-$200k
  and 1.8% at $200k-$500k and is 15% higher at $500k-$1M;
* **status by class and families**, from Tables A-2, A-5 and A-6 (:func:`.dotax_base.family_targets`): joint returns
  (which, with the class counts and head of household returns, fix single plus married-filing-separately by class;
  left free, the solver moved joint filers out of the $150k-$500k classes into separate filers), head of household returns,
  dependent exemptions (the model's ``num_dependents``), and returns with three or more regular exemptions (self,
  spouse on a joint return, dependents: ``1 + joint + num_dependents >= 3``), each by coarse Hawaiʻi-AGI class.

The IRS family counts (head of household, nonrefundable CTC/ODC, ACTC) are no longer raked to; they are validation
(:func:`.family_margins.validation_table`).
"""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tax_modeler.parallel import worker_limit

from . import dotax_base
from .bounded_raking import (
    CONVERGED_COMPROMISE,
    CONVERGED_EXACT,
    NOT_CONVERGED,
    CalibrationResult,
    calibrate,
)

logger = logging.getLogger(__name__)

TOP = 1_000_000.0
#: Weight-ratio bounds. [0.2, 5] is the default. With every target at once the system is infeasible there, and the
#: solve returns the least-squares answer on relative misses (the documented soft-penalty fallback): every target
#: within 0.9% (worst AGI $100k-$200k), against 18.8% for the old rake. ``WIDE_BOUNDS`` meets every target exactly but
#: halves the effective sample size and puts weights at 0.1 of the PUMS weight, so it is an option, not the default.
DEFAULT_BOUNDS = (0.2, 5.0)
WIDE_BOUNDS = (0.1, 10.0)


#: Coarse Hawaiʻi-AGI classes of the family margins (Department class edges).
FAMILY_EDGES = {"hoh": (-np.inf, 10_000.0, 50_000.0, 75_000.0, 100_000.0),
                "joint": (-np.inf, 10_000.0, 20_000.0, 30_000.0, 40_000.0, 50_000.0, 75_000.0, 100_000.0, 150_000.0, 200_000.0,
                          300_000.0),
                "dependents": (-np.inf, 10_000.0, 30_000.0, 50_000.0, 75_000.0, 100_000.0, 150_000.0),
                "exemptions_3plus": (-np.inf, 10_000.0, 30_000.0, 50_000.0, 75_000.0, 100_000.0, 150_000.0)}


#: Classes of the AGI margin: the Department's taxable-return AGI (Table A-1, with its top classes from A-8) from
#: $50,000 up, where the nontaxable returns' AGI the table leaves out is negligible. Under $50,000 the class counts,
#: tax and family margins fix the base.
AGI_EDGES = (50_000.0, 75_000.0, 100_000.0, 200_000.0, 500_000.0, 1_000_000.0)


def _label(lo, hi):
    f = lambda v: "-inf" if v == -np.inf else ("inf" if v == np.inf else f"{v / 1e3:,.0f}k")  # noqa: E731
    return f"{f(lo)}-{f(hi)}"


def constraints(df: pd.DataFrame, *, families: bool = True, irs_families: bool = False, tax_after: bool = False,
                agi_margin: bool = False) -> tuple[list[str], np.ndarray, np.ndarray]:
    """``(names, X, targets)`` for the base ``df`` (needs ``agi``, ``filing_status``, ``hi_tax_before_credits``,
    ``hi_state_tax`` and ``num_dependents``). ``irs_families`` adds the IRS head of household,
    CTC/ODC and ACTC margins of #82 (off: they are validation)."""
    agi = df["agi"].to_numpy(float)
    cols, names, targets = [], [], []

    def add(name, x, t):
        names.append(name)
        cols.append(np.asarray(x, dtype=float))
        targets.append(float(t))

    filers = {k: v for k, v in dotax_base.filer_targets().items() if k[0] < TOP}
    total = float(sum(filers.values()))
    for (lo, hi), n in filers.items():
        add(f"filers {_label(lo, hi)}", (agi >= lo) & (agi < hi), n)
    status = dotax_base.status_targets()
    scale = total / float(sum(status.values()))
    for s in ("single", "married_filing_jointly", "head_of_household", "married_filing_separately"):
        add(f"status {s}", (df["filing_status"] == s).to_numpy(), status[s] * scale)
    tb = df["hi_tax_before_credits"].to_numpy(float)
    ta = df["hi_state_tax"].to_numpy(float)
    for (lo, hi), t in dotax_base.tax_targets_M().items():
        if lo < TOP:
            add(f"tax before credits {_label(lo, hi)} $M", ((agi >= lo) & (agi < hi)) * tb / 1e6, t)
    if tax_after:
        for (lo, hi), t in dotax_base.tax_after_credits_M().items():
            if lo < TOP:
                add(f"tax after credits {_label(lo, hi)} $M", ((agi >= lo) & (agi < hi)) * ta / 1e6, t)
    if agi_margin:
        fine = dotax_base.agi_targets_M()
        for lo, hi in zip(AGI_EDGES[:-1], AGI_EDGES[1:], strict=True):
            tgt = sum(v for (a, _), v in fine.items() if lo <= a < hi)
            add(f"agi {_label(lo, hi)} $M", ((agi >= lo) & (agi < hi)) * agi / 1e6, tgt)
    if families:
        n_dep = df["num_dependents"].fillna(0).to_numpy(float)
        joint = (df["filing_status"] == "married_filing_jointly").to_numpy()
        measures = {
            "hoh": (df["filing_status"] == "head_of_household").to_numpy().astype(float),
            "joint": joint.astype(float),
            "dependents": n_dep,
            "exemptions_3plus": ((1 + joint + n_dep) >= 3).astype(float),
        }
        names_ = {"hoh": "head of household returns", "joint": "joint returns", "dependents": "dependent exemptions",
                  "exemptions_3plus": "returns with 3+ exemptions"}
        for kind, x in measures.items():
            edges = np.asarray(FAMILY_EDGES[kind])
            cls = np.searchsorted(edges, agi, side="right") - 1
            tg = dotax_base.family_targets(kind, edges)
            if kind in ("hoh", "joint"):   # A-2 counts qualifying widow(er)s with H/H and runs 1-2% over Table 4: bring it to Table 4
                f = status["head_of_household" if kind == "hoh" else "married_filing_jointly"] * scale / sum(tg.values())
                tg = {k: v * f for k, v in tg.items()}
            for i in range(len(edges)):
                hi = edges[i + 1] if i + 1 < len(edges) else np.inf
                add(f"{names_[kind]} {_label(edges[i], hi)}", (cls == i) * x, tg[i])
    if irs_families:
        from .family_margins import MARGIN_EDGES, margin_codes

        codes = margin_codes(df)
        if codes is not None:
            for key, (c, tg) in codes.items():
                edges = MARGIN_EDGES[key]
                for i in range(len(edges)):
                    hi = edges[i + 1] if i + 1 < len(edges) else TOP
                    add(f"IRS {key} {_label(edges[i], hi)}", c == i + 1, tg[str(i + 1)])
    return names, np.column_stack(cols), np.array(targets)


def table_for(df: pd.DataFrame, weights, *, families: bool = True, irs_families: bool = False, tax_after: bool = False,
              agi_margin: bool = False) -> pd.DataFrame:
    """Every constraint's target, value and relative miss at ``weights``."""
    names, X, t = constraints(df, families=families, irs_families=irs_families, tax_after=tax_after, agi_margin=agi_margin)
    v = (np.asarray(weights, dtype=float)[:, None] * X).sum(axis=0)
    return pd.DataFrame({"constraint": names, "target": t, "value": v, "relative_miss": v / t - 1.0})


def calibrate_act24(df: pd.DataFrame, *, bounds=DEFAULT_BOUNDS, families: bool = True, irs_families: bool = False,
                    agi_margin: bool = False, tol: float = 1e-6,
                    converge: bool = True) -> tuple[pd.DataFrame, CalibrationResult]:
    """The base with weights solved to every target together, and the full account of the solve.

    Weights are ``weight * ratio`` with each ratio inside ``bounds``; the frame's other columns are unchanged.
    ``result.exact`` says whether every target was met to ``tol``; if not, ``result.conflicts()`` lists what was
    missed and ``result.table`` has each constraint's achievable range under the bounds.

    The solve is taken to convergence by the rule the replicates use (``converge=True``, see
    :func:`~tax_modeler.calibration.bounded_raking.calibrate`): the least-squares optimum, found in ratio space, with
    ``result.status`` ``converged_exact`` or ``converged_compromise`` (the targets conflict inside the bounds). A solve
    that stops short of it (``not_converged``) raises, because the published point estimates must not depend on where
    a solver stopped. ``converge=False`` is the plain Levenberg-Marquardt stop, with no such check.
    """
    names, X, t = constraints(df, families=families, irs_families=irs_families, agi_margin=agi_margin)
    w0 = df["weight"].to_numpy(float)
    res = calibrate(w0, X, t, names=names, bounds=bounds, tol=tol, converge=converge)
    if converge and res.status == NOT_CONVERGED:
        raise RuntimeError(f"bounded calibration did not converge (KKT violation {res.kkt:.3g}); the weights would depend "
                           f"on the solver path: {res.message}")
    out = df.copy()
    out["weight"] = w0 * res.ratios
    out.attrs["calibration"] = res
    return out, res


#: The ACS publishes 80 successive-difference replicate weights; the tax-unit cache carries them as
#: ``weight_r01..weight_r80`` beside ``weight``.
N_REPLICATES = 80
REPLICATE_WEIGHT_COLS = tuple(f"weight_r{k:02d}" for k in range(1, N_REPLICATES + 1))
#: Per-unit calibration ratio of replicate ``k``, ``calib_ratio_rKK``: the replicate's raked weight over the main
#: weight's raked weight, both from the same rake (:func:`calibrate_act24_replicates`).
RATIO_COLS = tuple(f"calib_ratio_r{k:02d}" for k in range(1, N_REPLICATES + 1))


#: Levenberg-Marquardt evaluations a replicate's first stage may use before the ratio-space finish takes over; the
#: finish, not this cap, decides convergence (``status``), so a replicate cannot be accepted at a capped stop.
REPLICATE_MAX_NFEV = 400

#: Threads the replicate solves share by default (``CF_REPLICATE_THREADS`` sets it; ``threads=`` overrides). One: each
#: Rust solve already spreads its products over every core (rayon), so solves on outer threads only compete for the
#: same cores. Measured on 8 cores, 80 solves: 192 s serial, 189 s on 2 threads, 186 s on 4, while peak memory grows
#: by about 200 MB per thread. The threads are bit-identical to the serial loop, so this is a pure speed/memory knob.
REPLICATE_THREADS = 1


@dataclass
class ReplicateCalibration:
    """Each replicate's own rake: its ratios to the main raked weight, and how each solve came out."""

    ratios: np.ndarray        # (n units, R): raked replicate weight / raked main weight
    table: pd.DataFrame       # one row per replicate: status, kkt, exact, max_abs_relative_miss, worst constraint, ...
    main_max_abs_relative_miss: float

    def summary(self) -> dict:
        t = self.table
        worst = t.loc[t["max_abs_relative_miss"].idxmax()]
        return {
            "n_replicates": int(len(t)),
            "n_exact": int(t["exact"].sum()),
            "n_converged": int(t["status"].isin([CONVERGED_EXACT, CONVERGED_COMPROMISE]).sum()),
            "n_not_converged": int((t["status"] == NOT_CONVERGED).sum()),
            "main_max_abs_relative_miss": round(float(self.main_max_abs_relative_miss), 6),
            "worst_margin_error": round(float(worst["max_abs_relative_miss"]), 6),
            "worst_replicate": int(worst["replicate"]),
            "worst_constraint": str(worst["worst_constraint"]),
            "median_margin_error": round(float(t["max_abs_relative_miss"].median()), 6),
            "ratio_min": round(float(self.ratios.min()), 4),
            "ratio_max": round(float(self.ratios.max()), 4),
        }


def calibrate_act24_replicates(df: pd.DataFrame, main: CalibrationResult, *, bounds=DEFAULT_BOUNDS,
                               families: bool = True, irs_families: bool = False, agi_margin: bool = False,
                               tol: float = 1e-6, replicate_cols=REPLICATE_WEIGHT_COLS,
                               threads: int | None = None) -> ReplicateCalibration:
    """Rake every replicate weight to the same targets as the main weight ("rake per replicate").

    ``df`` is the frame :func:`calibrate_act24` raked (before the rake: its columns, ``weight`` and the replicate
    weights are the uncalibrated ones) and ``main`` its result. For replicate ``k`` the starting weights are
    ``weight_rKK``, the constraints, targets and bounds are the main solve's, and the result is
    ``r_k = raked_k / raked_main`` per unit. Rake once and score replicates would use ``weight_rKK x
    raked_main / weight`` instead, which ignores that the rake itself moves with the sample: a total the rake pins
    (the DOTAX filer counts and tax by AGI class) then gets the variance of the uncalibrated weights rather than the
    near-zero variance the rake leaves it. Each replicate is solved to convergence (``converge=True``: the replicate's
    least-squares optimum, found in ratio space, the same from any solver or start) and carries a ``status``:
    ``converged_exact`` (every target met), ``converged_compromise`` (the targets conflict inside the bounds for that
    replicate, as they do for the main weight; the optimum is a well-defined compromise) or ``not_converged``, which
    raises here, because a published standard error must not depend on where a solver stopped.

    The solves are independent and run on ``threads`` threads (default ``REPLICATE_THREADS``, i.e. 1, or
    ``CF_REPLICATE_THREADS``, capped by :func:`tax_modeler.parallel.worker_limit`; 1 is the serial loop). Threads, not forked workers: a
    forked worker died inside the solver's BLAS calls on the mini. The Rust solve releases the GIL, the inputs ``X``
    and ``t`` are shared (read-only), and every sum runs in a fixed order independent of the threads, so the result is
    bit-identical for any ``threads``: results are collected in replicate order.
    """
    names, X, t = constraints(df, families=families, irs_families=irs_families, agi_margin=agi_margin)
    w0 = df["weight"].to_numpy(float)
    raked_main = w0 * main.ratios
    if not (raked_main > 0).all():
        raise ValueError("rake per replicate: the main raked weights must be positive to form ratios")

    def solve(k: int):
        wk = df[replicate_cols[k]].to_numpy(float)
        res = calibrate(wk, X, t, names=names, bounds=bounds, tol=tol, converge=True, max_nfev=REPLICATE_MAX_NFEV)
        worst = res.table.loc[res.table["relative_miss"].abs().idxmax()]
        diag = {"replicate": k + 1, "status": res.status, "kkt": res.kkt, "exact": bool(res.exact), "max_abs_relative_miss": res.max_abs_relative_miss,
                "worst_constraint": str(worst["constraint"]), "iterations": res.iterations,
                "ess": res.effective_sample_size(wk)}
        return wk * res.ratios / raked_main, diag

    n_rep = len(replicate_cols)
    if threads is None:
        try:
            threads = int(os.environ.get("CF_REPLICATE_THREADS", REPLICATE_THREADS))
        except ValueError:
            threads = REPLICATE_THREADS
        threads = min(threads, worker_limit())
    n_threads = max(1, min(n_rep, int(threads)))
    if n_threads == 1:
        out = [solve(k) for k in range(n_rep)]
    else:
        with ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="rake-rep") as pool:
            out = list(pool.map(solve, range(n_rep)))     # map yields in replicate order whatever finishes first
    ratios = np.column_stack([r for r, _ in out])
    table = pd.DataFrame([d for _, d in out])
    bad = table.loc[table["status"] == NOT_CONVERGED, "replicate"].tolist()
    if bad:
        raise RuntimeError(f"rake per replicate: replicates {bad} did not converge; their standard errors would depend "
                           "on the solver path (see the 'kkt' column of the replicate table)")
    return ReplicateCalibration(ratios, table, main.max_abs_relative_miss)
