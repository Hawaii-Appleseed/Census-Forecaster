"""SDR sampling intervals on the Act 24 revenue figures.

``behavioral_response.score_with_response`` scores the population once per year: Act 46 on the population before
anyone responds, the scenario on the same population (static) and again on the responded population. Each figure is
a weighted sum of a per-unit tax vector, so under replicate weight ``k`` only the sums change::

    baseline_k   = sum w_k  T_base(y)
    static_k     = sum w_k (T_scen(y) - T_base(y))
    post_k       = sum w'_k T_scen(y')              (responded population)
    behavioral_k = post_k - baseline_k - PTE shift

with ``w_k`` the frame's replicate weights (:mod:`.replicates`: each replicate raked to the same DOTAX targets as
the main weight) and ``w'_k`` the same after the migration response. :func:`act24_delta_sdr` recomputes the three
per-unit vectors once with the scoring kernel (``TaxCalculator.unit_liabilities``) and returns the 81 sums per
aggregate, overall and by AGI class; :func:`reduce_estimate` turns 81 sums, or the sum of several years' 81 sums
(each replicate is one draw, so a five-year total adds the same replicate over the years), into a point, an SE and a
90% interval.

The PTE shift is a fixed aggregate here (zero in every Act 24 scenario, Act 58). The credit overlay is not microdata
and has no band.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tax_modeler.uncertainty.replicates import replicate_weight_matrix
from tax_modeler.uncertainty.sdr import Z_90, SDREstimate, summarize

# The income classes of the Act 24 page's bracket table (quintile_analysis, on Hawaii AGI).
AGI_CLASSES: tuple[tuple[str, float, float], ...] = (
    ("Under $10K", float("-inf"), 10_000),
    ("$10K–$30K", 10_000, 30_000),
    ("$30K–$60K", 30_000, 60_000),
    ("$60K–$100K", 60_000, 100_000),
    ("$100K–$175K", 100_000, 175_000),
    ("$175K–$350K", 175_000, 350_000),
    ("$350K–$500K", 350_000, 500_000),
    ("$500K–$1M", 500_000, 1_000_000),
    ("$1M+", 1_000_000, float("inf")),
)

#: The measures, in the order they are reported (the same names as the run's ``enhanced.csv`` columns, no ``_$M``).
MEASURES = ("act46_baseline", "bracket_delta_static", "eti_response", "bracket_delta_post")


def reduce_estimate(point_and_replicates: np.ndarray, z: float = Z_90) -> SDREstimate:
    """Point, SE and interval from ``[theta_0, theta_1..theta_R]``."""
    return summarize(point_and_replicates[0], point_and_replicates[1:], z=z)


def act24_delta_sdr(
    pre: pd.DataFrame,
    adjusted: pd.DataFrame,
    *,
    baseline_cfg,
    scenario_cfg,
    calculator,
    pte_loss_m: float = 0.0,
    by_class: bool = True,
    class_col: str = "agi",
    pre_arrays=None,
    adjusted_arrays=None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]] | None]:
    """The year's aggregates under the point weight and every replicate, in $M, overall and by AGI class.

    ``pre`` is the projected frame ``score_with_response`` scored and ``adjusted`` the responded population it
    returned (same rows, same order). Returns ``(totals, classes)``: ``totals`` maps each of :data:`MEASURES` to its
    ``1 + R`` sums (element 0 reproduces the script's own figure), and ``classes`` maps each AGI class (on ``pre``'s
    ``class_col``) to the static and post-response deltas as the same kind of arrays
    (``{"bracket_delta_static": ..., "bracket_delta_post": ...}``); ``None`` when ``by_class`` is off.

    ``pre_arrays`` and ``adjusted_arrays`` are the frames' ``rust_taxcalc`` extractions, which ``score_with_response``
    hands back (``arrays_out``) under ``CF_TAX_ENGINE=rust``; without them each of the three scores reads its frame
    again (rust) or runs the python kernel.
    """
    if len(pre) != len(adjusted):
        raise ValueError("act24_delta_sdr: pre and adjusted frames differ in length")
    t_base = np.asarray(calculator.unit_liabilities(pre, baseline_cfg, arrays=pre_arrays)["net"], dtype=float)
    t_scen = np.asarray(calculator.unit_liabilities(pre, scenario_cfg, arrays=pre_arrays)["net"], dtype=float)
    t_post = np.asarray(calculator.unit_liabilities(adjusted, scenario_cfg, arrays=adjusted_arrays)["net"],
                        dtype=float)
    w_pre = replicate_weight_matrix(pre)
    w_adj = replicate_weight_matrix(adjusted)

    def sums(vals: np.ndarray, W: np.ndarray) -> np.ndarray:
        # einsum, not ``vals @ W``: the scenario workers are forked from a process that has run the rake's BLAS
        # calls, and a forked child calling BLAS again can die on macOS.
        return np.einsum("i,ij->j", vals, W) / 1e6

    baseline = sums(t_base, w_pre)
    static = sums(t_scen - t_base, w_pre)
    behavioral = sums(t_post, w_adj) - baseline - pte_loss_m
    totals = {"act46_baseline": baseline, "bracket_delta_static": static,
              "eti_response": behavioral - static, "bracket_delta_post": behavioral}
    if not by_class:
        return totals, None
    cls = pre[class_col].to_numpy(dtype=float)
    classes = {}
    for label, lo, hi in AGI_CLASSES:
        m = (cls >= lo) & (cls < hi)
        if not m.any():
            continue
        # Post-response: the scenario on the class's responded rows against Act 46 on the same rows before it.
        # (The class's rows of each weight matrix are copied once and used for every sum over them.)
        wp, wa = w_pre[m], w_adj[m]
        classes[label] = {"bracket_delta_static": sums(t_scen[m] - t_base[m], wp),
                          "bracket_delta_post": sums(t_post[m], wa) - sums(t_base[m], wp)}
    return totals, classes


def sampling_rows(scenario: str, year: int | str, totals: dict[str, np.ndarray],
                  classes: dict[str, dict[str, np.ndarray]] | None = None, *, ndigits: int = 3) -> list[dict]:
    """``sampling_error.csv`` rows for one scenario and period (``year`` may be ``"2027-2031"``)."""
    def row(measure, agi_class, v):
        e = reduce_estimate(v)
        return {"tax_year": year, "scenario": scenario, "measure": measure, "agi_class": agi_class,
                "point_$M": round(e.point, ndigits), "se_$M": round(e.se, ndigits),
                "ci90_low_$M": round(e.ci_low, ndigits), "ci90_high_$M": round(e.ci_high, ndigits)}

    rows = [row(m, "All", totals[m]) for m in MEASURES]
    for label, d in (classes or {}).items():
        rows += [row(m, label, v) for m, v in d.items()]
    return rows


__all__ = ["AGI_CLASSES", "MEASURES", "act24_delta_sdr", "reduce_estimate", "sampling_rows"]
