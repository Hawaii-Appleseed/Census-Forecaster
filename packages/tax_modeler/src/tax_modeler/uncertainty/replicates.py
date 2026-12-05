"""Replicate weights for the tax-unit frames the revenue path scores: "rake per replicate".

The tax-unit cache carries the 80 PUMS replicate weights as ``weight_r01..weight_r80``. Calibration rakes each of
them to the same DOTAX targets as the main weight (``calibration.act24_calibration.calibrate_act24_replicates``,
run by ``base.build_calibrated_base``) and leaves each unit's ratio of replicate to main raked weight on the
calibrated base as the float32 columns ``calib_ratio_r01..r80`` (:data:`~tax_modeler.calibration.act24_calibration.
RATIO_COLS`). Everything the revenue path then does to ``weight`` is multiplicative per unit: the $1M+ survey
records' zeroing and the tail's calibration at synthesis, the migration response. A frame's replicate ``k`` weight is
therefore its own ``weight`` times the unit's ratio::

    w_k(unit) = weight(unit) x calib_ratio_rKK(unit)

which is what raking each replicate and then applying the same changes would give, whatever the frame has been
through. (Ageing rewrites ``weight`` but not ``weight_rNN``, which is why the ratio, not the replicate weight, is
what is carried.)

Rows with no sampling variance: the synthetic $1M+ tail (``is_synthetic_ultra_high``) is a Pareto draw anchored on
DOTAX's administrative counts, not a PUMS sample, so its ratio is 1 in every replicate (its columns are empty on the
frame, and empty means 1); so is any row whose ratio is missing or not finite.

The band this produces covers **ACS sampling variance only**, through the rake: totals the rake pins get almost no
variance. It does not cover the DOTAX anchors themselves, the ageing, the behavioral parameters (those are the
LOW/MID/HIGH scenarios), the credit overlay (an aggregate model with no microdata behind it), or the synthetic tail.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tax_modeler.calibration.act24_calibration import RATIO_COLS

SYNTHETIC_COL = "is_synthetic_ultra_high"


def replicate_columns(df: pd.DataFrame) -> list[str]:
    """The ``calib_ratio_r01..r80`` columns on ``df``, in order."""
    return [c for c in RATIO_COLS if c in df.columns]


def replicate_weight_matrix(df: pd.DataFrame, *, weight_col: str = "weight", synthetic_col: str = SYNTHETIC_COL
                            ) -> np.ndarray:
    """The ``(n_units, 1 + R)`` weight matrix the SDR engine aggregates over.

    Column 0 is ``weight``; column ``k`` is ``weight x calib_ratio_rKK``. Synthetic rows and ratios that are not
    finite carry ``weight`` (ratio 1). Raises when the frame has no ratio columns: it was not built through
    ``build_calibrated_base`` with the rake per replicate.
    """
    cols = replicate_columns(df)
    if not cols:
        raise ValueError(
            "replicate_weight_matrix: no calib_ratio_r01..r80 columns on the frame. Rebuild the calibrated base "
            "(chain/forecast_sb3125_enhanced.py) so it carries the rake per replicate.")
    w = df[weight_col].to_numpy(dtype=float)
    ratio = df[cols].to_numpy(dtype=float)
    synthetic = (df[synthetic_col].fillna(False).to_numpy(dtype=bool) if synthetic_col in df.columns
                 else np.zeros(len(df), dtype=bool))
    ratio = np.where(synthetic[:, None] | ~np.isfinite(ratio), 1.0, ratio)
    return np.column_stack([w, ratio * w[:, None]])


__all__ = ["SYNTHETIC_COL", "replicate_columns", "replicate_weight_matrix"]
