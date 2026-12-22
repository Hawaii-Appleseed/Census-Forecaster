"""Replicate weights from the rake per replicate (``tax_modeler.uncertainty.replicates``) and the SDR bands on the
Act 24 figures (``.revenue``)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from tax_modeler.calibration.act24_calibration import RATIO_COLS
from tax_modeler.config.tax_system_config import TaxCalculator, TaxSystemRegistry
from tax_modeler.scenarios.behavioral_response import BehavioralParams, score_with_response
from tax_modeler.uncertainty.replicates import replicate_columns, replicate_weight_matrix
from tax_modeler.uncertainty.revenue import (
    AGI_CLASSES,
    MEASURES,
    act24_delta_sdr,
    reduce_estimate,
    sampling_rows,
)

pytestmark = pytest.mark.usefixtures("tax_engine")

R = 4   # replicates on the fixtures (the matrix reads whichever calib_ratio columns the frame has)


def _frame() -> pd.DataFrame:
    # Three PUMS rows and one synthetic row whose ratio columns are empty (as after the tail is concatenated).
    df = pd.DataFrame({"weight": [20.0, 10.0, 5.0, 300.0],
                       "is_synthetic_ultra_high": [False, False, False, True]})
    df["calib_ratio_r01"] = np.array([1.1, 0.9, 1.2, np.nan], dtype="float32")
    df["calib_ratio_r02"] = np.array([0.9, 1.1, 0.8, np.nan], dtype="float32")
    return df


def test_replicate_weight_is_weight_times_the_units_ratio():
    W = replicate_weight_matrix(_frame())
    assert W.shape == (4, 3)
    np.testing.assert_allclose(W[:, 0], [20.0, 10.0, 5.0, 300.0])
    np.testing.assert_allclose(W[:3, 1], [22.0, 9.0, 6.0], rtol=1e-6)
    np.testing.assert_allclose(W[:3, 2], [18.0, 11.0, 4.0], rtol=1e-6)
    np.testing.assert_allclose(W[3, 1:], [300.0, 300.0])        # empty ratio: no sampling variance


def test_synthetic_rows_carry_their_weight_even_with_a_ratio():
    df = _frame()
    df.loc[3, "calib_ratio_r01"] = 5.0
    assert replicate_weight_matrix(df)[3, 1] == 300.0


def test_a_ratio_survives_a_change_to_the_weight():
    """Ageing and the migration response rescale ``weight`` per unit: the replicate follows."""
    df = _frame()
    df["weight"] = df["weight"] * [2.0, 1.0, 0.0, 1.0]
    W = replicate_weight_matrix(df)
    np.testing.assert_allclose(W[:3, 1], [44.0, 9.0, 0.0], rtol=1e-6)


def test_matrix_requires_ratio_columns():
    with pytest.raises(ValueError, match="calib_ratio_r01"):
        replicate_weight_matrix(pd.DataFrame({"weight": [1.0]}))
    assert replicate_columns(_frame()) == ["calib_ratio_r01", "calib_ratio_r02"]


def test_sdr_se_reproduces_the_fay_formula_by_hand():
    # Two replicates: V = (4 / R) sum (theta_k - theta_0)^2 with R = 2.
    W = replicate_weight_matrix(_frame())
    v = np.array([1.0, 2.0, 3.0, 4.0])
    theta = v @ W
    est = reduce_estimate(theta)
    assert est.point == pytest.approx(20 + 20 + 15 + 1200)
    assert est.se == pytest.approx(math.sqrt(2.0 * ((theta[1] - theta[0]) ** 2 + (theta[2] - theta[0]) ** 2)))
    assert est.ci_high - est.point == pytest.approx(1.645 * est.se)


def test_five_year_total_adds_the_same_replicate_over_the_years():
    """Each replicate is one draw of the sample, so replicate k's five-year total is the sum of its yearly totals:
    two years that move together double the SE; years that offset cancel."""
    up = np.array([10.0, 11.0, 9.0])
    down = np.array([10.0, 9.0, 11.0])
    assert reduce_estimate(up + up).se == pytest.approx(2 * reduce_estimate(up).se)
    assert reduce_estimate(up + down).se == 0.0


@pytest.fixture
def scored_units(tail_units):
    """The scenario fixture with four replicates' ratios: PUMS rows get noise, the tail none."""
    rng = np.random.default_rng(3)
    df = tail_units.copy()
    pums = ~df["is_synthetic_ultra_high"].to_numpy(dtype=bool)
    for col in RATIO_COLS[:R]:
        df[col] = np.where(pums, rng.uniform(0.7, 1.3, len(df)), np.nan).astype("float32")
    return df


def _systems():
    return TaxSystemRegistry.get_act46_system(2027), TaxSystemRegistry.get_sb3125_cd2_system(2027)


def test_act24_delta_sdr_points_are_the_scored_figures(scored_units):
    calc = TaxCalculator()
    base_cfg, scen_cfg = _systems()
    revenue, responded, diag = score_with_response(
        scored_units, BehavioralParams.mid(), target_year=2027,
        baseline_cfg=base_cfg, scenario_cfg=scen_cfg, calculator=calc)
    totals, classes = act24_delta_sdr(scored_units, responded, baseline_cfg=base_cfg, scenario_cfg=scen_cfg,
                                      calculator=calc, pte_loss_m=diag["pte_revenue_loss_$M"])
    assert totals["act46_baseline"][0] == pytest.approx(revenue["baseline_$M"], abs=1e-9)
    assert totals["bracket_delta_static"][0] == pytest.approx(revenue["static_$M"], abs=1e-9)
    assert totals["bracket_delta_post"][0] == pytest.approx(revenue["behavioral_$M"], abs=1e-9)
    assert totals["eti_response"][0] == pytest.approx(revenue["behavioral_$M"] - revenue["static_$M"], abs=1e-9)
    assert all(len(v) == 1 + R for v in totals.values())
    # The classes partition the frame: their static deltas add to the total, replicate by replicate.
    class_static = sum(d["bracket_delta_static"] for d in classes.values())
    np.testing.assert_allclose(class_static, totals["bracket_delta_static"], atol=1e-9)
    assert set(classes) <= {c[0] for c in AGI_CLASSES}


def test_no_replicate_variation_means_zero_se(scored_units):
    """Ratios of one on every PUMS row: the band collapses, whatever the migration response did to ``weight``."""
    df = scored_units.copy()
    for col in RATIO_COLS[:R]:
        df[col] = 1.0
    calc = TaxCalculator()
    base_cfg, scen_cfg = _systems()
    _, responded, _ = score_with_response(df, BehavioralParams.mid(), target_year=2027,
                                          baseline_cfg=base_cfg, scenario_cfg=scen_cfg, calculator=calc)
    assert (responded["weight"] < df["weight"]).any()          # migration moved weights
    totals, _ = act24_delta_sdr(df, responded, baseline_cfg=base_cfg, scenario_cfg=scen_cfg, calculator=calc)
    assert all(reduce_estimate(v).se == 0.0 for v in totals.values())


def test_sampling_rows_have_the_published_columns(scored_units):
    calc = TaxCalculator()
    base_cfg, scen_cfg = _systems()
    _, responded, _ = score_with_response(scored_units, BehavioralParams.mid(), target_year=2027,
                                          baseline_cfg=base_cfg, scenario_cfg=scen_cfg, calculator=calc)
    totals, classes = act24_delta_sdr(scored_units, responded, baseline_cfg=base_cfg, scenario_cfg=scen_cfg,
                                      calculator=calc)
    rows = pd.DataFrame(sampling_rows("MID", 2027, totals, classes))
    assert list(rows.columns) == ["tax_year", "scenario", "measure", "agi_class", "point_$M", "se_$M",
                                  "ci90_low_$M", "ci90_high_$M"]
    assert set(rows.loc[rows["agi_class"] == "All", "measure"]) == set(MEASURES)
    np.testing.assert_allclose((rows["ci90_high_$M"] - rows["ci90_low_$M"]) / 2, 1.645 * rows["se_$M"], atol=2e-3)
