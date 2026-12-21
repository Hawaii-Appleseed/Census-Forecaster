"""Rake per replicate (``act24_calibration.calibrate_act24_replicates``): each replicate weight is raked to the same
targets as the main weight, and its ratio to the main raked weight is what the revenue path carries."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tax_modeler.calibration import act24_calibration as cal
from tax_modeler.calibration.bounded_raking import calibrate

N = 3000


@pytest.fixture
def problem(monkeypatch):
    rng = np.random.default_rng(7)
    w0 = rng.uniform(50, 150, N)
    g = rng.integers(0, 4, N)
    x = rng.lognormal(3, 1, N)
    X = np.column_stack([(g == k) for k in range(4)] + [x]).astype(float)
    t = (w0[:, None] * X).sum(0) * np.array([1.1, 0.9, 1.05, 0.95, 1.2])
    names = list("abcde")
    monkeypatch.setattr(cal, "constraints", lambda df, **kw: (names, X, t))
    return w0, X, t, names, rng


def _frame(w0, reps):
    df = pd.DataFrame({"weight": w0})
    for i, w in enumerate(reps):
        df[f"rep{i}"] = w
    return df


def test_replicates_equal_to_the_main_weight_reproduce_the_main_rake(problem):
    w0, X, t, names, _ = problem
    df = _frame(w0, [w0, w0])
    main = calibrate(w0, X, t, names=names, bounds=cal.DEFAULT_BOUNDS)
    assert main.exact
    rep = cal.calibrate_act24_replicates(df, main, replicate_cols=("rep0", "rep1"))
    assert rep.ratios.shape == (N, 2)
    np.testing.assert_allclose(rep.ratios, 1.0, atol=1e-9)
    assert rep.table["exact"].all()


def test_a_replicates_raked_margins_hit_the_targets(problem):
    w0, X, t, names, rng = problem
    # Replicates in the shape of SDR's: each unit's weight moved by up to +-50%.
    reps = [w0 * rng.choice([0.5, 1.0, 1.5], N) for _ in range(3)]
    df = _frame(w0, reps)
    main = calibrate(w0, X, t, names=names, bounds=cal.DEFAULT_BOUNDS)
    rep = cal.calibrate_act24_replicates(df, main, replicate_cols=("rep0", "rep1", "rep2"))
    raked_main = w0 * main.ratios
    for k, wk in enumerate(reps):
        raked_k = rep.ratios[:, k] * raked_main
        np.testing.assert_allclose(raked_k @ X, t, rtol=1e-5)          # the same targets as the main weight
        r = raked_k / wk
        assert r.min() >= cal.DEFAULT_BOUNDS[0] - 1e-9 and r.max() <= cal.DEFAULT_BOUNDS[1] + 1e-9
    assert not np.allclose(rep.ratios, 1.0)                              # and they are not the main weight
    s = rep.summary()
    assert s["n_replicates"] == 3 and s["n_exact"] == 3 and s["worst_margin_error"] < 1e-5


def test_a_total_the_rake_pins_has_almost_no_variance_across_replicates(problem):
    """The point of raking per replicate: the targeted count's replicate totals sit on the target, where scoring
    the uncalibrated replicate weights through the main rake's ratio would not."""
    w0, X, t, names, rng = problem
    reps = [w0 * rng.choice([0.6, 1.0, 1.4], N) for _ in range(4)]
    df = _frame(w0, reps)
    main = calibrate(w0, X, t, names=names, bounds=cal.DEFAULT_BOUNDS)
    rep = cal.calibrate_act24_replicates(df, main, replicate_cols=tuple(f"rep{i}" for i in range(4)))
    raked_main = w0 * main.ratios
    pinned = np.array([(rep.ratios[:, k] * raked_main) @ X[:, 0] for k in range(4)])
    once = np.array([(wk * main.ratios) @ X[:, 0] for wk in reps])      # rake once, score replicates
    assert np.ptp(pinned) < 1e-4 * t[0] < 0.01 * np.ptp(once)


def test_unpositive_main_weights_are_refused(problem):
    w0, X, t, names, _ = problem
    main = calibrate(w0, X, t, names=names)
    df = _frame(w0 * 0.0, [w0])
    with pytest.raises(ValueError, match="positive"):
        cal.calibrate_act24_replicates(df, main, replicate_cols=("rep0",))


def test_a_replicate_that_has_not_converged_stops_the_run_and_a_compromise_is_recorded(problem, monkeypatch):
    w0, X, t, names, rng = problem
    df = _frame(w0, [w0 * rng.choice([0.5, 1.0, 1.5], N) for _ in range(2)])
    main = calibrate(w0, X, t, names=names, bounds=cal.DEFAULT_BOUNDS)
    ok = cal.calibrate_act24_replicates(df, main, replicate_cols=("rep0", "rep1"))
    assert list(ok.table["status"]) == ["converged_exact"] * 2 and ok.summary()["n_not_converged"] == 0

    real = cal.calibrate
    monkeypatch.setattr(cal, "calibrate", lambda *a, **kw: _not_converged(real(*a, **kw)))
    with pytest.raises(RuntimeError, match=r"replicates \[1, 2\] did not converge"):
        cal.calibrate_act24_replicates(df, main, replicate_cols=("rep0", "rep1"))


def _not_converged(res):
    res.status = "not_converged"
    return res


def test_threads_give_the_serial_result_bit_for_bit_and_in_replicate_order(problem):
    w0, X, t, names, rng = problem
    reps = [w0 * rng.choice([0.5, 1.0, 1.5], N) for _ in range(6)]
    df = _frame(w0, reps)
    cols = tuple(f"rep{i}" for i in range(6))
    main = calibrate(w0, X, t, names=names, bounds=cal.DEFAULT_BOUNDS)
    serial = cal.calibrate_act24_replicates(df, main, replicate_cols=cols, threads=1)
    for n in (2, 4, 16):
        threaded = cal.calibrate_act24_replicates(df, main, replicate_cols=cols, threads=n)
        assert threaded.ratios.tobytes() == serial.ratios.tobytes()
        assert list(threaded.table["replicate"]) == [1, 2, 3, 4, 5, 6]
        assert threaded.table["kkt"].to_numpy().tobytes() == serial.table["kkt"].to_numpy().tobytes()


def test_a_failing_replicate_still_raises_with_threads(problem, monkeypatch):
    w0, X, t, names, rng = problem
    df = _frame(w0, [w0 * rng.choice([0.5, 1.0, 1.5], N) for _ in range(2)])
    main = calibrate(w0, X, t, names=names, bounds=cal.DEFAULT_BOUNDS)
    real = cal.calibrate
    monkeypatch.setattr(cal, "calibrate", lambda *a, **kw: _not_converged(real(*a, **kw)))
    with pytest.raises(RuntimeError, match="did not converge"):
        cal.calibrate_act24_replicates(df, main, replicate_cols=("rep0", "rep1"), threads=2)


def test_the_main_solve_converges_by_the_replicate_rule_and_a_stalled_one_raises(problem, monkeypatch):
    w0, X, t, names, _ = problem
    df = pd.DataFrame({"weight": w0})
    _, res = cal.calibrate_act24(df)
    assert res.status in ("converged_exact", "converged_compromise") and res.kkt <= 1e-8

    real = cal.calibrate
    monkeypatch.setattr(cal, "calibrate", lambda *a, **kw: _not_converged(real(*a, **kw)))
    with pytest.raises(RuntimeError, match="did not converge"):
        cal.calibrate_act24(df)
    cal.calibrate_act24(df, converge=False)       # the plain Levenberg-Marquardt stop has no such check
