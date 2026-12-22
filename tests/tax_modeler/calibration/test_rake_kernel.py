"""The fixed-order Rust products behind bounded raking (packages/units_rs, rust/rake.rs): same bytes whatever the
thread count, and the same numbers as numpy to rounding.

Without the ``units_rs`` extension this file is not collected, unless ``CF_REQUIRE_RUST=1`` (``tests/tax_modeler/conftest.py``).
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
import units_rs
from tax_modeler.calibration import bounded_raking

# not a multiple of the chunk size, and more than a few chunks
N, M = 3 * units_rs.RAKE_CHUNK * 4 + 77, 23


def _arrays(seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, M)) * rng.lognormal(0, 2, size=(1, M))
    Z = rng.normal(size=(N, M))
    return A, Z, rng.normal(size=M), rng.uniform(0, 1, N), rng.normal(size=N)


def test_kernel_matches_numpy_within_1e_12():
    A, Z, lam, d, r = _arrays()
    for got, want in [(units_rs.rake_matvec(Z, lam), Z @ lam),
                      (units_rs.rake_rmatvec(A, r), A.T @ r),
                      (units_rs.rake_gram(A, d, Z), A.T @ (d[:, None] * Z))]:
        assert np.max(np.abs(got - want)) <= 1e-12 * np.max(np.abs(want))


_SCRIPT = textwrap.dedent("""
    import hashlib, sys, numpy as np, units_rs
    rng = np.random.default_rng(0)
    n, m = {n}, {m}
    A = rng.normal(size=(n, m)) * rng.lognormal(0, 2, size=(1, m)); Z = rng.normal(size=(n, m))
    lam = rng.normal(size=m); d = rng.uniform(0, 1, n); r = rng.normal(size=n)
    h = hashlib.sha256()
    w0 = rng.uniform(50, 150, n); g = rng.integers(0, 4, n)
    X = np.column_stack([(g == k) for k in range(4)] + [rng.lognormal(3, 1, n)]).astype(float)
    t = (w0[:, None] * X).sum(0) * np.array([1.1, 0.9, 1.05, 0.95, 1.0])
    Aa = np.ascontiguousarray(w0[:, None] * X / t); Zz = np.ascontiguousarray(X / X.std(0))
    for _ in range(2):
        x, r, nfev, info = units_rs.rake_solve(Zz, Aa, np.ones(5), 0.2, 5.0, 400)
        h.update(x.tobytes()); h.update(r.tobytes()); h.update(str(nfev).encode())
    for _ in range(3):
        for x in (units_rs.rake_matvec(Z, lam), units_rs.rake_rmatvec(A, r), units_rs.rake_gram(A, d, Z)):
            h.update(x.tobytes())
    print(h.hexdigest())
""").format(n=N, m=M)


def test_kernel_bytes_do_not_depend_on_the_thread_count():
    import os

    digests = set()
    for threads in ("1", "2", "3", "8"):
        env = {**os.environ, "RAYON_NUM_THREADS": threads}
        out = subprocess.run([sys.executable, "-I", "-c", _SCRIPT], env=env, capture_output=True, text=True, check=True)
        digests.add(out.stdout.strip())
    assert len(digests) == 1


def test_calibrate_is_bytewise_repeatable_and_uses_the_kernel():
    rng = np.random.default_rng(3)
    n = 5000
    w0 = rng.uniform(50, 150, n)
    g = rng.integers(0, 4, n)
    X = np.column_stack([(g == k) for k in range(4)] + [rng.lognormal(3, 1, n)]).astype(float)
    t = (w0[:, None] * X).sum(0) * np.array([1.1, 0.9, 1.05, 0.95, 1.0])
    assert bounded_raking.FIXED_ORDER
    a = bounded_raking.calibrate(w0, X, t).ratios
    b = bounded_raking.calibrate(w0.copy(), X.copy(), t.copy()).ratios
    assert a.tobytes() == b.tobytes()


def test_without_the_extension_calibrate_falls_back_to_blas_with_one_warning(monkeypatch):
    rng = np.random.default_rng(4)
    n = 800
    w0 = rng.uniform(50, 150, n)
    X = np.column_stack([np.ones(n), rng.lognormal(3, 1, n)])
    t = (w0[:, None] * X).sum(0) * np.array([1.05, 0.97])
    want = bounded_raking.calibrate(w0, X, t).ratios
    monkeypatch.setattr(bounded_raking, "_rs_solve", None)
    monkeypatch.setattr(bounded_raking, "_RsRows", None)
    monkeypatch.setattr(bounded_raking, "_WARNED_BLAS", False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = bounded_raking.calibrate(w0, X, t).ratios
        bounded_raking.calibrate(w0, X, t)
    assert len([c for c in caught if "last digits" in str(c.message)]) == 1
    np.testing.assert_allclose(got, want, rtol=1e-8)


def test_rust_lm_solve_agrees_with_scipy_on_a_feasible_problem(monkeypatch):
    from scipy.optimize import least_squares  # noqa: F401  (the fallback path below uses it)

    rng = np.random.default_rng(5)
    n = 3000
    w0 = rng.uniform(50, 150, n)
    g = rng.integers(0, 4, n)
    X = np.column_stack([(g == k) for k in range(4)] + [rng.lognormal(3, 1, n)]).astype(float)
    t = (w0[:, None] * X).sum(0) * np.array([1.1, 0.9, 1.05, 0.95, 1.0])
    rust = bounded_raking.calibrate(w0, X, t)
    monkeypatch.setattr(bounded_raking, "_rs_solve", None)
    monkeypatch.setattr(bounded_raking, "_RsRows", None)
    monkeypatch.setattr(bounded_raking, "_WARNED_BLAS", True)
    scipy_ = bounded_raking.calibrate(w0, X, t)
    assert rust.exact and scipy_.exact
    np.testing.assert_allclose(rust.ratios, scipy_.ratios, rtol=1e-8)


def _conflicting(n=4000, seed=11):
    rng = np.random.default_rng(seed)
    w0 = rng.uniform(50, 150, n)
    g = rng.integers(0, 4, n)
    X = np.column_stack([g == 0, g == 1, (g == 0) | (g == 1), g == 2, rng.lognormal(3, 1, n)]).astype(float)
    return w0, X, (w0[:, None] * X).sum(0) * np.array([1.0, 1.0, 2.4, 1.0, 1.0])


def test_converged_compromise_is_bytewise_repeatable_and_agrees_with_scipy(monkeypatch):
    """Targets in conflict: the converged ratios do not depend on the solver (Rust or scipy) and repeat exactly."""
    w0, X, t = _conflicting()
    a = bounded_raking.calibrate(w0, X, t, converge=True)
    b = bounded_raking.calibrate(w0.copy(), X.copy(), t.copy(), converge=True)
    assert a.status == "converged_compromise" and a.ratios.tobytes() == b.ratios.tobytes()
    monkeypatch.setattr(bounded_raking, "_rs_solve", None)
    monkeypatch.setattr(bounded_raking, "_RsRows", None)
    monkeypatch.setattr(bounded_raking, "_WARNED_BLAS", True)
    c = bounded_raking.calibrate(w0, X, t, converge=True)
    assert c.status == "converged_compromise"
    np.testing.assert_allclose(a.ratios, c.ratios, rtol=1e-8)


def test_rake_solve_warm_start_and_length_check():
    w0, X, t = _conflicting()
    Z, A = np.ascontiguousarray(X / X.std(0)), np.ascontiguousarray(w0[:, None] * X / t)
    x, r, n, info = units_rs.rake_solve(Z, A, np.ones(5), 0.2, 5.0, 400)
    x2, r2, n2, info2 = units_rs.rake_solve(Z, A, np.ones(5), 0.2, 5.0, 400, x0=x)
    # one evaluation from the solution itself returns it: the start is used (zeros would give the starting ratios 1)
    r3 = units_rs.rake_solve(Z, A, np.ones(5), 0.2, 5.0, 1, x0=x)[1]
    np.testing.assert_allclose(r3, r, rtol=1e-9)
    np.testing.assert_allclose(r2, r, rtol=1e-6)
    with pytest.raises(ValueError):
        units_rs.rake_solve(Z, A, np.ones(5), 0.2, 5.0, 400, x0=np.zeros(3))


def test_leaving_out_the_zeros_does_not_change_a_byte():
    """The kernel sums nonzero entries only; the reference below adds every entry, zeros included, in the same order."""
    chunk, n, m = units_rs.RAKE_CHUNK, 2 * units_rs.RAKE_CHUNK + 19, 9
    rng = np.random.default_rng(5)
    A = rng.lognormal(0, 3, size=(n, m)) * rng.choice([0.0, -0.0, 1.0, -1.0], size=(n, m), p=[0.5, 0.2, 0.2, 0.1])
    A[7] = 0.0                                                       # a unit in no constraint
    A[:, 4] = 0.0                                                    # a constraint with no unit
    Z = A / rng.lognormal(0, 1, size=m)
    lam, r = rng.normal(size=m), rng.normal(size=n)
    d = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(0, 1, n))      # units held at a bound have derivative 0

    want_mv = np.zeros(n)
    for j in range(m):
        want_mv += Z[:, j] * lam[j]
    want_rmv, want_gram = np.zeros(m), np.zeros((m, m))
    for lo in range(0, n, chunk):
        p, g = np.zeros(m), np.zeros((m, m))
        for i in range(lo, min(lo + chunk, n)):
            p += A[i] * r[i]
            g += (A[i] * d[i])[:, None] * Z[i][None, :]
        want_rmv += p
        want_gram += g

    a, z = units_rs.RakeRows(A), units_rs.RakeRows(Z)
    for got in ((units_rs.rake_matvec(Z, lam), units_rs.rake_rmatvec(A, r), units_rs.rake_gram(A, d, Z)),
                (z.matvec(lam), a.rmatvec(r), a.gram(d, z))):
        for x, want in zip(got, (want_mv, want_rmv, want_gram), strict=True):
            assert x.tobytes() == want.tobytes()


def test_rake_rows_refuses_mismatched_lengths():
    a = units_rs.RakeRows(np.ones((5, 3)))
    for call in (lambda: a.matvec(np.ones(5)), lambda: a.rmatvec(np.ones(3)), lambda: a.gram(np.ones(4), a),
                 lambda: a.gram(np.ones(5), units_rs.RakeRows(np.ones((5, 2))))):
        with pytest.raises(ValueError):
            call()
