"""Bounded generalized raking: one calibration that meets every linear target together.

Given base weights ``w0`` and constraints ``sum_i w0_i * r_i * x_ic = t_c`` (a count, a weighted dollar total,
a weighted AGI, ...), find weight ratios ``r_i = w_i / w0_i`` inside ``[lower, upper]`` that meet all of them at
once. This is the calibration estimator of Deville and Särndal (1992) with their bounded ("logit") distance:

    r_i = ( L (U - 1) + U (1 - L) e^{A u_i} ) / ( (U - 1) + (1 - L) e^{A u_i} ),   u_i = x_i . lambda,
    A = (U - L) / ((1 - L)(U - 1)),

so ``r_i = 1`` at ``u = 0`` and ``r_i`` runs from ``L`` to ``U`` as ``u`` runs from minus to plus infinity: every
solution is inside the bounds by construction, and ``lambda`` has one entry per constraint (tens, not tens of
thousands). The system ``f_c(lambda) = sum_i a_ic r_i(lambda) / t_c - 1 = 0`` is solved by Levenberg-Marquardt
on the relative residuals, which is Newton's method with damping.

**When the targets cannot all be met inside the bounds** the same least-squares step returns the ratios that
minimise the sum of squared relative misses (``sum_c w_c (miss_c / t_c)^2``) among all ratios of this form. That is
the documented soft fallback: it is never silent. :class:`CalibrationResult` carries ``exact`` (whether every
target is met to ``tol``), every constraint's residual, and for each constraint the range its value can take
with only the bounds in force (``achievable_low`` / ``achievable_high``), so a target outside its own range
(infeasible alone) is told apart from targets that are each reachable but not together.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

try:  # fixed-order products: bit-identical run to run (packages/units_rs, rust/rake.rs)
    from units_rs import RakeRows as _RsRows
    from units_rs import rake_solve as _rs_solve
except ImportError:  # pragma: no cover - exercised by the fallback test
    _RsRows = _rs_solve = None

_WARNED_BLAS = False

#: Largest KKT violation (see :func:`box_kkt`) at which a solve counts as converged.
KKT_TOL = 1e-8

#: A unit is pinned at a bound only when its gradient (as a cosine, see :func:`box_kkt`) exceeds this. At the optimum
#: the units that are held there have gradients of 1e-6 and more and the others 1e-8 and less (measured on the
#: replicates), so the choice sits in a gap; a unit that is merely at a bound with a gradient of rounding size is free,
#: so that which units are pinned does not depend on how the solver arrived.
PIN_TOL = 1e-9

#: True when the fixed-order Rust products are in use (the solves are then bit-reproducible and release the GIL).
FIXED_ORDER = _RsRows is not None


def _products(Z: np.ndarray, A: np.ndarray):
    """``(Z @ lam, A.T @ r, A.T @ (d[:, None] * Z))`` as three functions.

    With the ``units_rs`` extension the sums run in a fixed order (constant-size row chunks, partials combined in
    index order), so the solve is bit-identical run to run. The nonzero entries are read once, here, so make the products
    once per solve and pass them on (a unit is in about 4 of the 62 Act 24 constraints). Without it they are numpy/BLAS products, whose threaded
    summation order can change between runs: results then agree only to the last digits, and one warning says so.
    """
    global _WARNED_BLAS
    if _RsRows is not None:
        a_ = _RsRows(np.ascontiguousarray(A, dtype=float))
        z_ = a_ if Z is A else _RsRows(np.ascontiguousarray(Z, dtype=float))
        return (lambda lam: z_.matvec(np.ascontiguousarray(lam, dtype=float)),
                lambda r: a_.rmatvec(np.ascontiguousarray(r, dtype=float)),
                lambda d: a_.gram(np.ascontiguousarray(d, dtype=float), z_))
    if not _WARNED_BLAS:
        _WARNED_BLAS = True
        warnings.warn("units_rs is not installed: bounded raking uses BLAS products, so calibrated weights may vary "
                      "in the last digits from run to run (install it: uv pip install ./packages/units_rs)",
                      RuntimeWarning, stacklevel=3)
    return (lambda lam: Z @ lam, lambda r: A.T @ r, lambda d: A.T @ (d[:, None] * Z))


@dataclass
class CalibrationResult:
    """The solved ratios and a full account of how every target came out."""

    ratios: np.ndarray                  # w / w0, one per unit
    exact: bool                         # every target met to ``tol``
    iterations: int
    table: pd.DataFrame                 # one row per constraint: target, value, residual, achievable range
    bounds: tuple[float, float]
    tol: float
    message: str = ""
    dropped: list[str] = field(default_factory=list)   # constraints with no units, left out
    screened: list[str] = field(default_factory=list)  # constraints no weights inside the bounds can meet, left out
    lam: np.ndarray | None = None       # solved multipliers, one per column of X (raw X units; 0 if dropped/screened)
    kkt: float = float("nan")           # KKT violation of the ratios for the bounded least squares: 0 at its optimum
    status: str = ""                    # converged_exact / converged_compromise / not_converged: see :func:`classify`

    @property
    def max_abs_relative_miss(self) -> float:
        return float(self.table["relative_miss"].abs().max())

    def conflicts(self) -> pd.DataFrame:
        """The constraints missed by more than ``tol``, worst first."""
        t = self.table[self.table["relative_miss"].abs() > self.tol]
        return t.reindex(t["relative_miss"].abs().sort_values(ascending=False).index)

    def effective_sample_size(self, w0) -> float:
        w = np.asarray(w0, dtype=float) * self.ratios
        return float(w.sum() ** 2 / (w ** 2).sum())

    def ratio_summary(self) -> dict[str, float]:
        r = self.ratios
        q = np.percentile(r, [1, 5, 25, 50, 75, 95, 99])
        lo, hi = self.bounds
        return {"min": float(r.min()), "p1": float(q[0]), "p5": float(q[1]), "p25": float(q[2]),
                "median": float(q[3]), "p75": float(q[4]), "p95": float(q[5]), "p99": float(q[6]),
                "max": float(r.max()), "share_at_lower": float(np.mean(r <= lo * (1 + 1e-6))),
                "share_at_upper": float(np.mean(r >= hi * (1 - 1e-6)))}


def _ratio_fn(lower: float, upper: float):
    """The bounded raking map ``u -> r`` and its derivative (numerically stable form)."""
    A = (upper - lower) / ((1.0 - lower) * (upper - 1.0))

    def r_of(u):
        # r = (L(U-1) + U(1-L) e) / ((U-1) + (1-L) e), e = exp(A u); written with a logistic to avoid overflow
        z = np.clip(A * u, -700.0, 700.0)
        s = 1.0 / (1.0 + np.exp(-z))                      # logistic(A u)
        # e/(c + k e) with c = U-1, k = 1-L :  = s / (c (1 - s) + k s)   [divide top and bottom by (1 + e)]
        c, k = upper - 1.0, 1.0 - lower
        denom = c * (1.0 - s) + k * s
        num = lower * c * (1.0 - s) + upper * k * s
        return num / denom

    def dr_du(u):
        z = np.clip(A * u, -700.0, 700.0)
        s = 1.0 / (1.0 + np.exp(-z))
        c, k = upper - 1.0, 1.0 - lower
        denom = c * (1.0 - s) + k * s
        num = lower * c * (1.0 - s) + upper * k * s
        # d/ds (num/denom) * ds/du, ds/du = A s (1 - s)
        dnum = -lower * c + upper * k
        ddenom = -c + k
        return (dnum * denom - num * ddenom) / denom ** 2 * A * s * (1.0 - s)

    return r_of, dr_du


def calibrate(w0, X, targets, *, names=None, bounds=(0.2, 5.0), tol: float = 1e-6, max_nfev: int = 400,
              importance=None, screen: bool = True, ridge: float = 0.0, start=None,
              converge: bool = False, kkt_tol: float = KKT_TOL) -> CalibrationResult:
    """Solve ``sum_i w0_i r_i X[i, c] = targets[c]`` for every constraint ``c`` with ``r`` inside ``bounds``.

    ``X``: (n units, m constraints), the value each unit contributes to each constraint per unit of weight (an
    indicator for a count, ``tax`` times an indicator for a tax total, ...). ``targets``: length m. ``tol``:
    the relative miss under which a target counts as met. ``importance``: optional per-constraint weights on the
    squared relative misses in the soft case (all 1 by default). Constraints with no unit that contributes
    (``X[:, c]`` all zero) are dropped and listed in ``dropped``. ``screen``: a constraint whose target lies
    outside the range its own units can reach inside the bounds (``alone_feasible`` False) cannot be met by any
    weights; chasing it would only pull the others off their targets, so it is left out of the solve, listed in
    ``screened`` and reported at the value the other constraints leave it. ``ridge``: when positive, the squared
    relative misses are minimised together with ``ridge * |lambda|^2`` (ridge calibration), which keeps the ratios
    near 1 unless the targets need them elsewhere; ``0`` is the exact solve, whose limit this is as ``ridge`` falls.
    Use it when the exact solve cannot meet every target: it never reports a miss as a hit.
    ``start``: multipliers to start from (``CalibrationResult.lam`` of another solve of the same constraints). Warm
    starts from a solve whose multipliers have run off to the saturated end (a compromise solve) mostly stall; see
    ``converge`` for what replicate solves use. ``converge``: after the Levenberg-Marquardt solve, finish in the space
    of the ratios themselves (:func:`_canonical`): the same least-squares problem is convex there, so the optimum is
    reached from any starting ratios, whereas in ``lambda`` it has flat directions and traps. When the targets are
    infeasible together, the units the conflict pushes against the bounds are pinned there and the rest are raked to
    the targets the conflict leaves; the result then depends on the weights and targets only, not on the solver or its
    path. The result's ``status`` says what was reached: see :func:`classify`.
    """
    lower, upper = float(bounds[0]), float(bounds[1])
    if not (0 < lower < 1 < upper):
        raise ValueError(f"bounds must satisfy 0 < lower < 1 < upper, got {bounds}")
    w0 = np.asarray(w0, dtype=float)
    X = np.asarray(X, dtype=float)
    t = np.asarray(targets, dtype=float)
    n, m = X.shape
    names = list(names) if names is not None else [f"c{j}" for j in range(m)]
    imp = np.ones(m) if importance is None else np.asarray(importance, dtype=float)

    keep = np.abs(X).sum(axis=0) > 0
    dropped = [names[j] for j in range(m) if not keep[j]]
    X, t, imp = X[:, keep], t[keep], imp[keep]
    kept_names = [names[j] for j in range(m) if keep[j]]
    if (np.abs(t) < 1e-12).any():
        raise ValueError("a target of zero has no relative miss; drop it or give it a floor")
    contrib_all = w0[:, None] * X
    low_all = np.where(contrib_all > 0, contrib_all * lower, contrib_all * upper).sum(axis=0)
    high_all = np.where(contrib_all > 0, contrib_all * upper, contrib_all * lower).sum(axis=0)
    slack = 1e-9 * np.abs(t)
    alone = (t >= low_all - slack) & (t <= high_all + slack)
    solve_cols = alone if screen else np.ones(len(t), dtype=bool)
    screened = [kept_names[j] for j in range(len(t)) if not solve_cols[j]]
    full_X, full_t = X, t
    X, t, imp = X[:, solve_cols], t[solve_cols], imp[solve_cols]

    A = w0[:, None] * X / t[None, :]                 # relative contribution: sum_i A_ic r_i = 1 when met
    scale = np.sqrt((X ** 2 * w0[:, None]).sum(axis=0) / w0.sum())
    scale[scale == 0] = 1.0
    Z = X / scale[None, :]                            # u_i = Z_i . lambda, columns on a common scale
    sw = np.sqrt(imp)
    lam0 = None
    if start is not None:
        lam0 = np.asarray(start, dtype=float)[keep][solve_cols] * scale   # raw multipliers -> this solve's scaling

    x_, r, nfev, message = _lm_solve(Z, A, sw, lower, upper, max_nfev, lam0, ridge)
    lam = _raw_lam(x_, scale, keep, solve_cols)
    if converge and ridge <= 0:
        r, extra, note = _canonical(Z, A, sw, r, lower, upper, max_nfev, kkt_tol)
        nfev, message = nfev + extra, f"{message} | {note}"
    kkt = box_kkt(A, sw, r, lower, upper) if ridge <= 0 else float("nan")
    return _finish(r, nfev, message, w0, full_X, full_t, kept_names, low_all, high_all, alone, solve_cols, dropped,
                   screened, lower, upper, tol, kkt, lam, kkt_tol)


def _lm_solve(Z, A, sw, lower, upper, max_nfev, lam0, ridge):
    """Levenberg-Marquardt on ``sw (A' r(Z lam) - 1) = 0``: ``(lam, r, nfev, message)``. Rust (MINPACK port) if present."""
    if _rs_solve is not None and ridge <= 0:
        # the whole Levenberg-Marquardt solve in Rust (MINPACK lmder ported): scipy's lm step is not reproducible
        Zc, Ac = np.ascontiguousarray(Z, dtype=float), np.ascontiguousarray(A, dtype=float)
        x_, r, nfev, info = _rs_solve(Zc, Ac, np.ascontiguousarray(sw, dtype=float), lower, upper, int(max_nfev),
                                      x0=None if lam0 is None else np.ascontiguousarray(lam0, dtype=float))
        return x_, r, int(nfev), _LM_MESSAGES.get(info, f"lm status {info}")
    r_of, dr_du = _ratio_fn(lower, upper)
    sq = np.sqrt(ridge)
    zdot, atr, gram = _products(Z, A)

    def resid(lam):
        f = sw * (atr(r_of(zdot(lam))) - 1.0)
        return np.concatenate([f, sq * lam]) if ridge > 0 else f

    def jac(lam):
        J = sw[:, None] * gram(dr_du(zdot(lam)))
        return np.vstack([J, sq * np.eye(len(lam))]) if ridge > 0 else J

    sol = least_squares(resid, np.zeros(Z.shape[1]) if lam0 is None else lam0, jac=jac,
                        method="lm" if ridge <= 0 else "trf", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=max_nfev)
    return sol.x, r_of(zdot(sol.x)), int(sol.nfev), str(sol.message)


#: Convergence is judged on the ratios, not on ``lambda``: the squared relative misses are convex in ``r`` but not in
#: ``lambda``, and at a saturated ``lambda`` (ratios pinned at a bound) the Jacobian is nearly zero, so a stalled
#: iterate looks stationary in ``lambda`` while still being far from the optimum. The measure is the Karush-Kuhn-Tucker
#: violation of ``min_r |sw (A' r - 1)|^2`` over ``lower <= r <= upper``: the largest projected gradient entry, as a
#: cosine (divided by the unit's row norm and by the size of the multiplier vector). It is 0 at an optimum.


def _row_norms(A) -> np.ndarray:
    an = np.linalg.norm(A, axis=1)
    an[an == 0] = 1.0
    return an


def box_kkt(A, sw, r, lower, upper, *, products=None, row_norms=None) -> float:
    """KKT violation of ``r`` for the bounded least squares ``min |sw (A' r - 1)|^2`` (see ``KKT_TOL``).

    ``products`` (``_products(A, A)``) and ``row_norms`` (``_row_norms(A)``): pass them when calling repeatedly.
    """
    matvec, rmatvec, _ = _products(A, A) if products is None else products
    mu = sw * (sw * (rmatvec(r) - 1.0))
    mn = float(np.linalg.norm(mu))
    if mn == 0.0:
        return 0.0
    g = matvec(mu)
    pg = np.where((r <= lower) & (g > 0), 0.0, np.where((r >= upper) & (g < 0), 0.0, g))
    an = _row_norms(A) if row_norms is None else row_norms
    return float(np.max(np.abs(pg) / an) / mn)


def _project_newton(A, sw, r0, lower, upper, maxit=5000, kkt_tol=1e-12, *, products=None, row_norms=None):
    """Active-set Gauss-Newton on ``min |sw (A' r - 1)|^2`` over the box, from ``r0``; ``(r, iterations)``.

    The free units are those inside the bounds and those at one with the gradient pointing inward. Each step moves
    them by ``A_F v``, ``v`` the least-squares fix of the residual (for a convex quadratic, one step reaches the
    optimum of that subspace), stopped at the first bound a free unit meets (ratio test, so the objective falls
    along the whole step with no function evaluations to be lost in rounding), and repeats until the KKT violation
    is below ``kkt_tol``. Every sum goes through the fixed-order products.

    ``v`` comes from ``G = A_F' A_F``, whose rounding hides any direction the free units span with a relative size
    under about 1e-7, since ``G`` holds its square. That happens when all but one free unit of an income class owe the
    same tax, and that one, a record of small weight, nearly the same. The full step then leaves its gradient where it
    was, so a second full step that does not lower the KKT violation is replaced by :func:`_hidden_direction`'s.
    """
    products = _products(A, A) if products is None else products
    row_norms = _row_norms(A) if row_norms is None else row_norms
    matvec, rmatvec, gram = products
    r = np.clip(r0, lower, upper)
    after_full_step = np.inf                                # the KKT violation the last full step started from
    for it in range(maxit):
        f = sw * (rmatvec(r) - 1.0)
        g = matvec(sw * f)
        kkt = box_kkt(A, sw, r, lower, upper, products=products, row_norms=row_norms)
        if kkt <= kkt_tol:
            return r, it
        # with every target met, f is rounding and its cosine says nothing: only a real miss can stall
        stalled = kkt > 0.1 * after_full_step and kkt > KKT_TOL and float(np.abs(f).max()) > 1e-10
        free = ((r > lower) & (r < upper)) | ((r <= lower) & (g < 0)) | ((r >= upper) & (g > 0))
        while True:
            G = gram(free.astype(float))
            dg = np.sqrt(np.maximum(np.diag(G), 0.0))
            dg[dg == 0] = 1.0                               # equilibrate: the columns span many orders of magnitude
            if stalled:
                step = _hidden_direction(free, f, g, sw, G, dg, matvec, rmatvec)
            else:
                v = np.linalg.lstsq(sw[:, None] * G / dg[None, :], -sw * f, rcond=1e-14)[0] / dg
                step = free * matvec(v)
            outward = free & (((r <= lower) & (step < 0)) | ((r >= upper) & (step > 0)))
            if not outward.any():
                break
            free = free & ~outward                          # a unit at a bound the step would cross stays there
        with np.errstate(divide="ignore", invalid="ignore"):
            room = np.where(step > 0, (upper - r) / step, np.where(step < 0, (lower - r) / step, np.inf))
        alpha = min(1.0, float(room[free].min()) if free.any() else 0.0)
        if alpha <= 0.0:
            return r, it                                    # blocked at once: nothing left to move
        after_full_step = kkt if alpha == 1.0 and not stalled else np.inf
        r = np.clip(r + alpha * step, lower, upper)
    return r, maxit


def _hidden_direction(free, f, g, sw, G, dg, matvec, rmatvec):
    """The step along the free units' descent direction that ``G`` cannot resolve (see :func:`_project_newton`).

    It is the free gradient less its part in the directions ``G`` does resolve, so it leaves those fitted values alone.
    Its own effect ``q`` is computed from the rows, not from ``G``, so it is accurate where ``G`` is not. The length is
    the exact minimum of the objective along it.
    """
    d = free * -g
    for _ in range(2):                                      # twice: the first pass leaves its own rounding
        v = np.linalg.lstsq(G / dg[:, None] / dg[None, :], rmatvec(d) / dg, rcond=1e-11)[0] / dg
        d = d - free * matvec(v)
    q = sw * rmatvec(d)
    qq = float(q @ q)
    return d * max(0.0, -float(f @ q) / qq) if qq > 0 else 0.0 * d


def _canonical(Z, A, sw, r0, lower, upper, max_nfev, kkt_tol):
    """Finish a solve in ratio space; ``(r, extra iterations, note)``. See ``calibrate(converge=True)``.

    1. Projected Newton to the least-squares optimum (the fitted constraint values are unique there).
    2. Targets all met: done. Otherwise ``mu = sw^2 (A' r - 1)`` is nonzero: the units the optimum holds at a bound
       with the gradient ``A mu`` pushing them against it are pinned there; the rest have ``A mu = 0``.
    3. The rest are raked (ordinary exact bounded raking, unique solution) to what the pinned units leave of each
       target. This picks one point of the optimal set deterministically, the one nearest ``r = 1`` in the raking
       distance, where the set of ratios with the same fitted values is otherwise large (here 38,000 free units).
    """
    products, an = _products(A, A), _row_norms(A)
    r, its = _project_newton(A, sw, r0, lower, upper, products=products, row_norms=an)
    matvec, rmatvec, _ = products
    y = rmatvec(r)                                          # the optimum's fitted constraint values (unique)
    mu = sw * (sw * (y - 1.0))
    if float(np.linalg.norm(mu)) == 0.0:
        return r, its, f"projected Newton {its} it"
    g = matvec(mu)
    push = np.abs(g) > PIN_TOL * an * np.linalg.norm(mu)             # a gradient well above rounding noise
    pinned = push & (((r <= lower) & (g > 0)) | ((r >= upper) & (g < 0)))   # at a bound, and it keeps them there
    r_pin = np.where(r <= lower, lower, upper)
    left = y - rmatvec(np.where(pinned, r_pin, 0.0))       # what the free units must supply of each fitted value
    free = ~pinned
    if not free.any() or (left <= 1e-9).any():
        return r, its, f"projected Newton {its} it (no free set to rake: ratios not unique)"
    A2 = np.ascontiguousarray(A[free] / left[None, :])
    _, rf, nfev, msg = _lm_solve(np.ascontiguousarray(Z[free]), A2, np.ones(A.shape[1]), lower, upper, 10 * max_nfev, None, 0.0)
    out = np.where(pinned, r_pin, 0.0)
    out[free] = rf
    return out, its + nfev, f"projected Newton {its} it, {int(pinned.sum())} pinned, {int(free.sum())} raked ({msg[:30]})"


CONVERGED_EXACT = "converged_exact"            # every solved target met to ``tol``
CONVERGED_COMPROMISE = "converged_compromise"  # least-squares optimum reached, some target missed: targets conflict
NOT_CONVERGED = "not_converged"                # not at a least-squares optimum: do not publish what depends on it


def classify(*, exact: bool, kkt: float, kkt_tol: float = KKT_TOL) -> str:
    """``converged_exact``, ``converged_compromise`` or ``not_converged``.

    Whether the targets are met and whether the solver converged are different questions. The targets can be jointly
    infeasible inside the bounds (a count of a few hundred joint returns against ratios held to ``[0.2, 5]``); the
    least-squares optimum is then a compromise that misses some of them, and it is as well defined as an exact
    solution. ``not_converged`` is the only status whose ratios can depend on the solver path.
    """
    if exact:
        return CONVERGED_EXACT
    return CONVERGED_COMPROMISE if kkt <= kkt_tol else NOT_CONVERGED


def _raw_lam(lam_scaled, scale, keep, solve_cols):
    """Multipliers in raw ``X`` units over the original constraints (0 for dropped and screened ones)."""
    kept = np.zeros(int(keep.sum()))
    kept[solve_cols] = np.asarray(lam_scaled) / scale
    out = np.zeros(len(keep))
    out[keep] = kept
    return out


_LM_MESSAGES = {1: "Both actual and predicted relative reductions in the sum of squares are at most ftol.",
                2: "Relative error between two consecutive iterates is at most xtol.",
                3: "Both ftol and xtol termination conditions are satisfied.",
                4: "fvec is orthogonal to the columns of the Jacobian to machine precision.",
                5: "Number of calls to function has reached maxfev.",
                6: "ftol is too small: no further reduction in the sum of squares is possible.",
                7: "xtol is too small: no further improvement in the approximate solution x is possible.",
                8: "gtol is too small: fvec is orthogonal to the columns of the Jacobian to machine precision."}


def _finish(r, nfev, message, w0, full_X, full_t, kept_names, low_all, high_all, alone, solve_cols, dropped, screened,
            lower, upper, tol, kkt, lam, kkt_tol):
    value = ((w0[:, None] * full_X) * r[:, None]).sum(axis=0)       # every constraint's value, solved or not
    table = pd.DataFrame({"constraint": kept_names, "target": full_t, "value": value,
                          "relative_miss": value / full_t - 1.0, "achievable_low": low_all,
                          "achievable_high": high_all, "alone_feasible": alone, "in_solve": solve_cols})
    solved_miss = np.abs(table.loc[table["in_solve"], "relative_miss"]).max() if solve_cols.any() else 0.0
    exact = bool(solved_miss <= tol and not screened)
    status = classify(exact=exact, kkt=kkt, kkt_tol=kkt_tol)
    return CalibrationResult(ratios=r, exact=exact, iterations=int(nfev), table=table,
                             bounds=(lower, upper), tol=tol, message=message, dropped=dropped,
                             screened=screened, lam=lam, kkt=kkt, status=status)
