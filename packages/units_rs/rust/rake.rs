//! Fixed-order linear algebra for `tax_modeler.calibration.bounded_raking`.
//!
//! The raking solve calls three products tens of thousands of times: `Z @ lam`, `A.T @ r` and
//! `A.T @ (d[:, None] * Z)`. Through a threaded BLAS (Accelerate) the sums are split and combined in an order that
//! can change from run to run, which moves the last bits of the solution. Here the order is part of the definition:
//!
//! * rows are cut into chunks of the constant [`CHUNK`] rows (never derived from the thread count);
//! * inside a chunk, rows are added one after another in index order;
//! * the chunk partials are combined in chunk-index order, on one thread.
//!
//! Rayon only decides which thread computes which chunk, so the result cannot depend on scheduling or on
//! `RAYON_NUM_THREADS`. Everything is f64; Rust does not contract `a * b + c` into an fma, so the result is also the
//! same on every CPU.

use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::lm::{lmder, System};

/// Rows per chunk. A constant on purpose: changing it changes the bits of every result.
pub const CHUNK: usize = 256;

fn contiguous<'a>(a: &'a PyReadonlyArray2<'_, f64>, what: &str) -> PyResult<&'a [f64]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be a C-contiguous float64 array")))
}

/// `out[i] = sum_j z[i, j] * lam[j]`, summed over j in index order.
pub fn matvec_into(z: &[f64], m: usize, lam: &[f64], out: &mut [f64]) {
    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, o)| {
        for (k, slot) in o.iter_mut().enumerate() {
            let row = &z[(ci * CHUNK + k) * m..(ci * CHUNK + k + 1) * m];
            let mut s = 0.0f64;
            for j in 0..m {
                s += row[j] * lam[j];
            }
            *slot = s;
        }
    });
}

/// `out[c] = sum_i a[i, c] * r[i]`: per-chunk partial vectors, combined in chunk order.
pub fn rmatvec(a: &[f64], m: usize, r: &[f64]) -> Vec<f64> {
    let n = r.len();
    let partials: Vec<Vec<f64>> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(|ci| {
            let (lo, hi) = (ci * CHUNK, ((ci + 1) * CHUNK).min(n));
            let mut p = vec![0.0f64; m];
            for i in lo..hi {
                let ri = r[i];
                let row = &a[i * m..(i + 1) * m];
                for c in 0..m {
                    p[c] += row[c] * ri;
                }
            }
            p
        })
        .collect();
    let mut out = vec![0.0f64; m];
    for p in &partials {
        for c in 0..m {
            out[c] += p[c];
        }
    }
    out
}

/// `G[c, k] = sum_i a[i, c] * d[i] * z[i, k]` (m x m, row-major): per-chunk partial matrices, combined in chunk order.
/// Each row adds the rank-one update `(a_i * d_i) z_i^T`; the inner loop runs over k, contiguous in both `z` and `G`.
pub fn gram(a: &[f64], d: &[f64], z: &[f64], m: usize) -> Vec<f64> {
    let n = d.len();
    let partials: Vec<Vec<f64>> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(|ci| {
            let (lo, hi) = (ci * CHUNK, ((ci + 1) * CHUNK).min(n));
            let mut g = vec![0.0f64; m * m];
            for i in lo..hi {
                let di = d[i];
                let ar = &a[i * m..(i + 1) * m];
                let zr = &z[i * m..(i + 1) * m];
                for c in 0..m {
                    let coef = ar[c] * di;
                    let gr = &mut g[c * m..(c + 1) * m];
                    for k in 0..m {
                        gr[k] += coef * zr[k];
                    }
                }
            }
            g
        })
        .collect();
    let mut out = vec![0.0f64; m * m];
    for p in &partials {
        for (o, x) in out.iter_mut().zip(p) {
            *o += *x;
        }
    }
    out
}

#[pyfunction]
fn rake_matvec<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    lam: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let (n, m) = (z.shape()[0], z.shape()[1]);
    let zs = contiguous(&z, "z")?;
    let ls = lam.as_slice().map_err(|_| PyValueError::new_err("lam must be contiguous"))?;
    if ls.len() != m {
        return Err(PyValueError::new_err("lam length must equal the columns of z"));
    }
    let mut out = vec![0.0f64; n];
    py.detach(|| matvec_into(zs, m, ls, &mut out));
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
fn rake_rmatvec<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    r: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let (n, m) = (a.shape()[0], a.shape()[1]);
    let as_ = contiguous(&a, "a")?;
    let rs = r.as_slice().map_err(|_| PyValueError::new_err("r must be contiguous"))?;
    if rs.len() != n {
        return Err(PyValueError::new_err("r length must equal the rows of a"));
    }
    let out = py.detach(|| rmatvec(as_, m, rs));
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
fn rake_gram<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    z: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
    let (n, m) = (a.shape()[0], a.shape()[1]);
    if z.shape()[0] != n || z.shape()[1] != m || d.len() != n {
        return Err(PyValueError::new_err("a and z must be n x m and d length n"));
    }
    let as_ = contiguous(&a, "a")?;
    let zs = contiguous(&z, "z")?;
    let ds = d.as_slice().map_err(|_| PyValueError::new_err("d must be contiguous"))?;
    let out = py.detach(|| gram(as_, ds, zs, m));
    Ok(Array2::from_shape_vec((m, m), out).unwrap().into_pyarray(py))
}


/// The bounded raking map `u -> r` and its derivative (the numerically stable form of `bounded_raking._ratio_fn`).
struct Ratio {
    a: f64,
    lower: f64,
    upper: f64,
}

impl Ratio {
    fn new(lower: f64, upper: f64) -> Self {
        Ratio { a: (upper - lower) / ((1.0 - lower) * (upper - 1.0)), lower, upper }
    }
    #[inline]
    fn parts(&self, u: f64) -> (f64, f64, f64, f64) {
        let z = (self.a * u).clamp(-700.0, 700.0);
        let s = 1.0 / (1.0 + (-z).exp());
        let (c, k) = (self.upper - 1.0, 1.0 - self.lower);
        let denom = c * (1.0 - s) + k * s;
        let num = self.lower * c * (1.0 - s) + self.upper * k * s;
        (s, denom, num, k)
    }
    #[inline]
    fn r(&self, u: f64) -> f64 {
        let (_, denom, num, _) = self.parts(u);
        num / denom
    }
    #[inline]
    fn dr(&self, u: f64) -> f64 {
        let (s, denom, num, _) = self.parts(u);
        let (c, k) = (self.upper - 1.0, 1.0 - self.lower);
        let dnum = -self.lower * c + self.upper * k;
        let ddenom = -c + k;
        (dnum * denom - num * ddenom) / (denom * denom) * self.a * s * (1.0 - s)
    }
}

struct Raking<'a> {
    z: &'a [f64],
    a: &'a [f64],
    sw: &'a [f64],
    m: usize,
    n: usize,
    ratio: Ratio,
    u: Vec<f64>,
}

impl System for Raking<'_> {
    fn residual(&mut self, x: &[f64], f: &mut [f64]) {
        matvec_into(self.z, self.m, x, &mut self.u);
        let r: Vec<f64> = self.u.par_iter().map(|&u| self.ratio.r(u)).collect();
        let at = rmatvec(self.a, self.m, &r);
        for c in 0..self.m {
            f[c] = self.sw[c] * (at[c] - 1.0);
        }
    }
    fn jacobian(&mut self, x: &[f64], j: &mut [f64]) {
        matvec_into(self.z, self.m, x, &mut self.u);
        let d: Vec<f64> = self.u.par_iter().map(|&u| self.ratio.dr(u)).collect();
        let g = gram(self.a, &d, self.z, self.m);
        for c in 0..self.m {
            for k in 0..self.m {
                j[c * self.m + k] = self.sw[c] * g[c * self.m + k];
            }
        }
        let _ = self.n;
    }
}

/// Solve `sw * (A^T r(Z lam) - 1) = 0` by Levenberg-Marquardt (MINPACK `lmder`, ported), all in fixed order.
/// Starts from `x0` (zeros by default). Returns `(lam, r(Z lam), nfev, info)`.
#[pyfunction]
#[pyo3(signature = (z, a, sw, lower, upper, max_nfev, ftol=1e-14, xtol=1e-14, gtol=1e-14, x0=None))]
#[allow(clippy::too_many_arguments)]
fn rake_solve<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
    sw: PyReadonlyArray1<'py, f64>,
    lower: f64,
    upper: f64,
    max_nfev: usize,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    x0: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray1<f64>>, usize, i32)> {
    let (n, m) = (z.shape()[0], z.shape()[1]);
    if a.shape() != z.shape() || sw.len() != m {
        return Err(PyValueError::new_err("z and a must be n x m and sw length m"));
    }
    let zs = contiguous(&z, "z")?;
    let as_ = contiguous(&a, "a")?;
    let sws = sw.as_slice().map_err(|_| PyValueError::new_err("sw must be contiguous"))?;
    let start: Vec<f64> = match &x0 {
        Some(v) if v.len() == m => v.as_slice().map_err(|_| PyValueError::new_err("x0 must be contiguous"))?.to_vec(),
        Some(_) => return Err(PyValueError::new_err("x0 must have one entry per column of z")),
        None => vec![0.0; m],
    };
    let (x, r, nfev, info) = py.detach(|| {
        let mut sys = Raking { z: zs, a: as_, sw: sws, m, n, ratio: Ratio::new(lower, upper), u: vec![0.0; n] };
        let res = lmder(&mut sys, &start, ftol, xtol, gtol, max_nfev);
        let mut u = vec![0.0; n];
        matvec_into(zs, m, &res.x, &mut u);
        let r: Vec<f64> = u.iter().map(|&u| sys.ratio.r(u)).collect();
        (res.x, r, res.nfev, res.info)
    });
    Ok((Array1::from_vec(x).into_pyarray(py), Array1::from_vec(r).into_pyarray(py), nfev, info))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rake_matvec, m)?)?;
    m.add_function(wrap_pyfunction!(rake_rmatvec, m)?)?;
    m.add_function(wrap_pyfunction!(rake_gram, m)?)?;
    m.add_function(wrap_pyfunction!(rake_solve, m)?)?;
    m.add("RAKE_CHUNK", CHUNK)?;
    Ok(())
}
