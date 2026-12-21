//! Levenberg-Marquardt, a port of MINPACK's `lmder` (with `qrfac`, `lmpar`, `qrsolv`) for the square raking system.
//!
//! scipy's `least_squares(method="lm")` runs the same algorithm, but its steps were not reproducible from run to run
//! on the Mac (identical residuals and Jacobians in, a different step out), so the solve itself lives here: plain
//! sequential f64 loops, no BLAS, no threads inside the step. Same constants, same tests, same order of operations as
//! MINPACK, except `enorm`, which is a plain root of the sum of squares (the values here never come near overflow).
//! Matrices are column-major, `a[i + j * n]`, as in the Fortran.

const EPSMCH: f64 = f64::EPSILON;
const DWARF: f64 = f64::MIN_POSITIVE;

fn enorm(x: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for v in x {
        s += v * v;
    }
    s.sqrt()
}

fn qrfac(n: usize, a: &mut [f64], ipvt: &mut [usize], rdiag: &mut [f64], acnorm: &mut [f64], wa: &mut [f64]) {
    for j in 0..n {
        acnorm[j] = enorm(&a[j * n..(j + 1) * n]);
        rdiag[j] = acnorm[j];
        wa[j] = rdiag[j];
        ipvt[j] = j;
    }
    for j in 0..n {
        let mut kmax = j;
        for k in j..n {
            if rdiag[k] > rdiag[kmax] {
                kmax = k;
            }
        }
        if kmax != j {
            for i in 0..n {
                a.swap(i + j * n, i + kmax * n);
            }
            rdiag[kmax] = rdiag[j];
            wa[kmax] = wa[j];
            ipvt.swap(j, kmax);
        }
        let mut ajnorm = enorm(&a[j + j * n..(j + 1) * n]);
        if ajnorm != 0.0 {
            if a[j + j * n] < 0.0 {
                ajnorm = -ajnorm;
            }
            for i in j..n {
                a[i + j * n] /= ajnorm;
            }
            a[j + j * n] += 1.0;
            for k in (j + 1)..n {
                let mut sum = 0.0;
                for i in j..n {
                    sum += a[i + j * n] * a[i + k * n];
                }
                let temp = sum / a[j + j * n];
                for i in j..n {
                    a[i + k * n] -= temp * a[i + j * n];
                }
                if rdiag[k] != 0.0 {
                    let temp = a[j + k * n] / rdiag[k];
                    rdiag[k] *= (1.0 - temp * temp).max(0.0).sqrt();
                    let t3 = rdiag[k] / wa[k];
                    if 0.05 * t3 * t3 <= EPSMCH {
                        rdiag[k] = enorm(&a[j + 1 + k * n..(k + 1) * n]);
                        wa[k] = rdiag[k];
                    }
                }
            }
        }
        rdiag[j] = -ajnorm;
    }
}

#[allow(clippy::too_many_arguments)]
fn qrsolv(n: usize, r: &mut [f64], ipvt: &[usize], diag: &[f64], qtb: &[f64], x: &mut [f64], sdiag: &mut [f64], wa: &mut [f64]) {
    for j in 0..n {
        for i in j..n {
            r[i + j * n] = r[j + i * n];
        }
        x[j] = r[j + j * n];
        wa[j] = qtb[j];
    }
    for j in 0..n {
        let l = ipvt[j];
        if diag[l] != 0.0 {
            for k in j..n {
                sdiag[k] = 0.0;
            }
            sdiag[j] = diag[l];
            let mut qtbpj = 0.0;
            for k in j..n {
                if sdiag[k] == 0.0 {
                    continue;
                }
                let (sin, cos);
                if r[k + k * n].abs() < sdiag[k].abs() {
                    let cotan = r[k + k * n] / sdiag[k];
                    sin = 0.5 / (0.25 + 0.25 * cotan * cotan).sqrt();
                    cos = sin * cotan;
                } else {
                    let tan = sdiag[k] / r[k + k * n];
                    cos = 0.5 / (0.25 + 0.25 * tan * tan).sqrt();
                    sin = cos * tan;
                }
                r[k + k * n] = cos * r[k + k * n] + sin * sdiag[k];
                let temp = cos * wa[k] + sin * qtbpj;
                qtbpj = -sin * wa[k] + cos * qtbpj;
                wa[k] = temp;
                for i in (k + 1)..n {
                    let temp = cos * r[i + k * n] + sin * sdiag[i];
                    sdiag[i] = -sin * r[i + k * n] + cos * sdiag[i];
                    r[i + k * n] = temp;
                }
            }
        }
        sdiag[j] = r[j + j * n];
        r[j + j * n] = x[j];
    }
    let mut nsing = n;
    for j in 0..n {
        if sdiag[j] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa[j] = 0.0;
        }
    }
    for k in 0..nsing {
        let j = nsing - 1 - k;
        let mut sum = 0.0;
        for i in (j + 1)..nsing {
            sum += r[i + j * n] * wa[i];
        }
        wa[j] = (wa[j] - sum) / sdiag[j];
    }
    for j in 0..n {
        x[ipvt[j]] = wa[j];
    }
}

#[allow(clippy::too_many_arguments)]
fn lmpar(n: usize, r: &mut [f64], ipvt: &[usize], diag: &[f64], qtb: &[f64], delta: f64, par: &mut f64,
         x: &mut [f64], sdiag: &mut [f64], wa1: &mut [f64], wa2: &mut [f64]) {
    let mut nsing = n;
    for j in 0..n {
        wa1[j] = qtb[j];
        if r[j + j * n] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa1[j] = 0.0;
        }
    }
    for k in 0..nsing {
        let j = nsing - 1 - k;
        wa1[j] /= r[j + j * n];
        let temp = wa1[j];
        for i in 0..j {
            wa1[i] -= r[i + j * n] * temp;
        }
    }
    for j in 0..n {
        x[ipvt[j]] = wa1[j];
    }
    let mut iter = 0;
    for j in 0..n {
        wa2[j] = diag[j] * x[j];
    }
    let mut dxnorm = enorm(wa2);
    let mut fp = dxnorm - delta;
    if fp <= 0.1 * delta {
        *par = 0.0;
        return;
    }
    let mut parl = 0.0;
    if nsing >= n {
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            let mut sum = 0.0;
            for i in 0..j {
                sum += r[i + j * n] * wa1[i];
            }
            wa1[j] = (wa1[j] - sum) / r[j + j * n];
        }
        let temp = enorm(wa1);
        parl = ((fp / delta) / temp) / temp;
    }
    for j in 0..n {
        let mut sum = 0.0;
        for i in 0..=j {
            sum += r[i + j * n] * qtb[i];
        }
        wa1[j] = sum / diag[ipvt[j]];
    }
    let gnorm = enorm(wa1);
    let mut paru = gnorm / delta;
    if paru == 0.0 {
        paru = DWARF / delta.min(0.1);
    }
    *par = par.max(parl).min(paru);
    if *par == 0.0 {
        *par = gnorm / dxnorm;
    }
    loop {
        iter += 1;
        if *par == 0.0 {
            *par = DWARF.max(0.001 * paru);
        }
        let temp = par.sqrt();
        for j in 0..n {
            wa1[j] = temp * diag[j];
        }
        qrsolv(n, r, ipvt, wa1, qtb, x, sdiag, wa2);
        for j in 0..n {
            wa2[j] = diag[j] * x[j];
        }
        dxnorm = enorm(wa2);
        let temp = fp;
        fp = dxnorm - delta;
        if fp.abs() <= 0.1 * delta || (parl == 0.0 && fp <= temp && temp < 0.0) || iter == 10 {
            break;
        }
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            wa1[j] /= sdiag[j];
            let temp = wa1[j];
            for i in (j + 1)..n {
                wa1[i] -= r[i + j * n] * temp;
            }
        }
        let temp = enorm(wa1);
        let parc = ((fp / delta) / temp) / temp;
        if fp > 0.0 {
            parl = parl.max(*par);
        }
        if fp < 0.0 {
            paru = paru.min(*par);
        }
        *par = parl.max(*par + parc);
    }
    if iter == 0 {
        *par = 0.0;
    }
}

/// The problem the solver sees: residuals `f(x)` (length n) and the Jacobian `J[c][k]` (row-major n x n).
pub trait System {
    fn residual(&mut self, x: &[f64], f: &mut [f64]);
    fn jacobian(&mut self, x: &[f64], j: &mut [f64]);
}

pub struct LmResult {
    pub x: Vec<f64>,
    pub nfev: usize,
    pub info: i32,
}

/// MINPACK `lmder` with `mode = 2`, `diag = 1`, `factor = 100`, as `scipy.optimize.least_squares(method="lm")` calls it.
pub fn lmder<S: System>(sys: &mut S, x0: &[f64], ftol: f64, xtol: f64, gtol: f64, maxfev: usize) -> LmResult {
    let n = x0.len();
    let factor = 100.0;
    let mut x = x0.to_vec();
    let mut fvec = vec![0.0; n];
    let mut fjac = vec![0.0; n * n];
    let mut jrow = vec![0.0; n * n];
    let diag = vec![1.0; n];
    let (mut qtf, mut wa1, mut wa2, mut wa3, mut wa4) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut ipvt = vec![0usize; n];
    let mut par = 0.0f64;
    let mut iter = 1;
    let mut info = 0;
    sys.residual(&x, &mut fvec);
    let mut nfev = 1usize;
    let mut fnorm = enorm(&fvec);
    let mut delta = 0.0;
    let mut xnorm = 0.0;
    'outer: loop {
        sys.jacobian(&x, &mut jrow);
        for c in 0..n {
            for k in 0..n {
                fjac[c + k * n] = jrow[c * n + k];
            }
        }
        qrfac(n, &mut fjac, &mut ipvt, &mut wa1, &mut wa2, &mut wa3);
        if iter == 1 {
            for j in 0..n {
                wa3[j] = diag[j] * x[j];
            }
            xnorm = enorm(&wa3);
            delta = factor * xnorm;
            if delta == 0.0 {
                delta = factor;
            }
        }
        wa4.copy_from_slice(&fvec);
        for j in 0..n {
            if fjac[j + j * n] != 0.0 {
                let mut sum = 0.0;
                for i in j..n {
                    sum += fjac[i + j * n] * wa4[i];
                }
                let temp = -sum / fjac[j + j * n];
                for i in j..n {
                    wa4[i] += fjac[i + j * n] * temp;
                }
            }
            fjac[j + j * n] = wa1[j];
            qtf[j] = wa4[j];
        }
        let mut gnorm = 0.0f64;
        if fnorm != 0.0 {
            for j in 0..n {
                let l = ipvt[j];
                if wa2[l] != 0.0 {
                    let mut sum = 0.0;
                    for i in 0..=j {
                        sum += fjac[i + j * n] * (qtf[i] / fnorm);
                    }
                    gnorm = gnorm.max((sum / wa2[l]).abs());
                }
            }
        }
        if gnorm <= gtol {
            info = 4;
        }
        if info != 0 {
            break;
        }
        loop {
            lmpar(n, &mut fjac, &ipvt, &diag, &qtf, delta, &mut par, &mut wa1, &mut wa4, &mut wa2, &mut wa3);
            for j in 0..n {
                wa1[j] = -wa1[j];
                wa2[j] = x[j] + wa1[j];
                wa3[j] = diag[j] * wa1[j];
            }
            let pnorm = enorm(&wa3);
            if iter == 1 {
                delta = delta.min(pnorm);
            }
            sys.residual(&wa2, &mut wa4);
            nfev += 1;
            let fnorm1 = enorm(&wa4);
            let mut actred = -1.0;
            if 0.1 * fnorm1 < fnorm {
                let t = fnorm1 / fnorm;
                actred = 1.0 - t * t;
            }
            for j in 0..n {
                wa3[j] = 0.0;
                let temp = wa1[ipvt[j]];
                for i in 0..=j {
                    wa3[i] += fjac[i + j * n] * temp;
                }
            }
            let temp1 = enorm(&wa3) / fnorm;
            let temp2 = (par.sqrt() * pnorm) / fnorm;
            let prered = temp1 * temp1 + temp2 * temp2 / 0.5;
            let dirder = -(temp1 * temp1 + temp2 * temp2);
            let ratio = if prered != 0.0 { actred / prered } else { 0.0 };
            if ratio <= 0.25 {
                let mut temp = if actred >= 0.0 { 0.5 } else { 0.5 * dirder / (dirder + 0.5 * actred) };
                if 0.1 * fnorm1 >= fnorm || temp < 0.1 {
                    temp = 0.1;
                }
                delta = temp * delta.min(pnorm / 0.1);
                par /= temp;
            } else if par == 0.0 || ratio >= 0.75 {
                delta = pnorm / 0.5;
                par *= 0.5;
            }
            if ratio >= 1e-4 {
                for j in 0..n {
                    x[j] = wa2[j];
                    wa2[j] = diag[j] * x[j];
                }
                fvec.copy_from_slice(&wa4);
                xnorm = enorm(&wa2);
                fnorm = fnorm1;
                iter += 1;
            }
            if actred.abs() <= ftol && prered <= ftol && 0.5 * ratio <= 1.0 {
                info = 1;
            }
            if delta <= xtol * xnorm {
                info = 2;
            }
            if actred.abs() <= ftol && prered <= ftol && 0.5 * ratio <= 1.0 && info == 2 {
                info = 3;
            }
            if info != 0 {
                break 'outer;
            }
            if nfev >= maxfev {
                info = 5;
            }
            if actred.abs() <= EPSMCH && prered <= EPSMCH && 0.5 * ratio <= 1.0 {
                info = 6;
            }
            if delta <= EPSMCH * xnorm {
                info = 7;
            }
            if gnorm <= EPSMCH {
                info = 8;
            }
            if info != 0 {
                break 'outer;
            }
            if ratio >= 1e-4 {
                break;
            }
        }
    }
    LmResult { x, nfev, info }
}
